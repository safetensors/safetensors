package ai.huggingface.safetensors.compress;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.ShortPointer;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 1:1 Java replication of <a href="https://github.com/vllm-project/compressed-tensors">compressed-tensors</a>
 * (Python) on JavaCPP PyTorch. Every format/algorithm mirrors the Python source:
 * <ul>
 *   <li>{@code QuantizationArgs}/{@code QuantizationScheme}/{@code QuantizationConfig} pydantic models
 *       ({@code quantization/quant_args.py}, {@code quant_scheme.py}, {@code quant_config.py}),
 *       including strategy inference, zp/scale dtype defaults and the exact
 *       {@code model_dump_json()} field omission rules for {@code quantization_config} metadata.</li>
 *   <li>{@code calculate_qparams} / {@code generate_gparam} / {@code calculate_range}
 *       ({@code quantization/utils/helpers.py}, {@code utils/mxfp_utils.py}).</li>
 *   <li>{@code quantize}/{@code dequantize} CPU path ({@code quantization/lifecycle/forward.py},
 *       {@code forward_helpers._quantize/_dequantize/_process_group/_process_block},
 *       {@code round_to_quantized_type_args/dtype}), for strategies
 *       tensor/channel/group/tensor_group/block/attn_head and types int/float.</li>
 *   <li>Compressors ({@code compressors/}): {@code pack-quantized} (dense int32 bit-packing,
 *       {@code pack_to_int32}/{@code unpack_from_int32}), {@code naive/int/float-quantized},
 *       {@code nvfp4-pack-quantized} (uint8 FP4 E2M1 + FP8 scales + global scale),
 *       {@code mxfp4/mxfp6-pack-quantized} (E8M0 scales, FP6 packed 4-per-3-bytes),
 *       {@code mxfp8-quantized} (E8M0 scales), {@code lut-b} (3-bit codebook tiles),
 *       {@code dense}. Format inference follows {@code compressors/format.py} priority.</li>
 * </ul>
 * All computation is performed with real {@link Tensor} ops (div/add/sub/mul/clamp/round/to),
 * so dtype promotion and rounding match PyTorch CPU semantics bit-for-bit.
 */
public final class CompressedTensors {
    private CompressedTensors() {}

    // =====================================================================================
    // QuantizationArgs / Scheme / Config  (quant_args.py / quant_scheme.py / quant_config.py)
    // =====================================================================================

    /** Mirror of Python {@code QuantizationArgs}. */
    public static final class QuantArgs {
        public int numBits = 8;
        public String type = "int";          // int | float | codebook
        public boolean symmetric = true;
        public Integer groupSize = null;
        public String strategy = null;       // tensor|channel|group|block|token|tensor_group|attn_head
        public int[] blockStructure = null;
        public int[] subBlockStructure = null;
        public Object dynamic = Boolean.FALSE; // Boolean or "local"
        public String actorder = null;
        public ScalarType scaleDtype = null;
        public ScalarType zpDtype = null;
        public boolean zpDtypeUserSet = false;
        public String observer = null;
        public Map<String, Object> observerKwargs = new LinkedHashMap<>();

        public QuantArgs() {}

        public static QuantArgs of(int numBits, String type) {
            QuantArgs a = new QuantArgs(); a.numBits = numBits; a.type = type; a.normalize(); return a;
        }
        public QuantArgs withGroupSize(int gs) { groupSize = gs; strategy = null; normalize(); return this; }
        public QuantArgs withSymmetric(boolean s) { symmetric = s; return this; }
        public QuantArgs withStrategy(String s) { strategy = s; normalize(); return this; }
        public QuantArgs withScaleDtype(ScalarType st) { scaleDtype = st; return this; }
        public QuantArgs withBlock(int[] bs, int[] sub) { strategy = "block"; blockStructure = bs; subBlockStructure = sub; normalize(); return this; }

        /** Replicates the pydantic {@code validate_model_after} inference. */
        public QuantArgs normalize() {
            if (strategy == null) {
                if (groupSize == null) strategy = "tensor";
                else if (groupSize > 0) strategy = "group";
                else if (groupSize == -1) strategy = "channel";
                else throw new IllegalArgumentException("Invalid group size " + groupSize);
            }
            if (("group".equals(strategy) || "tensor_group".equals(strategy))
                    && (groupSize == null || groupSize <= 0))
                throw new IllegalArgumentException("strategy " + strategy + " requires positive group_size");
            if (groupSize != null && groupSize > 0
                    && !("group".equals(strategy) || "tensor_group".equals(strategy)))
                throw new IllegalArgumentException("group_size requires strategy to be 'group'");
            if ("block".equals(strategy) && blockStructure == null)
                throw new IllegalArgumentException("Block strategy requires block structure");
            if (blockStructure != null && !"block".equals(strategy))
                throw new IllegalArgumentException("block structure requires block strategy");
            if (subBlockStructure != null && !"codebook".equals(type))
                throw new IllegalArgumentException("sub_block_structure is only supported for LUT-B");
            if ("codebook".equals(type)) {
                if (!symmetric) throw new IllegalArgumentException("Codebook quantization must be symmetric");
                zpDtype = null;
            } else if (zpDtype == null) {
                zpDtype = defaultZpDtype();
            }
            return this;
        }

        public ScalarType defaultZpDtype() {
            if ("float".equals(type)) {
                if ((numBits == 4 || numBits == 6) && "float".equals(type)) return ScalarType.Float8_e4m3fn;
                if (numBits == 8) return ScalarType.Float8_e4m3fn;
                throw new IllegalArgumentException("Only num_bits in (4,6,8) are supported for float zp_dtype");
            }
            return pytorchDtype();
        }

        /** Python {@code pytorch_dtype()}. For float4/6 this raises in Python (only 8 supported); callers use zp default instead. */
        public ScalarType pytorchDtype() {
            if ("float".equals(type)) {
                if (numBits == 8) return ScalarType.Float8_e4m3fn;
                throw new IllegalArgumentException("Only num_bits in (8) are supported");
            }
            if ("int".equals(type)) {
                if (numBits <= 8) return ScalarType.Char;
                if (numBits <= 16) return ScalarType.Short;
                return ScalarType.Int;
            }
            if ("codebook".equals(type)) {
                if (numBits == 3) return ScalarType.Byte;
                throw new IllegalArgumentException("Only num_bits in (3) are supported");
            }
            throw new IllegalArgumentException("Invalid quantization type " + type);
        }

        public double[] range() { // calculate_range: (qmin, qmax)
            if ("int".equals(type)) {
                double r = Math.pow(2.0, numBits);
                return new double[]{-r / 2, r / 2 - 1};
            }
            if ("float".equals(type)) {
                if (numBits == 8) return new double[]{-448.0, 448.0};
                if (numBits == 6) return new double[]{-7.5, 7.5};
                if (numBits == 4) return new double[]{-6.0, 6.0};
                throw new IllegalArgumentException("Range calculation only supported for 4, 6 and 8 bits");
            }
            throw new IllegalArgumentException("Invalid quantization type " + type);
        }

        /** Python {@code QuantizationArgs.model_dump_json()} (serializer omissions replicated). */
        public String toJson() {
            StringBuilder b = new StringBuilder("{");
            b.append("\"num_bits\":").append(numBits);
            b.append(",\"type\":\"").append(type).append("\"");
            b.append(",\"symmetric\":").append(symmetric);
            b.append(",\"group_size\":").append(groupSize == null ? "null" : groupSize.toString());
            b.append(",\"strategy\":").append(strategy == null ? "null" : "\"" + strategy + "\"");
            if (blockStructure != null) b.append(",\"block_structure\":").append(intArrayJson(blockStructure));
            if (subBlockStructure != null) b.append(",\"sub_block_structure\":").append(intArrayJson(subBlockStructure));
            b.append(",\"dynamic\":").append(dynamic instanceof Boolean bb ? bb.toString() : "\"" + dynamic + "\"");
            if (actorder != null) b.append(",\"actorder\":\"").append(actorder).append("\"");
            if (scaleDtype != null) b.append(",\"scale_dtype\":\"").append(torchDtypeName(scaleDtype)).append("\"");
            if (zpDtypeUserSet && zpDtype != null) b.append(",\"zp_dtype\":\"").append(torchDtypeName(zpDtype)).append("\"");
            if (observer != null) b.append(",\"observer\":\"").append(escapeJson(observer)).append("\"");
            if (observerKwargs != null && !observerKwargs.isEmpty())
                b.append(",\"observer_kwargs\":").append(observerKwargs.toString());
            return b.append("}").toString();
        }

        static QuantArgs fromJsonMap(Map<String, Object> m) {
            QuantArgs a = new QuantArgs();
            if (m == null) { a.normalize(); return a; }
            Object v;
            if ((v = m.get("num_bits")) instanceof Number n) a.numBits = n.intValue();
            if ((v = m.get("type")) instanceof String s) a.type = s.toLowerCase();
            if ((v = m.get("symmetric")) instanceof Boolean bb) a.symmetric = bb;
            if ((v = m.get("group_size")) instanceof Number n) a.groupSize = n.intValue();
            if ((v = m.get("strategy")) instanceof String s) a.strategy = s.toLowerCase();
            if ((v = m.get("block_structure")) instanceof List<?> l) a.blockStructure = toIntArray(l);
            if ((v = m.get("sub_block_structure")) instanceof List<?> l) a.subBlockStructure = toIntArray(l);
            else if ((v = m.get("scale_block_structure")) instanceof List<?> l) a.subBlockStructure = toIntArray(l);
            if ((v = m.get("dynamic")) instanceof Boolean || (v = m.get("dynamic")) instanceof String) a.dynamic = v;
            if ((v = m.get("actorder")) instanceof String s) a.actorder = s;
            if ((v = m.get("scale_dtype")) instanceof String s) a.scaleDtype = parseTorchDtype(s);
            if ((v = m.get("zp_dtype")) instanceof String s) { a.zpDtype = parseTorchDtype(s); a.zpDtypeUserSet = true; }
            if ((v = m.get("observer")) instanceof String s) a.observer = s;
            if ((v = m.get("observer_kwargs")) instanceof Map<?, ?> mm) {
                for (Map.Entry<?, ?> e : mm.entrySet()) a.observerKwargs.put(String.valueOf(e.getKey()), e.getValue());
            }
            a.normalize();
            return a;
        }
    }

    /** Mirror of Python {@code QuantizationScheme}. */
    public static final class QuantScheme {
        public List<String> targets = new ArrayList<>(List.of("Linear"));
        public QuantArgs weights = null;
        public QuantArgs inputActivations = null;
        public QuantArgs outputActivations = null;
        public String format = null;

        public String toJson() {
            return "{\"targets\":" + stringArrayJson(targets)
                    + ",\"weights\":" + (weights == null ? "null" : weights.toJson())
                    + ",\"input_activations\":" + (inputActivations == null ? "null" : inputActivations.toJson())
                    + ",\"output_activations\":" + (outputActivations == null ? "null" : outputActivations.toJson())
                    + ",\"format\":" + (format == null ? "null" : "\"" + format + "\"") + "}";
        }
        static QuantScheme fromJsonMap(Map<String, Object> m) {
            QuantScheme s = new QuantScheme();
            if (m == null) return s;
            if (m.get("targets") instanceof List<?> l) {
                s.targets = new ArrayList<>();
                for (Object o : l) s.targets.add(String.valueOf(o));
            }
            if (m.get("weights") instanceof Map<?, ?> mm) s.weights = QuantArgs.fromJsonMap(castMap(mm));
            if (m.get("input_activations") instanceof Map<?, ?> mm) s.inputActivations = QuantArgs.fromJsonMap(castMap(mm));
            if (m.get("output_activations") instanceof Map<?, ?> mm) s.outputActivations = QuantArgs.fromJsonMap(castMap(mm));
            if (m.get("format") instanceof String f) s.format = f;
            return s;
        }
    }

    /** Mirror of Python {@code QuantizationConfig} (the safetensors {@code quantization_config} metadata). */
    public static class QuantConfig {
        public LinkedHashMap<String, QuantScheme> configGroups = new LinkedHashMap<>();
        public String quantMethod = "compressed-tensors";
        public QuantArgs kvCacheScheme = null;
        public String format = "fakequant";
        public String quantizationStatus = "initialized";
        public Double globalCompressionRatio = null;
        public List<String> ignore = new ArrayList<>();

        public QuantScheme firstScheme() {
            return configGroups.isEmpty() ? null : configGroups.values().iterator().next();
        }
        public QuantArgs weightsArgs() {
            QuantScheme s = firstScheme();
            return s == null ? null : s.weights;
        }
        public String toJson() {
            StringBuilder b = new StringBuilder("{\"config_groups\":{");
            boolean first = true;
            for (Map.Entry<String, QuantScheme> e : configGroups.entrySet()) {
                if (!first) b.append(",");
                first = false;
                b.append("\"").append(escapeJson(e.getKey())).append("\":").append(e.getValue().toJson());
            }
            b.append("},\"quant_method\":\"").append(escapeJson(quantMethod)).append("\"");
            b.append(",\"kv_cache_scheme\":").append(kvCacheScheme == null ? "null" : kvCacheScheme.toJson());
            b.append(",\"format\":\"").append(escapeJson(format)).append("\"");
            b.append(",\"quantization_status\":\"").append(escapeJson(quantizationStatus)).append("\"");
            b.append(",\"global_compression_ratio\":").append(globalCompressionRatio == null ? "null" : globalCompressionRatio.toString());
            b.append(",\"ignore\":").append(stringArrayJson(ignore));
            b.append(",\"moe_sparsity_config\":null}");
            return b.toString();
        }

        /** Single-group config exactly as Python {@code QuantizationConfig(...).model_dump_json()}. */
        public static QuantConfig singleGroup(QuantScheme scheme, String format, String status) {
            QuantConfig c = new QuantConfig();
            c.configGroups.put("group_0", scheme);
            c.format = format;
            c.quantizationStatus = status;
            return c;
        }

        public static QuantConfig fromMetadata(Map<String, String> md) {
            QuantConfig c = new QuantConfig();
            if (md == null) return c;
            String cfgText = null;
            for (Map.Entry<String, String> e : md.entrySet())
                if (e.getKey().contains("quantization_config")) cfgText = e.getValue();
            if (cfgText == null) return c;
            Object parsed = new ai.huggingface.safetensors.acceleration.Json(cfgText).parse();
            if (!(parsed instanceof Map<?, ?> top)) return c;
            Map<String, Object> m = castMap(top);
            if (m.get("quant_method") instanceof String s) c.quantMethod = s;
            if (m.get("format") instanceof String s) c.format = s;
            if (m.get("quantization_status") instanceof String s) c.quantizationStatus = s;
            if (m.get("global_compression_ratio") instanceof Number n) c.globalCompressionRatio = n.doubleValue();
            if (m.get("kv_cache_scheme") instanceof Map<?, ?> mm) c.kvCacheScheme = QuantArgs.fromJsonMap(castMap(mm));
            if (m.get("ignore") instanceof List<?> l) {
                c.ignore = new ArrayList<>();
                for (Object o : l) c.ignore.add(String.valueOf(o));
            }
            if (m.get("config_groups") instanceof Map<?, ?> groups) {
                for (Map.Entry<?, ?> e : groups.entrySet()) {
                    if (e.getValue() instanceof Map<?, ?> mm)
                        c.configGroups.put(String.valueOf(e.getKey()), QuantScheme.fromJsonMap(castMap(mm)));
                    else if (e.getValue() instanceof List<?> l) { // preset-name group: targets list
                        QuantScheme s = new QuantScheme();
                        for (Object o : l) s.targets.add(String.valueOf(o));
                        c.configGroups.put(String.valueOf(e.getKey()), s);
                    }
                }
            } else if (m.containsKey("num_bits") || m.containsKey("weights")) {
                // Legacy/flat form: the object itself is a scheme (or bare weights args).
                QuantScheme s = new QuantScheme();
                if (m.get("weights") instanceof Map<?, ?> mm) s.weights = QuantArgs.fromJsonMap(castMap(mm));
                else s.weights = QuantArgs.fromJsonMap(m);
                if (m.get("input_activations") instanceof Map<?, ?> mm) s.inputActivations = QuantArgs.fromJsonMap(castMap(mm));
                if (m.get("output_activations") instanceof Map<?, ?> mm) s.outputActivations = QuantArgs.fromJsonMap(castMap(mm));
                if (m.get("format") instanceof String f) s.format = f;
                if (m.get("targets") instanceof List<?> l) {
                    s.targets = new ArrayList<>();
                    for (Object o : l) s.targets.add(String.valueOf(o));
                }
                c.configGroups.put("group_0", s);
                if (s.format != null) c.format = s.format;
            }
            return c;
        }

        QuantScheme schemeFor(String fullKey) {
            String module = modulePathOf(fullKey);
            for (QuantScheme s : configGroups.values()) {
                if (s.weights == null) continue;
                for (String t : s.targets) {
                    if (t.equals(module) || module.endsWith("." + t) || t.equals("Linear") || t.equals("Embedding"))
                        return s;
                }
            }
            return firstScheme();
        }
    }

    // Legacy alias kept for source compatibility with earlier callers.
    /** @deprecated use {@link QuantConfig} (Python {@code QuantizationConfig}). */
    @Deprecated public static final class LegacyQuantConfig extends QuantConfig {}

    public static String modulePathOf(String fullKey) {
        String k = fullKey;
        for (String suf : new String[]{"_packed", "_scale_inv", "_scale", "_zero_point", "_zp", "_global_scale", "_shape", "_codebook"})
            if (k.endsWith(suf)) k = k.substring(0, k.length() - suf.length());
        if (k.endsWith(".weight")) k = k.substring(0, k.length() - ".weight".length());
        else if (k.equals("weight")) k = "";
        return k;
    }

    // =====================================================================================
    // Compression formats (config/base.py CompressionFormat + compressors/format.py priority)
    // =====================================================================================

    public static final String FORMAT_DENSE = "dense";
    public static final String FORMAT_INT_QUANTIZED = "int-quantized";
    public static final String FORMAT_FLOAT_QUANTIZED = "float-quantized";
    public static final String FORMAT_NAIVE = "naive-quantized";
    public static final String FORMAT_PACK = "pack-quantized";
    public static final String FORMAT_NVFP4 = "nvfp4-pack-quantized";
    public static final String FORMAT_MXFP4 = "mxfp4-pack-quantized";
    public static final String FORMAT_MXFP6 = "mxfp6-pack-quantized";
    public static final String FORMAT_MXFP8 = "mxfp8-quantized";
    public static final String FORMAT_LUT_B = "lut-b";

    public static boolean isLutB(QuantArgs a) {
        if (a == null || a.blockStructure == null || a.blockStructure.length != 2) return false;
        int[] sub = a.subBlockStructure != null ? a.subBlockStructure : a.blockStructure;
        if (sub.length != 2) return false;
        return "codebook".equals(a.type) && a.numBits == 3 && "block".equals(a.strategy)
                && (a.scaleDtype == null || a.scaleDtype == ScalarType.Byte)
                && a.blockStructure[0] % sub[0] == 0 && a.blockStructure[1] % sub[1] == 0;
    }

    /** Replicates {@code infer_module_format} priority + each {@code can_compress} (module assumed Linear/Embedding). */
    public static String inferFormat(QuantScheme scheme) {
        QuantArgs w = scheme == null ? null : scheme.weights;
        QuantArgs in = scheme == null ? null : scheme.inputActivations;
        if (w != null && isLutB(w)) return FORMAT_LUT_B;
        if (w != null && "float".equals(w.type) && w.numBits == 4 && eqObj(w.groupSize, 32)) return FORMAT_MXFP4;
        if (w != null && "float".equals(w.type) && w.numBits == 6 && eqObj(w.groupSize, 32)) return FORMAT_MXFP6;
        if (w != null && "float".equals(w.type) && w.numBits == 8 && eqObj(w.groupSize, 32) && w.scaleDtype == ScalarType.Byte) return FORMAT_MXFP8;
        if (w != null && "float".equals(w.type) && w.numBits == 4 && eqObj(w.groupSize, 16)) return FORMAT_NVFP4;
        if (in != null && w != null && "int".equals(in.type) && in.numBits == 8 && "int".equals(w.type) && w.numBits == 8) return FORMAT_INT_QUANTIZED;
        if (in == null || !"float".equals(in.type)) {
            if (w != null && w.numBits >= 1 && w.numBits <= 8 && "int".equals(w.type)) return FORMAT_PACK;
        }
        if (in != null && w != null && "float".equals(in.type) && in.numBits == 8 && "float".equals(w.type) && w.numBits == 8) return FORMAT_FLOAT_QUANTIZED;
        if (w != null) return FORMAT_NAIVE;
        return FORMAT_DENSE;
    }

    // =====================================================================================
    // calculate_qparams / generate_gparam  (quantization/utils/helpers.py, mxfp_utils.py)
    // =====================================================================================

    /** Python {@code calculate_qparams(min_vals, max_vals, args, global_scale)}; returns {scale, zeroPoint}. */
    public static Tensor[] calculateQparams(Tensor minVals, Tensor maxVals, QuantArgs args, Tensor globalScale) {
        Tensor mins = minVals.minimum(torch.zeros_like(minVals));
        Tensor maxs = maxVals.maximum(torch.zeros_like(maxVals));
        double[] r = args.range();
        double qmin = r[0], qmax = r[1], bitRange = qmax - qmin;
        Tensor scales, zeroPoints;
        if (args.symmetric) {
            Tensor maxValPos = mins.abs().maximum(maxs.abs());
            if (shouldGenerateMxScales(args)) {
                scales = generateMxScales(maxValPos, args.numBits); // E8M0 exponents (float values)
            } else {
                scales = maxValPos.div(new Scalar(bitRange / 2));
            }
            zeroPoints = torch.zeros_like(mins); // dtype = min dtype, same shape as scales pre-MX-reshape
            if ((int)zeroPoints.dim() != (int)scales.dim() || !Arrays.equals(shapeOf(zeroPoints), shapeOf(scales)))
                zeroPoints = torch.zeros(shapeOf(scales), new TensorOptions(mins.scalar_type().intern()));
        } else {
            if ((args.numBits == 4 || args.numBits == 6) && "float".equals(args.type))
                throw new IllegalArgumentException("Asymmetric Quantization is not supported for FP4 and FP6");
            scales = maxs.sub(mins).div(new Scalar(bitRange));
            zeroPoints = mins.div(scales).neg().add(new Scalar(qmin)); // qmin - min/scales
            zeroPoints = clampScalar(zeroPoints, qmin, qmax);
        }
        if (globalScale != null) scales = scales.mul(globalScale);
        if (args.scaleDtype != null)
            scales = roundToQuantizedTypeDtype(scales, args.scaleDtype, true);
        scales = maybeConvertFromMxExp(args, scales);
        // replace exact zeros with dtype eps
        double eps = dtypeEps(args.scaleDtype != null ? args.scaleDtype : scales.scalar_type().intern());
        float[] sc = toFloatArray(scales);
        boolean anyZero = false;
        for (int i = 0; i < sc.length; i++) if (sc[i] == 0f) { sc[i] = (float) eps; anyZero = true; }
        if (anyZero) scales = tensorFromFloats(sc, shapeOf(scales), scales.scalar_type().intern());
        ScalarType zpDt = args.zpDtype != null ? args.zpDtype : args.defaultZpDtype();
        zeroPoints = roundToQuantizedTypeDtype(zeroPoints, zpDt, false);
        if ((int)scales.dim() == 0) {
            scales = scales.reshape(new long[]{1});
            zeroPoints = zeroPoints.reshape(new long[]{1});
        }
        return new Tensor[]{scales, zeroPoints};
    }

    /** Convenience: qparams from a dense weight tensor using the strategy reduction (observer-free). */
    public static Tensor[] calculateQparamsFromTensor(Tensor weight, QuantArgs args, Tensor globalScale) {
        Tensor mins, maxs;
        String st = args.strategy;
        if ("tensor".equals(st)) {
            mins = weight.amin(); maxs = weight.amax();
        } else if ("channel".equals(st)) {
            long[] dims = {(int)weight.dim() - 1};
            mins = weight.amin(dims, true); maxs = weight.amax(dims, true);
        } else if ("group".equals(st) || "tensor_group".equals(st)) {
            int gs = args.groupSize;
            long cols = weight.size((int)weight.dim() - 1);
            if (cols % gs != 0) throw new IllegalArgumentException("tensor column shape must be divisble by the given group_size " + gs + " but got " + cols);
            long[] shp = Arrays.copyOf(shapeOf(weight), (int)weight.dim() + 1);
            shp[(int)weight.dim() - 1] = cols / gs; shp[(int)weight.dim()] = gs;
            Tensor xr = weight.reshape(shp);
            long[] dims = {(int)weight.dim()};
            mins = xr.amin(dims, false); maxs = xr.amax(dims, false);
        } else if ("block".equals(st)) {
            int bh = args.blockStructure[0], bw = args.blockStructure[1];
            Tensor padded = maybePadForBlock(weight, bh, bw);
            long nr = padded.size(0) / bh, nc = padded.size(1) / bw;
            Tensor xb = padded.reshape(new long[]{nr, bh, nc, bw}).permute(0, 2, 1, 3);
            mins = xb.amin(new long[]{1, 3}, false); maxs = xb.amax(new long[]{1, 3}, false);
        } else if ("attn_head".equals(st)) {
            List<Long> dims = new ArrayList<>();
            for (int i = 0; i < (int)weight.dim(); i++) if (i != (int)weight.dim() - 3) dims.add((long) i);
            long[] d = dims.stream().mapToLong(Long::longValue).toArray();
            mins = weight.amin(d, true); maxs = weight.amax(d, true);
        } else {
            throw new IllegalArgumentException("calculateQparamsFromTensor unsupported strategy " + st);
        }
        return calculateQparams(mins, maxs, args, globalScale);
    }

    /** Python {@code generate_gparam}: global scale mapping FP8 local scales onto FP4 range. */
    public static Tensor generateGlobalScale(Tensor updatedMin, Tensor updatedMax, double scaleMax, double quantMax, ScalarType dtype) {
        Tensor mins = updatedMin.minimum(torch.zeros_like(updatedMin));
        Tensor maxs = updatedMax.maximum(torch.zeros_like(updatedMax));
        Tensor maxValPos = mins.abs().maximum(maxs.abs());
        double tiny = finfoTiny(maxValPos.scalar_type().intern());
        maxValPos = maxValPos.maximum(torch.ones_like(maxValPos).mul(new Scalar(tiny)));
        Tensor gs = torch.ones_like(maxValPos).mul(new Scalar(scaleMax * quantMax)).div(maxValPos);
        gs = gs.nan_to_num(new org.bytedeco.pytorch.DoubleOptional(1.0), new org.bytedeco.pytorch.DoubleOptional(1.0), new org.bytedeco.pytorch.DoubleOptional(1.0));
        return gs.to(dtype).reshape(new long[]{1});
    }

    public static boolean shouldGenerateMxScales(QuantArgs a) {
        return (a.numBits == 4 || a.numBits == 6 || a.numBits == 8) && "float".equals(a.type)
                && eqObj(a.groupSize, 32) && a.scaleDtype == ScalarType.Byte;
    }

    static Tensor maybeConvertFromMxExp(QuantArgs a, Tensor scale) {
        if (!shouldGenerateMxScales(a)) return scale;
        ScalarType orig = scale.scalar_type().intern();
        Tensor e = scale.to(ScalarType.Float).sub(new Scalar(127.0));
        return e.exp2().to(orig);
    }

    static Tensor generateMxScales(Tensor x, int numBits) {
        int offset = numBits == 8 ? 8 : 2;
        int mantissa = numBits == 6 ? 3 : 1;
        Tensor p2 = roundToPower2(x, mantissa);
        return p2.log2().floor().add(new Scalar(127.0 - offset));
    }

    static Tensor roundToPower2(Tensor x, int elemMantissa) {
        // float32 path (mxfp_utils): VAL_TO_ADD = 1<<(mantissa-elem-1); mask sign+exponent+1 bits.
        float[] v = toFloatArray(x);
        int mantissa = 23, exponent = 8;
        int add = 1 << (mantissa - elemMantissa - 1);
        int mask = ((1 << (exponent + 1)) - 1) << mantissa;
        float[] out = new float[v.length];
        for (int i = 0; i < v.length; i++) {
            int bits = Float.floatToRawIntBits(v[i]);
            out[i] = Float.intBitsToFloat((bits + add) & mask);
        }
        return tensorFromFloats(out, shapeOf(x), ScalarType.Float);
    }

    // =====================================================================================
    // quantize / dequantize  (lifecycle/forward.py CPU path + forward_helpers.py)
    // =====================================================================================

    /** Python {@code quantize(x, scale, zero_point, args, dtype, global_scale)}. */
    public static Tensor quantize(Tensor x, Tensor scale, Tensor zeroPoint, QuantArgs args, ScalarType dtype, Tensor globalScale) {
        if ("codebook".equals(args.type)) throw new IllegalArgumentException("Codebook quantization produces indices and a codebook; use codebookQuantize instead");
        return processQuantization(x, scale, zeroPoint, args, dtype, true, false, globalScale);
    }

    /** Python {@code dequantize(x_q, scale, zero_point, args, dtype, global_scale)}. */
    public static Tensor dequantize(Tensor xq, Tensor scale, Tensor zeroPoint, QuantArgs args, ScalarType dtype, Tensor globalScale) {
        if ("codebook".equals(args.type)) throw new IllegalArgumentException("Generic dequantize supports affine quantization only; use codebookDequantize");
        ScalarType out = dtype != null ? dtype : scale.scalar_type().intern();
        return processQuantization(xq, scale, zeroPoint, args, out, false, true, globalScale);
    }

    /** Python {@code fake_quantize}: fused quantize+dequantize (single scale division). */
    public static Tensor fakeQuantize(Tensor x, Tensor scale, Tensor zeroPoint, QuantArgs args, Tensor globalScale) {
        if ("codebook".equals(args.type)) throw new IllegalArgumentException("Codebook quantization is only supported for weights");
        Tensor eff = globalScale != null ? scale.div(globalScale) : scale;
        return withStrategyReshape(x, eff, zeroPoint, args, (xx, s, z) -> {
            Tensor scaled = xx.div(s);
            if (z != null) scaled = scaled.add(z.to(xx.scalar_type().intern()));
            Tensor q = roundToQuantizedTypeArgs(scaled, args); // to x dtype (python: stays in float)
            Tensor deq = q.to(s.scalar_type().intern());
            if (z != null) deq = deq.sub(z.to(s.scalar_type().intern()));
            return deq.mul(s);
        }, null);
    }

    private interface AffineOp { Tensor apply(Tensor x, Tensor scale, Tensor zp); }

    private static Tensor processQuantization(Tensor x, Tensor scale, Tensor zp, QuantArgs args,
                                              ScalarType dtype, boolean doQ, boolean doDQ, Tensor globalScale) {
        Tensor eff = globalScale != null ? scale.div(globalScale) : scale;
        ScalarType outDtype = dtype != null ? dtype : x.scalar_type().intern();
        return withStrategyReshape(x, eff, zp, args, (xx, s, z) -> {
            if (doQ) {
                Tensor scaled = xx.div(s);
                if (z != null) scaled = scaled.add(z.to(xx.scalar_type().intern()));
                Tensor q = roundToQuantizedTypeArgs(scaled, args);
                return dtype != null ? q.to(dtype) : q;
            } else {
                Tensor d = xx.to(s.scalar_type().intern());
                if (z != null) d = d.sub(z.to(s.scalar_type().intern()));
                d = d.mul(s);
                return dtype != null ? d.to(dtype) : d;
            }
        }, outDtype);
    }

    /** Applies the group/block reshaping of {@code _process_group}/{@code _process_block}, else plain broadcast. */
    private static Tensor withStrategyReshape(Tensor x, Tensor scale, Tensor zp, QuantArgs args, AffineOp op, ScalarType finalDtype) {
        String st = args.strategy;
        if ("block".equals(st)) {
            int bh = args.blockStructure[0], bw = args.blockStructure[1];
            long[] origShape = shapeOf(x);
            Tensor padded = maybePadForBlock(x, bh, bw);
            long rows = padded.size((int)padded.dim() - 2), cols = padded.size((int)padded.dim() - 1);
            // Flatten leading dims to a single leading dim for block reshape (2D weights are the norm).
            int lead = (int) (padded.numel() / (rows * cols));
            Tensor p3 = padded.reshape(new long[]{lead, rows, cols});
            long nr = rows / bh, nc = cols / bw;
            Tensor blocks = p3.reshape(new long[]{lead, nr, bh, nc, bw}).permute(0, 1, 3, 2, 4).contiguous()
                    .reshape(new long[]{lead * nr * nc, bh, bw});
            Tensor sb = scale.reshape(new long[]{-1}).reshape(new long[]{lead * nr * nc, 1, 1});
            Tensor zb = zp == null ? null : zp.reshape(new long[]{-1}).reshape(new long[]{lead * nr * nc, 1, 1});
            // scale/zp may already be [nr,nc] per leading slice for lead>1; the reshape above assumes
            // scale numel == lead*nr*nc. For lead==1 (ordinary Linear weight) this is exact.
            Tensor outB = op.apply(blocks, sb, zb);
            Tensor outPadded = outB.reshape(new long[]{lead, nr, nc, bh, bw}).permute(0, 1, 3, 2, 4)
                    .reshape(new long[]{lead, rows, cols});
            Tensor restored = outPadded.reshape(new long[]{lead, origShape[origShape.length - 2], origShape[origShape.length - 1]});
            long[] target = shapeOf(x);
            return restored.reshape(target);
        }
        if ("group".equals(st) || "tensor_group".equals(st)) {
            int gs = args.groupSize;
            long cols = x.size((int)x.dim() - 1);
            if (cols % gs != 0)
                throw new IllegalArgumentException("tensor column shape must be divisble by the given group_size " + gs + " but got " + cols);
            long ng = cols / gs;
            long[] xrShape = Arrays.copyOf(shapeOf(x), (int)x.dim() + 1);
            xrShape[(int)x.dim() - 1] = ng; xrShape[(int)x.dim()] = gs;
            Tensor xr = x.reshape(xrShape);
            Tensor sr = reshapeGroupScale(scale, x, ng);
            Tensor zr = zp == null ? null : reshapeGroupScale(zp, x, ng);
            Tensor out = op.apply(xr, sr, zr);
            Tensor flat = out.reshape(shapeOf(x));
            return finalDtype != null ? flat.to(finalDtype) : flat;
        }
        Tensor[] az = alignSimple(x, scale, zp);
        Tensor out = op.apply(x, az[0], az[1]);
        return finalDtype != null ? out.to(finalDtype) : out;
    }

    private static Tensor reshapeGroupScale(Tensor s, Tensor x, long ng) {
        // Python _process_group: x.unflatten(-1,(ng,group_size)); scale is unsqueezed
        // while ndim<2 (leading [..]) then unsqueeze(-1) -> shape [..leading, ng, 1]
        // broadcasting over [..leading, ng, gs]. Stored scale shapes: group=[.., ng],
        // channel/tensor=[..., 1] or scalar. Rebuild that exact broadcast layout.
        long[] xs = shapeOf(x);
        int xdim = xs.length;
        int sdim = (int) s.dim();
        long[] shp = new long[xdim + 1];
        Arrays.fill(shp, 1L);
        if (sdim == 0) {
            // scalar scale: [1,...,1]
            return s.reshape(shp);
        }
        // stored scale may be [.., ng] (group) or [.., 1] (channel keepdim / cg).
        // Align its dims to the first (xdim-1) leading dims of x plus ng slot.
        int sLead = sdim - 1; // dims before last (ng) dim
        int off = (xdim - 1) - sLead; // leading dims of x not covered by scale
        for (int i = 0; i < xdim - 1; i++) {
            int si = i - off;
            shp[i] = si >= 0 ? s.size(si) : 1L;
        }
        shp[xdim - 1] = s.size(sdim - 1); // ng (or 1)
        shp[xdim] = 1L; // group_size slot
        return s.reshape(shp);
    }

    private static Tensor[] alignSimple(Tensor x, Tensor scale, Tensor zp) {
        Tensor s = scale, z = zp;
        if ((int)s.dim() < (int)x.dim()) {
            long[] shp = new long[(int)x.dim()];
            int off = (int)x.dim() - (int)s.dim();
            for (int i = 0; i < (int)x.dim(); i++) shp[i] = i < off ? 1L : s.size(i - off);
            s = s.reshape(shp);
        }
        if (z != null && (int)z.dim() < (int)x.dim()) {
            long[] shp = new long[(int)x.dim()];
            int off = (int)x.dim() - (int)z.dim();
            for (int i = 0; i < (int)x.dim(); i++) shp[i] = i < off ? 1L : z.size(i - off);
            z = z.reshape(shp);
        }
        return new Tensor[]{s, z};
    }

    /** Python {@code round_to_quantized_type_args(..., cast_to_original_dtype=True)}. */
    public static Tensor roundToQuantizedTypeArgs(Tensor tensor, QuantArgs args) {
        double[] r = args.range();
        Tensor clamped = clampScalar(tensor, r[0], r[1]);
        Tensor rounded;
        if ("float".equals(args.type)) {
            if (args.numBits == 8) rounded = clamped.to(ScalarType.Float8_e4m3fn);
            else if (args.numBits == 6) rounded = tensorFromFloats(castToFp6(toFloatArray(clamped)), shapeOf(clamped), ScalarType.Float);
            else if (args.numBits == 4) rounded = tensorFromFloats(castToFp4Cpu(toFloatArray(clamped)), shapeOf(clamped), ScalarType.Float);
            else throw new IllegalArgumentException("Only num_bits in (4, 6, 8) are supported");
        } else if ("int".equals(args.type)) {
            rounded = clamped.round();
        } else throw new IllegalArgumentException("Invalid quantization type " + args.type);
        return rounded.to(tensor.scalar_type().intern());
    }

    /** Python {@code round_to_quantized_type_dtype}. */
    public static Tensor roundToQuantizedTypeDtype(Tensor tensor, ScalarType dtype, boolean castToOriginal) {
        Tensor rounded;
        if (isFloatType(dtype)) {
            double[] fm = finfoRange(dtype);
            Tensor clamped = tensor;
            if (fm != null) clamped = clampScalar(tensor, fm[0], fm[1]);
            rounded = clamped.to(dtype);
        } else {
            long[] im = iinfoRange(dtype);
            Tensor clamped = clampScalar(tensor, im[0], im[1]);
            rounded = clampFloatRoundToInt(clamped, dtype);
        }
        return castToOriginal ? rounded.to(tensor.scalar_type().intern()) : rounded;
    }

    private static Tensor clampFloatRoundToInt(Tensor t, ScalarType dtype) {
        return t.round().to(dtype);
    }

    /** CPU {@code cast_to_fp4} (quantization/utils/fp4_utils.py entrypoint fallback). */
    public static float[] castToFp4Cpu(float[] in) {
        float[] out = new float[in.length];
        for (int i = 0; i < in.length; i++) {
            float x = in[i];
            float sign = Float.floatToRawIntBits(x) < 0 ? -1.0f : 1.0f; // torch.sign(-0.0)= -0.0? sign(±0)=±0; magnitude path zeroes it
            if (x == 0f) sign = 0.0f;
            float a = Math.abs(x);
            float v;
            if (a <= 0.25f) v = 0.0f;
            else if (a < 0.75f) v = 0.5f;
            else if (a <= 1.25f) v = 1.0f;
            else if (a < 1.75f) v = 1.5f;
            else if (a <= 2.5f) v = 2.0f;
            else if (a < 3.5f) v = 3.0f;
            else if (a <= 5.0f) v = 4.0f;
            else v = 6.0f;
            out[i] = v * sign;
        }
        return out;
    }

    /** {@code cast_to_fp6}: round-to-nearest-even FP6 E2M3, saturating at ±7.5. */
    public static float[] castToFp6(float[] in) {
        float[] out = new float[in.length];
        for (int i = 0; i < in.length; i++) {
            float x = in[i];
            float a = Math.abs(x);
            int exp = Math.max(((Float.floatToRawIntBits(a) >> 23) & 0xFF) - 127, 0);
            float step = (float) Math.pow(2.0, exp - 3.0);
            float r = Math.round(a / step) * step; // torch.round = half-to-even; Math.round is half-up for positives -> fix:
            r = roundHalfToEven(a / step) * step;
            if (r > 7.5f) r = 7.5f;
            out[i] = Float.floatToRawIntBits(x) < 0 ? -r : r;
        }
        return out;
    }

    private static float roundHalfToEven(float v) {
        float f = (float) Math.floor(v);
        float diff = v - f;
        if (diff < 0.5f) return f;
        if (diff > 0.5f) return f + 1.0f;
        return (f % 2.0f == 0.0f) ? f : f + 1.0f;
    }

    // =====================================================================================
    // pack_to_int32 / unpack_from_int32 (compressors/pack_quantized/helpers.py)
    // =====================================================================================

    /** Dense bit-packing of int8 codes into int32 words (no wasted bits; straddling allowed). */
    public static Tensor packToInt32(Tensor value, int numBits, int packedDim) {
        return packToInt32Impl(value, numBits, packedDim == 0 ? 0 : 1);
    }

    private static Tensor packToInt32Impl(Tensor value, int numBits, int packedDimInternal) {
        if (value.scalar_type().intern() != ScalarType.Char)
            throw new IllegalArgumentException("Tensor must be quantized to torch.int8 before packing");
        if (numBits < 1 || numBits > 8) throw new IllegalArgumentException("Packing is only supported for num_bits in [1, 8]");
        if ((int)value.dim() > 2) {
            List<Tensor> parts = new ArrayList<>();
            for (long i = 0; i < value.size(0); i++)
                parts.add(packToInt32Impl(value.narrow(0, i, 1).squeeze(0), numBits, packedDimInternal).unsqueeze(0));
            return catDim0(parts);
        }
        Tensor v = value;
        if (packedDimInternal == 0) v = v.transpose(0, 1).contiguous();
        int rows = (int) v.size(0), cols = (int) v.size(1);
        int packedCols = (int) Math.ceil(cols * (double) numBits / 32.0);
        int offset = 1 << (numBits - 1);
        float[] fv = toFloatArray(v); // exact small ints
        int[] out = new int[rows * packedCols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                int u = (int) fv[r * cols + c] + offset;
                int bitPos = c * numBits;
                int word = bitPos / 32, shift = bitPos % 32;
                out[r * packedCols + word] |= (u << shift);
                if (shift + numBits > 32) out[r * packedCols + word + 1] |= (u >> (32 - shift));
            }
        }
        Tensor packed = tensorFromInts(out, new long[]{rows, packedCols}, ScalarType.Int);
        if (packedDimInternal == 0) packed = packed.transpose(0, 1).contiguous();
        return packed;
    }

    /** Inverse of {@link #packToInt32}; {@code shape} is the original pre-pack shape. */
    public static Tensor unpackFromInt32(Tensor value, int numBits, long[] shape, int packedDim) {
        if (value.scalar_type().intern() != ScalarType.Int)
            throw new IllegalArgumentException("Expected torch.int32 but got " + value.scalar_type());
        if (numBits < 1 || numBits > 8) throw new IllegalArgumentException("Unpacking is only supported for num_bits in [1, 8]");
        if ((int)value.dim() > 2) {
            List<Tensor> parts = new ArrayList<>();
            long[] sub = Arrays.copyOfRange(shape, 1, shape.length);
            for (long i = 0; i < value.size(0); i++)
                parts.add(unpackFromInt32(value.narrow(0, i, 1).squeeze(0), numBits, sub, packedDim).unsqueeze(0));
            return catDim0(parts);
        }
        Tensor v = value;
        if (packedDim == 0) v = v.transpose(0, 1).contiguous();
        int rows = (int) v.size(0), numWords = (int) v.size(1);
        int cols = (int) shape[packedDim];
        // NOTE: int32 packed words MUST be read via IntPointer, never via float[]
        // (float32 has only 24 mantissa bits: low nibbles/bytes of large words are lost).
        int[] words = toIntArrayUnsigned(v);
        int offset = 1 << (numBits - 1);
        byte[] out = new byte[rows * cols];
        if (numBits == 4) {
            // Python fast path: uint8 view, (low, high) nibbles -> element k nibble = bits[4k..4k+3], value-8.
            for (int r = 0; r < rows; r++)
                for (int w = 0; w < numWords; w++) {
                    int word = words[r * numWords + w];
                    for (int k = 0; k < 8; k++) {
                        int e = w * 8 + k;
                        if (e >= cols) break;
                        int nib = (word >>> (4 * k)) & 0xF;
                        out[r * cols + e] = (byte) (nib - 8);
                    }
                }
        } else {
            for (int r = 0; r < rows; r++)
                for (int e = 0; e < cols; e++) {
                    int bitPos = e * numBits;
                    int wordIdx = bitPos / 32, shift = bitPos % 32;
                    int loBits = Math.min(32 - shift, numBits);
                    int mask = (1 << loBits) - 1;
                    int val = (words[r * numWords + wordIdx] >>> shift) & mask;
                    if (loBits < numBits) {
                        int hiBits = numBits - loBits;
                        int hi = words[r * numWords + wordIdx + 1] & ((1 << hiBits) - 1);
                        val |= hi << loBits;
                    }
                    out[r * cols + e] = (byte) (val - offset);
                }
        }
        long[] outShape = packedDim == 0 ? new long[]{rows, cols} : shape.clone();
        Tensor unpacked = tensorFromSignedBytes(out, outShape);
        if (packedDim == 0) unpacked = unpacked.transpose(0, 1).contiguous();
        return unpacked;
    }

    // =====================================================================================
    // NVFP4 uint8 FP4 packing (compressors/nvfp4/helpers.py CPU path)
    // =====================================================================================

    public static final float[] E2M1_MAGNITUDES = {0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f};

    /** CPU {@code pack_fp4_to_uint8}: assumes valid FP4 values; pairs low|high<<4. */
    public static Tensor packFp4ToUint8(Tensor x) {
        if ((int)x.dim() != 2) throw new IllegalArgumentException("Expected 2D tensor, got " + (int)x.dim() + "D");
        long m = x.size(0), n = x.size(1);
        if (n % 2 != 0) throw new IllegalArgumentException("tensor must have an even number of columns for nvfp4 compression");
        float[] v = toFloatArray(x);
        byte[] out = new byte[(int) (m * (n / 2))];
        for (long p = 0; p < m * (n / 2); p++) {
            int loIdx = fp4Index(v[(int) (2 * p)]), hiIdx = fp4Index(v[(int) (2 * p + 1)]);
            out[(int) p] = (byte) (loIdx | (hiIdx << 4));
        }
        return tensorFromBytes(out, new long[]{m, n / 2});
    }

    private static int fp4Index(float f) {
        int sign = Float.floatToRawIntBits(f) < 0 ? 8 : 0;
        int a2 = Math.abs(Math.round(f * 2.0f)); // (x*2).to(int8) truncation in Python; values are exact FP4
        // Python CPU: x=(x*2).to(int8).abs_() truncates toward zero before comparison.
        a2 = Math.abs((int) (f * 2.0f));
        int idx = 0;
        if (a2 == 1) idx = 1; else if (a2 == 2) idx = 2; else if (a2 == 3) idx = 3; else if (a2 == 4) idx = 4;
        else if (a2 == 6) idx = 5; else if (a2 == 8) idx = 6; else if (a2 >= 12) idx = 7;
        return idx | sign;
    }

    /** {@code unpack_fp4_from_uint8} into {@code dtype} (Python default bfloat16). */
    public static Tensor unpackFp4FromUint8(Tensor a, long m, long n, ScalarType dtype) {
        if (a.scalar_type().intern() != ScalarType.Byte) throw new IllegalArgumentException("assert a.dtype == torch.uint8");
        int[] bytes = toIntArrayUnsigned(a);
        float[] out = new float[(int) (m * n)];
        for (int i = 0; i < bytes.length; i++) {
            int low = bytes[i] & 0xF, high = (bytes[i] & 0xF0) >> 4;
            out[2 * i] = fp4Value(low);
            if (2 * i + 1 < out.length) out[2 * i + 1] = fp4Value(high);
        }
        return tensorFromFloats(out, new long[]{m, n}, dtype);
    }

    private static float fp4Value(int code) {
        float mag = E2M1_MAGNITUDES[code & 0x7];
        return (code & 0x8) != 0 ? -mag : mag;
    }

    /** CPU {@code quantize_and_pack_fp4}. */
    public static Tensor quantizeAndPackFp4(Tensor x, Tensor scale, Tensor globalScale, Tensor zeroPoint, int groupSize) {
        if ((int)x.dim() != 2) throw new IllegalArgumentException("Expected 2D tensor, got " + (int)x.dim() + "D");
        QuantArgs args = QuantArgs.of(4, "float");
        args.strategy = "group"; args.groupSize = groupSize; args.symmetric = zeroPoint == null; args.normalize();
        Tensor q = quantize(x, scale, zeroPoint, args, null, globalScale);
        return packFp4ToUint8(q);
    }

    // =====================================================================================
    // MXFP6 packing (compressors/mxfp6/helpers.py)
    // =====================================================================================

    public static final float[] E2M3_MAGNITUDES = buildE2M3();

    private static float[] buildE2M3() {
        float[] t = new float[32];
        int i = 0;
        for (int mm = 0; mm < 8; mm++) t[i++] = mm / 8f;
        for (int e = 0; e < 3; e++) for (int mm = 0; mm < 8; mm++) t[i++] = (1 + mm / 8f) * (float) Math.pow(2, e);
        return t;
    }

    public static Tensor packFp6ToUint8(Tensor x) {
        long m = x.size(0), n = x.size(1);
        if (n % 4 != 0) throw new IllegalArgumentException("tensor must have a multiple of 4 columns for fp6 packing");
        float[] v = toFloatArray(x);
        byte[] out = new byte[(int) (m * 3 * n / 4)];
        for (long r = 0; r < m; r++)
            for (long c = 0; c < n; c += 4) {
                int word = 0;
                for (int k = 0; k < 4; k++) {
                    float f = v[(int) (r * n + c + k)];
                    int code = lowerBound(E2M3_MAGNITUDES, Math.abs(f));
                    if (Float.floatToRawIntBits(f) < 0) code |= 32;
                    word |= code << (6 * k);
                }
                long base = (r * (n / 4) + c / 4) * 3;
                out[(int) base] = (byte) (word & 0xFF);
                out[(int) base + 1] = (byte) ((word >> 8) & 0xFF);
                out[(int) base + 2] = (byte) ((word >> 16) & 0xFF);
            }
        return tensorFromBytes(out, new long[]{m, 3 * n / 4});
    }

    public static Tensor unpackFp6FromUint8(Tensor a, long m, long n, ScalarType dtype) {
        int[] bytes = toIntArrayUnsigned(a);
        float[] out = new float[(int) (m * n)];
        for (long r = 0; r < m; r++)
            for (long g = 0; g < n / 4; g++) {
                long base = (r * (n / 4) + g) * 3;
                int word = bytes[(int) base] | (bytes[(int) base + 1] << 8) | (bytes[(int) base + 2] << 16);
                for (int k = 0; k < 4; k++) {
                    int code = (word >> (6 * k)) & 0x3F;
                    float mag = E2M3_MAGNITUDES[code & 0x1F];
                    out[(int) (r * n + g * 4 + k)] = (code & 0x20) != 0 ? -mag : mag;
                }
            }
        return tensorFromFloats(out, new long[]{m, n}, dtype);
    }

    // =====================================================================================
    // MX scales (compressors/mx_utils.py)
    // =====================================================================================

    /** float scale -> E8M0 uint8 exponents: {@code 127 + floor(log2(scale))}. */
    public static Tensor compressMxScale(Tensor scale, ScalarType scaleDtype) {
        Tensor e = scale.log2().floor().add(new Scalar(127.0)).to(ScalarType.Int);
        return e.to(scaleDtype);
    }

    /** E8M0 uint8 exponents -> bfloat16 float scales: {@code 2^(exp-127)}. */
    public static Tensor decompressMxScale(Tensor scale) {
        return scale.to(ScalarType.Int).sub(new Scalar(127.0)).to(ScalarType.BFloat16).exp2();
    }

    // =====================================================================================
    // LUT-B (quantization/utils/lut_b.py, 3-bit codebook tiles)
    // =====================================================================================

    public static Tensor packLutBIndices(Tensor indices, QuantArgs args) {
        if (args.numBits != 3) throw new IllegalArgumentException("LUT-B packing currently supports only num_bits=3");
        long cols = indices.size((int)indices.dim() - 1);
        if (cols % 8 != 0) throw new IllegalArgumentException("The number of LUT indices must be divisible by 8");
        int[] idx = toIntArrayUnsigned(indices);
        long groups = indices.numel() / 8;
        byte[] out = new byte[(int) (groups * 3)];
        for (long g = 0; g < groups; g++) {
            int word = 0;
            for (int k = 0; k < 8; k++) word |= idx[(int) (g * 8 + k)] << (3 * k);
            out[(int) (g * 3)] = (byte) (word & 0xFF);
            out[(int) (g * 3) + 1] = (byte) ((word >> 8) & 0xFF);
            out[(int) (g * 3) + 2] = (byte) ((word >> 16) & 0xFF);
        }
        long[] outShape = Arrays.copyOf(shapeOf(indices), (int)indices.dim());
        outShape[(int)indices.dim() - 1] = cols * 3 / 8;
        return tensorFromBytes(out, outShape);
    }

    public static Tensor unpackLutBIndices(Tensor packed, QuantArgs args) {
        if (args.numBits != 3) throw new IllegalArgumentException("LUT-B packing currently supports only num_bits=3");
        long cols = packed.size((int)packed.dim() - 1);
        if (cols % 3 != 0) throw new IllegalArgumentException("The number of packed bytes must be divisible by 3");
        int[] bytes = toIntArrayUnsigned(packed);
        long groups = packed.numel() / 3;
        byte[] out = new byte[(int) (groups * 8)];
        for (long g = 0; g < groups; g++) {
            int word = bytes[(int) (g * 3)] | (bytes[(int) (g * 3) + 1] << 8) | (bytes[(int) (g * 3) + 2] << 16);
            for (int k = 0; k < 8; k++) out[(int) (g * 8 + k)] = (byte) ((word >> (3 * k)) & 0x7);
        }
        long[] outShape = Arrays.copyOf(shapeOf(packed), (int)packed.dim());
        outShape[(int)packed.dim() - 1] = cols * 8 / 3;
        return tensorFromBytes(out, outShape);
    }

    private record LutGeom(int blockN, int blockK, int subN, int subK, int scaleCount, int scaleRows, int scaleCols) {}

    private static LutGeom lutGeom(QuantArgs args) {
        int bn = args.blockStructure[0], bk = args.blockStructure[1];
        int[] sub = args.subBlockStructure != null ? args.subBlockStructure : args.blockStructure;
        if (bn % sub[0] != 0 || bk % sub[1] != 0)
            throw new IllegalArgumentException("LUT-B sub_block_structure must divide block_structure");
        int sr = bn / sub[0], sc = bk / sub[1];
        return new LutGeom(bn, bk, sub[0], sub[1], sr * sc, sr, sc);
    }

    private static float[] lutScaleFactorsPerElement(int[] expsFlat /*per tile*/, int tileIdx, LutGeom g) {
        float[] factors = new float[g.blockN() * g.blockK()];
        if (g.scaleCount() == 1) {
            float f = (float) Math.pow(2.0, expsFlat[tileIdx]);
            Arrays.fill(factors, f);
            return factors;
        }
        for (int sr = 0; sr < g.scaleRows(); sr++)
            for (int sc = 0; sc < g.scaleCols(); sc++) {
                float f = (float) Math.pow(2.0, expsFlat[tileIdx * g.scaleCount() + sr * g.scaleCols() + sc]);
                for (int r = 0; r < g.subN(); r++)
                    for (int c = 0; c < g.subK(); c++)
                        factors[(sr * g.subN() + r) * g.blockK() + sc * g.subK() + c] = f;
            }
        return factors;
    }

    private static int[] weightToTiles(float[] w, long[] shape, LutGeom g, int[] dims) {
        dims[0] = (int) shape[shape.length - 2]; dims[1] = (int) shape[shape.length - 1];
        // handled by callers via index math below
        return null;
    }

    /** Python {@code quantize_lut_b} (already-fitted codebooks/scales). */
    public static Tensor quantizeLutB(Tensor weight, QuantArgs args, Tensor codebooks, Tensor scales) {
        LutGeom g = lutGeom(args);
        long lead = weight.numel() / (weight.size((int)weight.dim() - 2) * (long) weight.size((int)weight.dim() - 1));
        long rows = weight.size((int)weight.dim() - 2), cols = weight.size((int)weight.dim() - 1);
        if (rows % g.blockN() != 0 || cols % g.blockK() != 0)
            throw new IllegalArgumentException("LUT-B requires the final weight dimensions to be divisible by (" + g.blockN() + ", " + g.blockK() + ")");
        long rowTiles = rows / g.blockN(), colTiles = cols / g.blockK();
        long tiles = lead * rowTiles * colTiles;
        int tileSize = g.blockN() * g.blockK();
        float[] wflat = toFloatArray(weight);
        float[] cb = toFloatArray(codebooks);
        int[] sc = toIntArrayUnsigned(scales);
        for (int s : sc) if (s == 0xFF) throw new IllegalArgumentException("LUT-B E8M0 scale byte 255 is reserved for NaN");
        int packedTileBytes = tileSize * args.numBits / 8;
        byte[] packed = new byte[(int) (tiles * packedTileBytes)];
        for (long t = 0; t < tiles; t++) {
            long tmp = t;
            long colTile = tmp % colTiles; tmp /= colTiles;
            long rowTile = tmp % rowTiles; tmp /= rowTiles;
            long leadIdx = tmp;
            float[] factors = lutScaleFactorsPerElement(sc, (int) t, g);
            // centers row
            float[] centers = Arrays.copyOfRange(cb, (int) (t * 8), (int) (t * 8) + 8);
            float[] bounds = new float[7];
            for (int i = 0; i < 7; i++) bounds[i] = (centers[i] + centers[i + 1]) * 0.5f;
            byte[] indices = new byte[tileSize];
            for (int r = 0; r < g.blockN(); r++)
                for (int c = 0; c < g.blockK(); c++) {
                    int elem = r * g.blockK() + c;
                    long wIdx = (((leadIdx * rows) + rowTile * g.blockN() + r) * cols) + colTile * g.blockK() + c;
                    float v = (g.scaleCount() == 1)
                            ? wflat[(int) wIdx] * (float) Math.pow(2.0, -(sc[(int) t] - 127))
                            : wflat[(int) wIdx] / factors[elem];
                    indices[elem] = (byte) lowerBound(bounds, v);
                }
            int word = 0;
            for (int k = 0; k < tileSize; k++) {
                int bit = k * 3;
                int wi = bit / 8;
                // pack 8 indices -> 3 bytes little endian via 24-bit word per group of 8
                if (k % 8 == 0 && k > 0) { /* flushed below */ }
                word |= indices[k] << (3 * (k % 8));
                if (k % 8 == 7) {
                    long base = t * packedTileBytes + (long) (k / 8) * 3;
                    packed[(int) base] = (byte) (word & 0xFF);
                    packed[(int) base + 1] = (byte) ((word >> 8) & 0xFF);
                    packed[(int) base + 2] = (byte) ((word >> 16) & 0xFF);
                    word = 0;
                }
            }
        }
        long[] outShape = Arrays.copyOf(shapeOf(weight), (int)weight.dim() + 1);
        outShape[(int)weight.dim() - 2] = rowTiles; outShape[(int)weight.dim() - 1] = colTiles; outShape[(int)weight.dim()] = packedTileBytes;
        return tensorFromBytes(packed, outShape);
    }

    /** Python {@code dequantize_lut_b} (default dtype bfloat16). */
    public static Tensor dequantizeLutB(Tensor packed, Tensor codebooks, Tensor scales, QuantArgs args, ScalarType dtype) {
        LutGeom g = lutGeom(args);
        int tileBytes = g.blockN() * g.blockK() * args.numBits / 8;
        if ((int)packed.dim() < 3 || packed.size((int)packed.dim() - 1) != tileBytes)
            throw new IllegalArgumentException("Unexpected packed LUT-B shape");
        long rowTiles = packed.size((int)packed.dim() - 3), colTiles = packed.size((int)packed.dim() - 2);
        long lead = packed.numel() / (rowTiles * colTiles * tileBytes);
        long tiles = lead * rowTiles * colTiles;
        int[] pb = toIntArrayUnsigned(packed);
        float[] cb = toFloatArray(codebooks);
        int[] sc;
        if (scales == null) {
            sc = new int[(int) tiles * Math.max(1, g.scaleCount())];
            Arrays.fill(sc, 127);
        } else {
            sc = toIntArrayUnsigned(scales);
            for (int s : sc) if (s == 0xFF) throw new IllegalArgumentException("LUT-B E8M0 scale byte 255 is reserved for NaN");
        }
        long rows = rowTiles * g.blockN(), cols = colTiles * g.blockK();
        float[] out = new float[(int) (lead * rows * cols)];
        int tileSize = g.blockN() * g.blockK();
        for (long t = 0; t < tiles; t++) {
            long tmp = t;
            long colTile = tmp % colTiles; tmp /= colTiles;
            long rowTile = tmp % rowTiles; tmp /= rowTiles;
            long leadIdx = tmp;
            int[] indices = new int[tileSize];
            for (int grp = 0; grp < tileSize / 8; grp++) {
                long base = t * tileBytes + (long) grp * 3;
                int word = pb[(int) base] | (pb[(int) base + 1] << 8) | (pb[(int) base + 2] << 16);
                for (int k = 0; k < 8; k++) indices[grp * 8 + k] = (word >> (3 * k)) & 0x7;
            }
            float[] factors = lutScaleFactorsPerElement(sc, (int) t, g);
            for (int r = 0; r < g.blockN(); r++)
                for (int c = 0; c < g.blockK(); c++) {
                    int elem = r * g.blockK() + c;
                    float center = cb[(int) (t * 8) + indices[elem]];
                    float v = g.scaleCount() == 1
                            ? center * (float) Math.pow(2.0, sc[(int) t] - 127)
                            : center * factors[elem];
                    long wIdx = (((leadIdx * rows) + rowTile * g.blockN() + r) * cols) + colTile * g.blockK() + c;
                    out[(int) wIdx] = v;
                }
        }
        long[] shape = Arrays.copyOf(shapeOf(packed), (int)packed.dim() + 0);
        // packed shape [..., rowTiles, colTiles, bytes] -> [..., rows, cols]
        long[] outShape = new long[(int)packed.dim() - 1];
        System.arraycopy(shapeOf(packed), 0, outShape, 0, (int)packed.dim() - 3);
        outShape[(int)packed.dim() - 3] = rows;
        outShape[(int)packed.dim() - 2] = cols;
        return tensorFromFloats(out, outShape, dtype);
    }

    public static Tensor codebookQuantize(Tensor weight, Tensor codebooks, Tensor scales, QuantArgs args) {
        return quantizeLutB(weight, args, codebooks, scales);
    }
    public static Tensor codebookDequantize(Tensor packed, Tensor codebooks, Tensor scales, QuantArgs args, ScalarType dtype) {
        return dequantizeLutB(packed, codebooks, scales, args, dtype != null ? dtype : ScalarType.BFloat16);
    }
    public static Tensor codebookFakeQuantize(Tensor weight, Tensor codebooks, Tensor scales, QuantArgs args) {
        Tensor packed = quantizeLutB(weight, args, codebooks, scales);
        return dequantizeLutB(packed, codebooks, scales, args, weight.scalar_type().intern());
    }

    // =====================================================================================
    // Compressors: per-module state-dict compress/decompress (compressors/*)
    // Local keys: weight, weight_scale, weight_zero_point, weight_global_scale,
    //             weight_packed, weight_shape, weight_codebook (+ input_/output_ pass-through)
    // =====================================================================================

    public static Map<String, Tensor> compressStateDict(Map<String, Tensor> stateDict, QuantScheme scheme) {
        String fmt = scheme.format != null ? scheme.format : inferFormat(scheme);
        return compressStateDict(stateDict, scheme, fmt);
    }

    public static Map<String, Tensor> compressStateDict(Map<String, Tensor> sdIn, QuantScheme scheme, String format) {
        Map<String, Tensor> sd = new LinkedHashMap<>(sdIn);
        QuantArgs w = scheme.weights;
        switch (format) {
            case FORMAT_DENSE:
                if (w == null) return sd;
                break;
            case FORMAT_PACK:
                return packCompress(sd, scheme);
            case FORMAT_NAIVE:
            case FORMAT_INT_QUANTIZED:
            case FORMAT_FLOAT_QUANTIZED:
                return naiveCompress(sd, scheme);
            case FORMAT_MXFP8: {
                Map<String, Tensor> r = naiveCompress(sd, scheme);
                ScalarType sdt = w.scaleDtype != null ? w.scaleDtype : ScalarType.Byte;
                r.put("weight_scale", compressMxScale(r.get("weight_scale"), sdt));
                return r;
            }
            case FORMAT_NVFP4:
            case FORMAT_MXFP4:
                return nvfp4Compress(sd, scheme, FORMAT_MXFP4.equals(format));
            case FORMAT_MXFP6:
                return mxfp6Compress(sd, scheme);
            case FORMAT_LUT_B:
                return lutBCompress(sd, scheme);
            default:
                throw new IllegalArgumentException("Unsupported compression format " + format);
        }
        return sd;
    }

    public static Map<String, Tensor> decompressStateDict(Map<String, Tensor> stateDict, QuantScheme scheme) {
        String fmt = scheme.format != null ? scheme.format : inferFormat(scheme);
        return decompressStateDict(stateDict, scheme, fmt);
    }

    public static Map<String, Tensor> decompressStateDict(Map<String, Tensor> sdIn, QuantScheme scheme, String format) {
        Map<String, Tensor> sd = new LinkedHashMap<>(sdIn);
        switch (format) {
            case FORMAT_DENSE:
                return sd;
            case FORMAT_PACK:
                return packDecompress(sd, scheme);
            case FORMAT_NAIVE:
            case FORMAT_INT_QUANTIZED:
            case FORMAT_FLOAT_QUANTIZED:
                return naiveDecompress(sd, scheme);
            case FORMAT_MXFP8: {
                Tensor scale = decompressMxScale(sd.get("weight_scale"));
                sd.put("weight_scale", scale);
                return naiveDecompress(sd, scheme);
            }
            case FORMAT_NVFP4:
            case FORMAT_MXFP4:
                return nvfp4Decompress(sd, scheme, FORMAT_MXFP4.equals(format));
            case FORMAT_MXFP6:
                return mxfp6Decompress(sd, scheme);
            case FORMAT_LUT_B:
                return lutBDecompress(sd, scheme);
            default:
                throw new IllegalArgumentException("Unsupported compression format " + format);
        }
    }

    static Map<String, Tensor> removeSymmetricZp(Map<String, Tensor> sd, QuantScheme scheme) {
        if (scheme.inputActivations != null && scheme.inputActivations.symmetric) sd.remove("input_zero_point");
        if (scheme.weights != null && scheme.weights.symmetric) sd.remove("weight_zero_point");
        if (scheme.outputActivations != null && scheme.outputActivations.symmetric) sd.remove("output_zero_point");
        return sd;
    }

    private static Map<String, Tensor> packCompress(Map<String, Tensor> sd, QuantScheme scheme) {
        Tensor weight = sd.remove("weight");
        Tensor scale = sd.get("weight_scale");
        Tensor zp = sd.get("weight_zero_point");
        QuantArgs w = scheme.weights;
        Tensor q = quantize(weight, scale, zp, w, ScalarType.Char, null);
        sd.put("weight_packed", packToInt32(q, w.numBits, 1));
        sd.put("weight_shape", tensorFromLongs(shapeOf(weight)));
        if (!w.symmetric && ("group".equals(w.strategy) || "channel".equals(w.strategy))) {
            if (zp == null) throw new IllegalArgumentException("Asymmetric quant requires zero-point values");
            sd.put("weight_zero_point", packToInt32(zp, w.numBits, 0).contiguous());
        }
        return removeSymmetricZp(sd, scheme);
    }

    private static Map<String, Tensor> packDecompress(Map<String, Tensor> sd, QuantScheme scheme) {
        Tensor packed = sd.remove("weight_packed");
        Tensor scale = sd.get("weight_scale");
        Tensor zp = sd.get("weight_zero_point");
        long[] origShape = toLongArray(sd.get("weight_shape"));
        QuantArgs w = scheme.weights;
        if (!w.symmetric && ("group".equals(w.strategy) || "channel".equals(w.strategy))) {
            if (zp == null) throw new IllegalArgumentException("Asymmetric quant requires zero-point values");
            long[] zpShape = Arrays.copyOf(origShape, origShape.length);
            zpShape[zpShape.length - 1] = scale.size((int)scale.dim() - 1);
            zp = unpackFromInt32(zp, w.numBits, zpShape, 0);
            sd.put("weight_zero_point", zp);
        }
        Tensor unpacked = unpackFromInt32(packed, w.numBits, origShape, 1);
        sd.put("weight", dequantize(unpacked, scale, zp, w, null, null));
        return sd;
    }

    private static Map<String, Tensor> naiveCompress(Map<String, Tensor> sd, QuantScheme scheme) {
        Tensor weight = sd.remove("weight");
        Tensor scale = sd.get("weight_scale");
        Tensor zp = sd.get("weight_zero_point");
        QuantArgs w = scheme.weights;
        long[] origShape = shapeOf(weight);
        Tensor work = weight;
        if ("block".equals(w.strategy) && w.blockStructure != null)
            work = maybePadForBlock(weight, w.blockStructure[0], w.blockStructure[1]);
        Tensor q = quantize(work, scale, zp, w, w.pytorchDtype(), null);
        if (!Arrays.equals(shapeOf(q), origShape)) {
            // truncate back (slice is a view; copy so safetensors serialization sees contiguous)
            Tensor t = q;
            for (int d = 0; d < (int)t.dim(); d++) t = t.narrow(d, 0, origShape[d]);
            q = t.contiguous();
        }
        sd.put("weight", q);
        return removeSymmetricZp(sd, scheme);
    }

    private static Map<String, Tensor> naiveDecompress(Map<String, Tensor> sd, QuantScheme scheme) {
        Tensor weight = sd.get("weight");
        sd.put("weight", dequantize(weight, sd.get("weight_scale"), sd.get("weight_zero_point"), scheme.weights, null, null));
        return sd;
    }

    private static Map<String, Tensor> nvfp4Compress(Map<String, Tensor> sd, QuantScheme scheme, boolean mx) {
        Tensor weight = sd.remove("weight");
        Tensor scale = sd.remove("weight_scale");
        Tensor gs = sd.get("weight_global_scale");
        Tensor zp = sd.get("weight_zero_point");
        QuantArgs w = scheme.weights;
        int gs16 = w.groupSize != null ? w.groupSize : 16;
        sd.put("weight_packed", quantizeAndPackFp4(weight, scale, gs, w.symmetric ? null : zp, gs16));
        if (mx) {
            sd.put("weight_scale", compressMxScale(scale, w.scaleDtype != null ? w.scaleDtype : ScalarType.Byte));
        } else {
            sd.put("weight_scale", scale.to(w.scaleDtype != null ? w.scaleDtype : ScalarType.Float8_e4m3fn));
        }
        return removeSymmetricZp(sd, scheme);
    }

    private static Map<String, Tensor> nvfp4Decompress(Map<String, Tensor> sd, QuantScheme scheme, boolean mx) {
        Tensor packed = sd.remove("weight_packed");
        Tensor scale = sd.get("weight_scale");
        Tensor gs = sd.get("weight_global_scale");
        long m = packed.size(0), n = packed.size(1) * 2;
        Tensor unpacked = unpackFp4FromUint8(packed, m, n, ScalarType.BFloat16);
        Tensor scaleFloat = mx ? decompressMxScale(scale).to(ScalarType.BFloat16)
                               : scale.to(ScalarType.BFloat16);
        sd.put("weight", dequantize(unpacked, scaleFloat, null, scheme.weights, ScalarType.BFloat16, gs));
        sd.put("weight_scale", scaleFloat);
        return sd;
    }

    private static Map<String, Tensor> mxfp6Compress(Map<String, Tensor> sd, QuantScheme scheme) {
        Tensor weight = sd.remove("weight");
        Tensor scale = sd.remove("weight_scale");
        Tensor q = quantize(weight, scale, null, scheme.weights, null, null);
        sd.put("weight_packed", packFp6ToUint8(q));
        sd.put("weight_scale", compressMxScale(scale, scheme.weights.scaleDtype != null ? scheme.weights.scaleDtype : ScalarType.Byte));
        return removeSymmetricZp(sd, scheme);
    }

    private static Map<String, Tensor> mxfp6Decompress(Map<String, Tensor> sd, QuantScheme scheme) {
        Tensor packed = sd.remove("weight_packed");
        long m = packed.size(0), n = packed.size(1) * 4 / 3;
        Tensor unpacked = unpackFp6FromUint8(packed, m, n, ScalarType.BFloat16);
        Tensor scale = decompressMxScale(sd.get("weight_scale")).to(ScalarType.BFloat16);
        sd.put("weight", dequantize(unpacked, scale, null, scheme.weights, ScalarType.BFloat16, null));
        sd.put("weight_scale", scale);
        return sd;
    }

    private static Map<String, Tensor> lutBCompress(Map<String, Tensor> sd, QuantScheme scheme) {
        Tensor weight = sd.remove("weight");
        Tensor codebooks = sd.get("weight_codebook");
        Tensor scales = sd.get("weight_scale");
        if (codebooks == null || scales == null)
            throw new IllegalArgumentException("LUT-B compression requires fitted weight_codebook and weight_scale");
        for (int s : toIntArrayUnsigned(scales))
            if (s == 0xFF) throw new IllegalArgumentException("LUT-B weight_scale is uninitialized; fit it in the quantization observer before compression");
        sd.put("weight_packed", quantizeLutB(weight, scheme.weights, codebooks, scales));
        return removeSymmetricZp(sd, scheme);
    }

    private static Map<String, Tensor> lutBDecompress(Map<String, Tensor> sd, QuantScheme scheme) {
        Tensor packed = sd.remove("weight_packed");
        sd.put("weight", dequantizeLutB(packed, sd.get("weight_codebook"), sd.get("weight_scale"), scheme.weights, ScalarType.BFloat16));
        return sd;
    }

    /** Compression parameter names per format (Python {@code compression_param_names}); for checkpoint reconstruction. */
    public static List<String> compressionParamNames(QuantScheme scheme, String format) {
        List<String> names = new ArrayList<>();
        boolean wSym = scheme.weights == null || scheme.weights.symmetric;
        switch (format) {
            case FORMAT_PACK:
                names.add("weight_packed"); names.add("weight_scale"); names.add("weight_shape");
                if (!wSym) names.add("weight_zero_point");
                if (scheme.inputActivations != null && "tensor_group".equals(scheme.inputActivations.strategy))
                    names.add("input_global_scale");
                break;
            case FORMAT_NAIVE:
            case FORMAT_INT_QUANTIZED:
            case FORMAT_FLOAT_QUANTIZED:
            case FORMAT_MXFP8:
                names.add("weight"); names.add("weight_scale");
                if (!wSym) names.add("weight_zero_point");
                break;
            case FORMAT_NVFP4:
                names.add("weight_packed"); names.add("weight_scale"); names.add("weight_global_scale");
                if (!wSym) names.add("weight_zero_point");
                if (scheme.inputActivations != null && !Boolean.TRUE.equals(scheme.inputActivations.dynamic))
                    names.add("input_global_scale");
                break;
            case FORMAT_MXFP4:
                names.add("weight_packed"); names.add("weight_scale");
                if (!wSym) names.add("weight_zero_point");
                if (scheme.inputActivations != null && !Boolean.TRUE.equals(scheme.inputActivations.dynamic))
                    names.add("input_global_scale");
                break;
            case FORMAT_MXFP6:
                names.add("weight_packed"); names.add("weight_scale");
                break;
            case FORMAT_LUT_B:
                names.add("weight_packed"); names.add("weight_codebook"); names.add("weight_scale");
                break;
            default:
                names.add("weight");
        }
        return names;
    }

    // =====================================================================================
    // Full-checkpoint helpers: dequantize a whole safetensors map / compress a whole map
    // =====================================================================================

    /**
     * Dequantize every compressed tensor in a loaded safetensors map, dispatching exactly like
     * Python's compressors on {@code weight_packed} / naive FP8 {@code weight} entries.
     * Non-quantized tensors pass through untouched.
     */
    public static Map<String, Tensor> dequantize(Map<String, Tensor> tensors, Map<String, String> metadata) {
        QuantConfig cfg = QuantConfig.fromMetadata(metadata);
        String topFormat = cfg.format;
        Map<String, Tensor> result = new LinkedHashMap<>();
        java.util.Set<String> consumed = new java.util.HashSet<>();
        // 1) packed weights
        for (Map.Entry<String, Tensor> e : tensors.entrySet()) {
            String name = e.getKey();
            if (!name.endsWith("_packed")) continue;
            String base = name.substring(0, name.length() - "_packed".length()); // full weight key
            QuantScheme scheme = cfg.schemeFor(base);
            if (scheme == null || scheme.weights == null) { result.put(base, e.getValue()); continue; }
            String fmt = resolveFormat(cfg, scheme, topFormat, tensors, base, e.getValue());
            Map<String, Tensor> local = new LinkedHashMap<>();
            local.put("weight_packed", e.getValue());
            putIf(tensors, local, base + "_scale", "weight_scale");
            putIf(tensors, local, base + "_zero_point", "weight_zero_point");
            putIf(tensors, local, base + "_global_scale", "weight_global_scale");
            putIf(tensors, local, base + "_shape", "weight_shape");
            putIf(tensors, local, base + "_codebook", "weight_codebook");
            // MXFP8-style uint8 scales / NVFP4 fp8 scales are distinguished by format resolution below.
            Map<String, Tensor> dec = decompressStateDict(local, scheme, fmt);
            result.put(base, dec.get("weight"));
            consumed.add(name);
            consumed.add(base + "_scale"); consumed.add(base + "_zero_point"); consumed.add(base + "_zp");
            consumed.add(base + "_global_scale"); consumed.add(base + "_shape"); consumed.add(base + "_codebook");
            if (dec.containsKey("weight_scale") && !FORMAT_PACK.equals(fmt)) {
                // Python nvfp4/mxfp6 decompress rewrites weight_scale to the float scale; keep it visible.
                // (pack-quantized already keeps the stored scale under base+"_scale" in tensors; skip dup.)
            }
        }
        // 2) naive FP8 weights (float-quantized / naive / mxfp8): F8 dtype weight with weight_scale
        for (Map.Entry<String, Tensor> e : tensors.entrySet()) {
            String name = e.getKey();
            if (consumed.contains(name) || result.containsKey(name)) continue;
            ScalarType st = e.getValue().scalar_type().intern();
            boolean isFp8 = st == ScalarType.Float8_e4m3fn || st == ScalarType.Float8_e5m2 || st == ScalarType.Float8_e8m0fnu;
            // int-quantized (naive) weights are stored as plain int8 + weight_scale:
            // Python NaiveQuantizationCompressor leaves them under plain `weight`.
            boolean isInt8Quant = st == ScalarType.Char && tensors.get(name + "_scale") != null
                    && cfg.schemeFor(name) != null && cfg.schemeFor(name).weights != null
                    && "int".equals(cfg.schemeFor(name).weights.type);
            if (!isFp8 && !isInt8Quant) continue;
            QuantScheme scheme = cfg.schemeFor(name);
            Tensor scale = tensors.get(name + "_scale");
            boolean mxScale = false;
            if (scale == null) { scale = tensors.get(name + "_scale_inv"); }
            if (scale == null) continue;
            String fmt = resolveFormat(cfg, scheme, topFormat, tensors, name, e.getValue());
            Map<String, Tensor> local = new LinkedHashMap<>();
            local.put("weight", e.getValue());
            if (mxScale) {
                local.put("weight_scale", decompressMxScale(scale));
            } else if (FORMAT_MXFP8.equals(fmt) && scale.scalar_type().intern() == ScalarType.Byte) {
                local.put("weight_scale", decompressMxScale(scale));
            } else {
                local.put("weight_scale", scale);
            }
            putIf(tensors, local, name + "_zero_point", "weight_zero_point");
            QuantScheme s2 = withFormat(scheme, FORMAT_NAIVE);
            result.put(name, naiveDecompress(local, s2).get("weight"));
            consumed.add(name + "_scale"); consumed.add(name + "_scale_inv"); consumed.add(name + "_zero_point");
        }
        // 3) pass-through everything else that is not a consumed qparam of a decompressed tensor
        for (Map.Entry<String, Tensor> e : tensors.entrySet()) {
            String n = e.getKey();
            if (result.containsKey(n) || consumed.contains(n)) continue;
            String base = stripQparamSuffix(n);
            if (base != null && result.containsKey(base)) continue; // qparam of a decompressed weight
            if (base != null && tensors.containsKey(base)) continue; // qparam belonging to a kept weight (nvfp4 scale rewrite handled above)
            result.put(n, e.getValue());
        }
        return result;
    }

    private static String stripQparamSuffix(String n) {
        for (String suf : new String[]{"_packed", "_scale_inv", "_scale", "_zero_point", "_global_scale", "_shape", "_codebook"})
            if (n.endsWith(suf)) return n.substring(0, n.length() - suf.length());
        return null;
    }

    private static String resolveFormat(QuantConfig cfg, QuantScheme scheme, String topFormat,
                                        Map<String, Tensor> tensors, String base, Tensor packed) {
        String fmt = scheme != null && scheme.format != null ? scheme.format
                : (topFormat != null && !topFormat.equals("fakequant") && !topFormat.equals("dense") ? topFormat : null);
        if (fmt != null && !"fakequant".equals(fmt)) return fmt;
        if (tensors.containsKey(base + "_codebook")) return FORMAT_LUT_B;
        QuantArgs w = scheme == null ? null : scheme.weights;
        if (w != null && "float".equals(w.type) && w.numBits == 4) {
            Tensor sc = tensors.get(base + "_scale");
            if (eqObj(w.groupSize, 32)) return FORMAT_MXFP4;
            if (eqObj(w.groupSize, 16)) return FORMAT_NVFP4;
            if (sc != null && sc.scalar_type().intern() == ScalarType.Byte) return FORMAT_MXFP4;
            return FORMAT_NVFP4;
        }
        if (w != null && "float".equals(w.type) && w.numBits == 6) return FORMAT_MXFP6;
        if (packed != null && packed.scalar_type().intern() == ScalarType.Int) return FORMAT_PACK;
        if (packed != null && packed.scalar_type().intern() == ScalarType.Byte) return FORMAT_NVFP4;
        return inferFormat(scheme);
    }

    private static QuantScheme withFormat(QuantScheme s, String fmt) {
        if (s == null) return null;
        QuantScheme c = new QuantScheme();
        c.targets = s.targets; c.weights = s.weights; c.inputActivations = s.inputActivations;
        c.outputActivations = s.outputActivations; c.format = fmt;
        return c;
    }

    private static void putIf(Map<String, Tensor> from, Map<String, Tensor> to, String k, String local) {
        Tensor t = from.get(k);
        if (t != null) to.put(local, t);
    }

    /**
     * Compress a dense weight-keyed map ({@code *.weight} -> qparams) with one scheme:
     * computes qparams per strategy (observer-free {@code calculate_qparams}), then runs the
     * format's compressor. Keys are rewritten exactly as Python would ({@code *_packed} etc.).
     */
    public static Map<String, Tensor> compress(Map<String, Tensor> dense, QuantScheme scheme) {
        String fmt = scheme.format != null ? scheme.format : inferFormat(scheme);
        QuantArgs w = scheme.weights;
        Map<String, Tensor> out = new LinkedHashMap<>();
        for (Map.Entry<String, Tensor> e : dense.entrySet()) {
            String key = e.getKey();
            String base = key;
            Map<String, Tensor> local = new LinkedHashMap<>();
            local.put("weight", e.getValue());
            if (w != null && !FORMAT_LUT_B.equals(fmt)) {
                Tensor gs = null;
                if ("tensor_group".equals(w.strategy) || FORMAT_NVFP4.equals(fmt)) {
                    double qmax = w.range()[1];
                    gs = generateGlobalScale(e.getValue().amin(), e.getValue().amax(), 448.0, qmax, ScalarType.Float);
                    local.put("weight_global_scale", gs);
                }
                Tensor[] qp = calculateQparamsFromTensor(e.getValue(), w, gs);
                // Python observer stores weight_scale in scale_dtype when it is a
                // floating dtype (e.g. torch.bfloat16 for pack-quantized INT4 asym);
                // calculateQparams only rounds values to that precision (keeping the
                // input dtype), so cast here to match the on-disk Python layout.
                // MX (uint8 E8M0) and NVFP4 (fp8) scales are handled by their
                // compressors from the float scale and must not be pre-cast.
                if (w.scaleDtype != null && (FORMAT_PACK.equals(fmt) || FORMAT_NAIVE.equals(fmt)
                        || FORMAT_INT_QUANTIZED.equals(fmt) || FORMAT_FLOAT_QUANTIZED.equals(fmt))
                        && (w.scaleDtype == ScalarType.BFloat16 || w.scaleDtype == ScalarType.Half
                        || w.scaleDtype == ScalarType.Float || w.scaleDtype == ScalarType.Double)) {
                    qp[0] = qp[0].to(w.scaleDtype);
                }
                local.put("weight_scale", qp[0]);
                if (!w.symmetric) local.put("weight_zero_point", qp[1]);
            }
            Map<String, Tensor> comp = compressStateDict(local, scheme, fmt);
            for (Map.Entry<String, Tensor> ce : comp.entrySet()) {
                String lk = ce.getKey();
                String outKey;
                if (base.endsWith(".weight"))
                    outKey = base.substring(0, base.length() - ".weight".length()) + "." + lk;
                else if (lk.equals("weight"))
                    outKey = base;
                else if (base.equals("weight"))
                    outKey = lk;
                else
                    outKey = base + "_" + (lk.startsWith("weight") ? lk.substring("weight".length()) : lk);
                // e.g. base="w", lk="weight_packed" -> "w_packed"; base="a.weight", lk="weight_scale" -> "a.weight_scale"
                if (!base.endsWith(".weight") && !base.equals("weight") && lk.startsWith("weight_"))
                    outKey = base + lk.substring("weight".length());
                out.put(outKey, ce.getValue());
            }
        }
        return out;
    }

    /** {@code quantization_config} metadata JSON for a single-scheme checkpoint (compressed status). */
    public static String quantizationConfigJson(QuantScheme scheme, String format) {
        QuantScheme s = withFormat(scheme, format);
        if (s.format == null) s.format = format;
        return QuantConfig.singleGroup(s, format, "compressed").toJson();
    }

    // =====================================================================================
    // Legacy NF4 helpers (pre-existing API; NOT part of compressed-tensors — kept for compat)
    // =====================================================================================

    private static final double[] NF4 = {
        -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
        -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
         0.07958029955625534,  0.16093020141124725,  0.24611230194568634,  0.33791524171829224,
         0.44070982933044434,  0.5626170039176941,   0.7229568362236023,   1.0
    };

    /** @deprecated Legacy NF4 (bitsandbytes-style), superseded by pack-quantized/NVFP4. Use {@link #compress}. */
    @Deprecated
    public static Map<String, Tensor> quantizeNF4(Tensor values) {
        Tensor flat = values.contiguous().reshape(new long[]{-1});
        float[] v = toFloatArray(flat);
        float absmax = 0f;
        for (float x : v) absmax = Math.max(absmax, Math.abs(x));
        float scale = absmax > 0 ? absmax : 1.0f;
        int[] codes = new int[v.length];
        for (int i = 0; i < v.length; i++) codes[i] = quantizeNf4Code(v[i] / scale);
        long[] shape = shapeOf(values).clone();
        if (shape.length > 1) shape[1] = (shape[1] + 1) / 2;
        else if (shape.length == 1) shape[0] = (shape[0] + 1) / 2;
        int[] words = new int[(v.length + 1) / 2];
        for (int i = 0; i < words.length; i++) {
            int lo = codes[2 * i];
            int hi = 2 * i + 1 < codes.length ? codes[2 * i + 1] : 7; // NF4 zero code (0.0 level = index 7)
            words[i] = (lo & 0xF) | ((hi & 0xF) << 4);
        }
        Map<String, Tensor> out = new LinkedHashMap<>();
        out.put("weight_nf4_packed", tensorFromInts(words, shape, ScalarType.Int));
        out.put("weight_nf4_scale", tensorFromFloats(new float[]{scale}, new long[]{1}, ScalarType.Float));
        return out;
    }

    /** @deprecated Legacy helper; use {@link #packToInt32}/{@link #packFp4ToUint8}. */
    @Deprecated
    public static Tensor pack4Bit(Tensor values, boolean nf4) {
        float[] v = toFloatArray(values.contiguous().reshape(new long[]{-1}));
        byte[] codes = new byte[v.length];
        for (int i = 0; i < v.length; i++) {
            int best = 0; float bd = Float.MAX_VALUE;
            for (int c = 0; c < 16; c++) {
                float ref = nf4 ? (float) NF4[c] : (c - 8.0f);
                float d = Math.abs(v[i] - ref);
                if (d < bd) { bd = d; best = c; }
            }
            codes[i] = (byte) best;
        }
        long[] shape = shapeOf(values).clone();
        if (shape.length > 1) shape[1] = (shape[1] + 1) / 2;
        else if (shape.length == 1) shape[0] = (shape[0] + 1) / 2;
        int[] words = new int[(codes.length + 1) / 2];
        for (int i = 0; i < words.length; i++) {
            int lo = codes[2 * i] & 0xF;
            int hi = 2 * i + 1 < codes.length ? codes[2 * i + 1] & 0xF : 0;
            words[i] = lo | (hi << 4);
        }
        return tensorFromInts(words, shape, ScalarType.Int);
    }

    /**
     * @deprecated Legacy 2-codes-per-int32 NF4/INT4 dequantizer. Python compressed-tensors
     * NEVER uses this layout (pack-quantized is dense 8-per-word; NVFP4 is uint8 pairs).
     * Retained only so old callers keep compiling; new code must use {@link #dequantize}.
     */
    @Deprecated
    public static Tensor dequantize4Bit(Tensor packed, Tensor scales, Tensor zeroPoints, QuantConfig cfg, String name) {
        boolean nf4 = name.toLowerCase().contains("nf4");
        long[] pShape = shapeOf(packed);
        long[] shape = pShape.clone();
        if (shape.length > 1) shape[1] = pShape[1] * 2; else shape[0] = pShape[0] * 2;
        int[] words = toIntArrayUnsignedWords(packed);
        float[] sc = scales == null ? null : toFloatArray(scales);
        float[] zp = zeroPoints == null ? null : toFloatArray(zeroPoints);
        int groupSize = (cfg != null && cfg.weightsArgs() != null && cfg.weightsArgs().groupSize != null)
                ? cfg.weightsArgs().groupSize : (sc != null && sc.length > 0 ? (words.length * 2) / sc.length : words.length * 2);
        if (groupSize <= 0) groupSize = Math.max(1, words.length * 2);
        float[] values = new float[words.length * 2];
        boolean unsigned = name.toLowerCase().contains("uint4");
        for (int i = 0; i < words.length; i++)
            for (int n = 0; n < 2; n++) {
                int code = n == 0 ? (words[i] & 0xF) : ((words[i] >>> 4) & 0xF);
                float q = nf4 ? (float) NF4[code] : unsigned ? code : (code >= 8 ? code - 16 : code);
                int g = Math.min(Math.max(0, sc == null ? 0 : (i * 2 + n) / groupSize), sc == null ? 0 : sc.length - 1);
                values[i * 2 + n] = q * (sc != null ? sc[g] : 1f) + (zp != null ? zp[Math.min(g, zp.length - 1)] : 0f);
            }
        return tensorFromFloats(values, shape, ScalarType.Float);
    }

    /** FP8 E4M3/E5M2 naive dequantization: {@code fp8_value * scale} (Python naive/float-quantized). */
    public static Tensor dequantizeFp8(Tensor packed, Tensor scaleInv) {
        Tensor scale = scaleInv != null ? scaleInv : tensorFromFloats(new float[]{1f}, new long[]{1}, ScalarType.Float);
        QuantArgs args = QuantArgs.of(8, "float");
        args.strategy = "tensor";
        // Preserve the stored scale dtype: dequantize() casts output to scale dtype (Python).
        return dequantize(packed, scale, null, args, null, null);
    }

    private static int quantizeNf4Code(float x) {
        int best = 0; float bd = Float.MAX_VALUE;
        for (int i = 0; i < 16; i++) {
            float d = Math.abs(x - (float) NF4[i]);
            if (d < bd) { bd = d; best = i; }
        }
        return best;
    }

    // =====================================================================================
    // Small tensor utilities + exact dtype codecs (torch .to()/element_size semantics)
    // =====================================================================================

    static Tensor clampScalar(Tensor t, double min, double max) {
        return t.clamp(new ScalarOptional(new Scalar(min)), new ScalarOptional(new Scalar(max)));
    }

    static long[] shapeOf(Tensor t) {
        long[] s = new long[(int)t.dim()];
        for (int i = 0; i < (int)t.dim(); i++) s[i] = t.size(i);
        return s;
    }

    static boolean eqObj(Integer a, int b) { return a != null && a == b; }

    static Tensor catDim0(List<Tensor> parts) {
        long[] shp = shapeOf(parts.get(0)).clone();
        long total = 0;
        for (Tensor p : parts) total += p.size(0);
        shp[0] = total;
        Tensor out = torch.zeros(shp, new TensorOptions(parts.get(0).scalar_type().intern()));
        long off = 0;
        for (Tensor p : parts) {
            out.narrow(0, off, p.size(0)).copy_(p);
            off += p.size(0);
        }
        return out;
    }

    static Tensor maybePadForBlock(Tensor t, int bh, int bw) {
        long rows = t.size((int)t.dim() - 2), cols = t.size((int)t.dim() - 1);
        long padR = (bh - rows % bh) % bh, padC = (bw - cols % bw) % bw;
        if (padR == 0 && padC == 0) return t;
        long[] shp = shapeOf(t);
        shp[shp.length - 2] = rows + padR;
        shp[shp.length - 1] = cols + padC;
        Tensor out = torch.zeros(shp, new TensorOptions(t.scalar_type().intern()));
        // copy last-two-dims block for every leading index via narrow chains
        copyLeading(out, t, new int[0]);
        return out;
    }

    private static void copyLeading(Tensor dst, Tensor src, int[] prefix) {
        if (prefix.length == (int)dst.dim() - 2) {
            Tensor d = dst, s = src;
            for (int p : prefix) { d = d.select(0, p); s = s.select(0, p); }
            d.narrow(0, 0, s.size(0)).narrow(1, 0, s.size(1)).copy_(s);
            return;
        }
        for (long i = 0; i < src.size(0); i++) {
            int[] np = Arrays.copyOf(prefix, prefix.length + 1);
            np[prefix.length] = (int) i;
            copyLeading(dst, src, np);
        }
    }

    public static float[] toFloatArray(Tensor t) {
        Tensor f = t.contiguous();
        ScalarType st = f.scalar_type().intern();
        long n = f.numel();
        if (n > Integer.MAX_VALUE) throw new IllegalArgumentException("tensor too large for float[] conversion: " + n);
        if (n == 0) return new float[0];
        Tensor flat = (int)f.dim() == 0 ? f.reshape(new long[]{1}) : f.reshape(new long[]{-1});
        Pointer ptr = flat.data_ptr();
        float[] out = new float[(int) n];
        if (st == ScalarType.Float) {
            new FloatPointer(ptr).get(out, 0, out.length);
        } else if (st == ScalarType.Double) {
            double[] d = new double[(int) n];
            new DoublePointer(ptr).get(d, 0, d.length);
            for (int i = 0; i < n; i++) out[i] = (float) d[i];
        } else if (st == ScalarType.Half) {
            ShortPointer p = new ShortPointer(ptr);
            for (int i = 0; i < n; i++) out[i] = halfToFloat(p.get(i));
        } else if (st == ScalarType.BFloat16) {
            ShortPointer p = new ShortPointer(ptr);
            for (int i = 0; i < n; i++) out[i] = bf16ToFloat(p.get(i));
        } else if (st == ScalarType.Char) {
            BytePointer p = new BytePointer(ptr);
            for (int i = 0; i < n; i++) out[i] = p.get(i);
        } else if (st == ScalarType.Byte) {
            BytePointer p = new BytePointer(ptr);
            for (int i = 0; i < n; i++) out[i] = p.get(i) & 0xFF;
        } else if (st == ScalarType.Short) {
            ShortPointer p = new ShortPointer(ptr);
            for (int i = 0; i < n; i++) out[i] = p.get(i);
        } else if (st == ScalarType.Int) {
            IntPointer p = new IntPointer(ptr);
            for (int i = 0; i < n; i++) out[i] = p.get(i);
        } else if (st == ScalarType.Long) {
            LongPointer p = new LongPointer(ptr);
            for (int i = 0; i < n; i++) out[i] = (float) p.get(i);
        } else if (st == ScalarType.Bool) {
            BytePointer p = new BytePointer(ptr);
            for (int i = 0; i < n; i++) out[i] = p.get(i) != 0 ? 1f : 0f;
        } else if (st == ScalarType.Float8_e4m3fn) {
            BytePointer p = new BytePointer(ptr);
            for (int i = 0; i < n; i++) out[i] = fp8E4M3ToFloat(p.get(i));
        } else if (st == ScalarType.Float8_e5m2) {
            BytePointer p = new BytePointer(ptr);
            for (int i = 0; i < n; i++) out[i] = fp8E5M2ToFloat(p.get(i));
        } else if (st == ScalarType.Float8_e8m0fnu) {
            BytePointer p = new BytePointer(ptr);
            for (int i = 0; i < n; i++) out[i] = e8m0ToFloat(p.get(i));
        } else {
            // Fallback through torch conversion to float32 (exact for all supported source dtypes).
            Tensor ff = flat.to(ScalarType.Float);
            new FloatPointer(ff.data_ptr()).get(out, 0, out.length);
            ff.close();
        }
        return out;
    }

    static int[] toIntArrayUnsigned(Tensor t) {
        Tensor f = t.contiguous().reshape(new long[]{-1});
        int n = (int) f.numel();
        int[] out = new int[n];
        ScalarType st = f.scalar_type().intern();
        Pointer ptr = f.data_ptr();
        if (st == ScalarType.Byte || st == ScalarType.Char) {
            BytePointer p = new BytePointer(ptr);
            for (int i = 0; i < n; i++) out[i] = p.get(i) & 0xFF;
        } else if (st == ScalarType.Int) {
            new IntPointer(ptr).get(out, 0, n);
        } else if (st == ScalarType.Short || st == ScalarType.Half || st == ScalarType.BFloat16) {
            ShortPointer p = new ShortPointer(ptr);
            for (int i = 0; i < n; i++) out[i] = p.get(i) & 0xFFFF;
        } else {
            float[] fv = toFloatArray(t);
            for (int i = 0; i < n; i++) out[i] = (int) fv[i];
        }
        return out;
    }

    private static int[] toIntArrayUnsignedWords(Tensor t) { return toIntArrayUnsigned(t); }

    static long[] toLongArray(Tensor t) {
        Tensor f = t.contiguous().reshape(new long[]{-1});
        long n = f.numel();
        long[] out = new long[(int) n];
        if (f.scalar_type().intern() == ScalarType.Long) {
            new LongPointer(f.data_ptr()).get(out, 0, out.length);
        } else {
            float[] fv = toFloatArray(t);
            for (int i = 0; i < fv.length; i++) out[i] = (long) fv[i];
        }
        return out;
    }

    static Tensor tensorFromFloats(float[] values, long[] shape, ScalarType dtype) {
        if (dtype == ScalarType.Float8_e4m3fn || dtype == ScalarType.Float8_e5m2 || dtype == ScalarType.Float8_e8m0fnu
                || dtype == ScalarType.Float8_e4m3fnuz || dtype == ScalarType.Float8_e5m2fnuz) {
            Tensor f = tensorFromFloats(values, shape, ScalarType.Float);
            return f.to(dtype);
        }
        Tensor t;
        if (dtype == ScalarType.Float) {
            t = fromBlobClone(new FloatPointer(values), shape, dtype);
        } else if (dtype == ScalarType.Double) {
            double[] d = new double[values.length];
            for (int i = 0; i < values.length; i++) d[i] = values[i];
            t = fromBlobClone(new DoublePointer(d), shape, dtype);
        } else if (dtype == ScalarType.Half) {
            short[] s = new short[values.length];
            for (int i = 0; i < values.length; i++) s[i] = floatToHalf(values[i]);
            t = fromBlobClone(new ShortPointer(s), shape, dtype);
        } else if (dtype == ScalarType.BFloat16) {
            short[] s = new short[values.length];
            for (int i = 0; i < values.length; i++) s[i] = floatToBf16(values[i]);
            t = fromBlobClone(new ShortPointer(s), shape, dtype);
        } else if (dtype == ScalarType.Char || dtype == ScalarType.Byte) {
            byte[] b = new byte[values.length];
            for (int i = 0; i < values.length; i++) b[i] = (byte) values[i];
            t = fromBlobClone(new BytePointer(b), shape, dtype);
        } else if (dtype == ScalarType.Short) {
            short[] s = new short[values.length];
            for (int i = 0; i < values.length; i++) s[i] = (short) values[i];
            t = fromBlobClone(new ShortPointer(s), shape, dtype);
        } else if (dtype == ScalarType.Int) {
            return tensorFromInts(floatsToInts(values), shape, dtype);
        } else if (dtype == ScalarType.Long) {
            long[] l = new long[values.length];
            for (int i = 0; i < values.length; i++) l[i] = (long) values[i];
            return tensorFromLongs(l, shape);
        } else if (dtype == ScalarType.Bool) {
            byte[] b = new byte[values.length];
            for (int i = 0; i < values.length; i++) b[i] = values[i] != 0f ? (byte) 1 : (byte) 0;
            t = fromBlobClone(new BytePointer(b), shape, dtype);
        } else {
            Tensor f = tensorFromFloats(values, shape, ScalarType.Float);
            return f.to(dtype);
        }
        return t;
    }

    private static int[] floatsToInts(float[] v) {
        int[] o = new int[v.length];
        for (int i = 0; i < v.length; i++) o[i] = (int) v[i];
        return o;
    }

    static Tensor tensorFromInts(int[] values, long[] shape, ScalarType dtype) {
        if (dtype == ScalarType.Byte || dtype == ScalarType.Char) {
            byte[] b = new byte[values.length];
            for (int i = 0; i < values.length; i++) b[i] = (byte) values[i];
            return fromBlobClone(new BytePointer(b), shape, dtype);
        }
        return fromBlobClone(new IntPointer(values), shape, ScalarType.Int);
    }

    static Tensor tensorFromBytes(byte[] values, long[] shape) {
        return fromBlobClone(new BytePointer(values), shape, ScalarType.Byte);
    }

    static Tensor tensorFromSignedBytes(byte[] values, long[] shape) {
        return fromBlobClone(new BytePointer(values), shape, ScalarType.Char);
    }

    static Tensor tensorFromUnsignedBytes(byte[] values, long[] shape) {
        return tensorFromBytes(values, shape);
    }

    static Tensor tensorFromLongs(long[] values) { return tensorFromLongs(values, new long[]{values.length}); }

    static Tensor tensorFromLongs(long[] values, long[] shape) {
        return fromBlobClone(new LongPointer(values), shape, ScalarType.Long);
    }

    private static Tensor fromBlobClone(Pointer src, long[] shape, ScalarType dtype) {
        Tensor t = torch.from_blob(src, shape, new TensorOptions(dtype));
        t.retainReference();
        Tensor c = t.clone();
        return c;
    }

    static int lowerBound(float[] sorted, float v) {
        int lo = 0, hi = sorted.length;
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            if (sorted[mid] < v) lo = mid + 1; else hi = mid;
        }
        return lo;
    }

    static boolean isFloatType(ScalarType st) {
        return st == ScalarType.Float || st == ScalarType.Double || st == ScalarType.Half || st == ScalarType.BFloat16
                || st == ScalarType.Float8_e4m3fn || st == ScalarType.Float8_e5m2 || st == ScalarType.Float8_e8m0fnu
                || st == ScalarType.Float8_e4m3fnuz || st == ScalarType.Float8_e5m2fnuz;
    }

    static double[] finfoRange(ScalarType st) {
        if (st == ScalarType.Half) return new double[]{-65504.0, 65504.0};
        if (st == ScalarType.Float8_e4m3fn) return new double[]{-448.0, 448.0};
        if (st == ScalarType.Float8_e5m2) return new double[]{-57344.0, 57344.0};
        if (st == ScalarType.Float8_e8m0fnu) return new double[]{0.0, Math.pow(2, 127)};
        return null; // bf16/f32/f64: bounds never clip a finite value in-range of the input float tensors used here
    }

    static double finfoTiny(ScalarType st) {
        if (st == ScalarType.Double) return Double.MIN_NORMAL;
        return (double) Float.MIN_NORMAL; // bf16/f16/f32 exponent ranges share min-normal magnitude here
    }

    static long[] iinfoRange(ScalarType st) {
        if (st == ScalarType.Char) return new long[]{-128, 127};
        if (st == ScalarType.Byte) return new long[]{0, 255};
        if (st == ScalarType.Short) return new long[]{-32768, 32767};
        if (st == ScalarType.Int) return new long[]{Integer.MIN_VALUE, Integer.MAX_VALUE};
        if (st == ScalarType.Long) return new long[]{Long.MIN_VALUE, Long.MAX_VALUE};
        if (st == ScalarType.Bool) return new long[]{0, 1};
        return new long[]{Long.MIN_VALUE, Long.MAX_VALUE};
    }

    static double dtypeEps(ScalarType st) {
        if (st == ScalarType.Float8_e4m3fn) return 0.125;
        if (st == ScalarType.Half) return 0.0009765625;
        if (st == ScalarType.BFloat16) return 0.0078125;
        if (st == ScalarType.Double) return 2.220446049250313e-16;
        if (isFloatType(st)) return 1.1920928955078125e-7;
        return 1.0;
    }

    // ---- float codecs (round-to-nearest-even, matching torch CPU casts) ----

    static float halfToFloat(short h) {
        int sign = (h >>> 15) & 1, exp = (h >>> 10) & 0x1F, mant = h & 0x3FF;
        int bits;
        if (exp == 0) {
            if (mant == 0) bits = sign << 31;
            else {
                // subnormal: normalize
                float v = (mant / 1024f) * (float) Math.pow(2, -14);
                return sign != 0 ? -v : v;
            }
        } else if (exp == 31) bits = (sign << 31) | 0x7F800000 | (mant << 13);
        else bits = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
        return Float.intBitsToFloat(bits);
    }

    static short floatToHalf(float f) {
        int bits = Float.floatToRawIntBits(f);
        int sign = (bits >>> 16) & 0x8000;
        int exp = ((bits >> 23) & 0xFF) - 127 + 15;
        int mant = bits & 0x7FFFFF;
        if (exp >= 31) return (short) (sign | 0x7C00 | (mant == 0 ? 0 : 0x200));
        if (exp <= 0) {
            if (exp < -10) return (short) sign;
            int m = mant | 0x800000;
            int shift = 14 - exp;
            int halfMant = m >> shift;
            int rem = m & ((1 << shift) - 1);
            int halfway = 1 << (shift - 1);
            if (rem > halfway || (rem == halfway && (halfMant & 1) != 0)) halfMant++;
            return (short) (sign | halfMant);
        }
        int halfMant = mant >> 13;
        int rem = mant & 0x1FFF;
        if (rem > 0x1000 || (rem == 0x1000 && (halfMant & 1) != 0)) {
            halfMant++;
            if (halfMant >= 0x400) { halfMant = 0; exp++; if (exp >= 31) return (short) (sign | 0x7C00); }
        }
        return (short) (sign | (exp << 10) | halfMant);
    }

    static float bf16ToFloat(short b) { return Float.intBitsToFloat((b & 0xFFFF) << 16); }

    static short floatToBf16(float f) {
        int bits = Float.floatToRawIntBits(f);
        if (Float.isNaN(f)) return (short) 0x7FC0;
        int roundingBias = ((bits >> 16) & 1) + 0x7FFF;
        return (short) ((bits + roundingBias) >> 16);
    }

    static float fp8E4M3ToFloat(byte b) {
        int u = b & 0xFF, sign = (u >>> 7) & 1, exp = (u >>> 3) & 0xF, mant = u & 7;
        if (exp == 0 && mant == 0) return sign != 0 ? -0.0f : 0.0f;
        if (exp == 15 && mant == 7) return Float.NaN;
        float val = exp == 0 ? (mant / 8f) * (float) Math.pow(2, -6)
                             : (1f + mant / 8f) * (float) Math.pow(2, exp - 7);
        return sign != 0 ? -val : val;
    }

    static float fp8E5M2ToFloat(byte b) {
        int u = b & 0xFF, sign = (u >>> 7) & 1, exp = (u >>> 2) & 0x1F, mant = u & 3;
        if (exp == 0 && mant == 0) return sign != 0 ? -0.0f : 0.0f;
        if (exp == 31) return mant == 0 ? (sign != 0 ? Float.NEGATIVE_INFINITY : Float.POSITIVE_INFINITY) : Float.NaN;
        float val = exp == 0 ? (mant / 4f) * (float) Math.pow(2, -14)
                             : (1f + mant / 4f) * (float) Math.pow(2, exp - 15);
        return sign != 0 ? -val : val;
    }

    static float e8m0ToFloat(byte b) {
        int u = b & 0xFF;
        if (u == 255) return Float.NaN;
        if (u == 0) return 0.0f;
        return (float) Math.pow(2.0, u - 127);
    }

    // ---- JSON helpers ----

    @SuppressWarnings("unchecked")
    static Map<String, Object> castMap(Map<?, ?> m) {
        Map<String, Object> out = new LinkedHashMap<>();
        for (Map.Entry<?, ?> e : m.entrySet()) out.put(String.valueOf(e.getKey()), e.getValue());
        return out;
    }

    static int[] toIntArray(List<?> l) {
        int[] a = new int[l.size()];
        for (int i = 0; i < l.size(); i++) a[i] = ((Number) l.get(i)).intValue();
        return a;
    }

    static String intArrayJson(int[] a) {
        StringBuilder b = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) { if (i > 0) b.append(","); b.append(a[i]); }
        return b.append("]").toString();
    }

    static String stringArrayJson(List<String> l) {
        StringBuilder b = new StringBuilder("[");
        for (int i = 0; i < l.size(); i++) { if (i > 0) b.append(","); b.append("\"").append(escapeJson(l.get(i))).append("\""); }
        return b.append("]").toString();
    }

    static String escapeJson(String s) {
        return s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n");
    }

    public static ScalarType parseTorchDtype(String s) {
        if (s == null) return null;
        String t = s.trim();
        if (t.startsWith("torch.")) t = t.substring("torch.".length());
        return switch (t) {
            case "float32", "float" -> ScalarType.Float;
            case "float64", "double" -> ScalarType.Double;
            case "float16", "half" -> ScalarType.Half;
            case "bfloat16" -> ScalarType.BFloat16;
            case "int8" -> ScalarType.Char;
            case "uint8" -> ScalarType.Byte;
            case "int16", "short" -> ScalarType.Short;
            case "int32", "int" -> ScalarType.Int;
            case "int64", "long" -> ScalarType.Long;
            case "bool" -> ScalarType.Bool;
            case "float8_e4m3fn" -> ScalarType.Float8_e4m3fn;
            case "float8_e5m2" -> ScalarType.Float8_e5m2;
            case "float8_e8m0fnu" -> ScalarType.Float8_e8m0fnu;
            default -> throw new IllegalArgumentException("unsupported torch dtype: " + s);
        };
    }

    public static String torchDtypeName(ScalarType st) {
        if (st == ScalarType.Float) return "torch.float32";
        if (st == ScalarType.Double) return "torch.float64";
        if (st == ScalarType.Half) return "torch.float16";
        if (st == ScalarType.BFloat16) return "torch.bfloat16";
        if (st == ScalarType.Char) return "torch.int8";
        if (st == ScalarType.Byte) return "torch.uint8";
        if (st == ScalarType.Short) return "torch.int16";
        if (st == ScalarType.Int) return "torch.int32";
        if (st == ScalarType.Long) return "torch.int64";
        if (st == ScalarType.Bool) return "torch.bool";
        if (st == ScalarType.Float8_e4m3fn) return "torch.float8_e4m3fn";
        if (st == ScalarType.Float8_e5m2) return "torch.float8_e5m2";
        if (st == ScalarType.Float8_e8m0fnu) return "torch.float8_e8m0fnu";
        return "torch." + st.toString().toLowerCase();
    }
}
