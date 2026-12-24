package ai.huggingface.safetensors.acceleration;

import ai.huggingface.safetensors.compress.CompressedTensors;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * End-to-end compressed-tensors checkpoint loader (1:1 with Python compressed-tensors):
 * fast batched I/O via {@link FastSafeLoader} + zero-copy Tensor views +
 * format-dispatched dequantization (pack-quantized / naive / int/float-quantized /
 * nvfp4 / mxfp4 / mxfp6 / mxfp8 / lut-b) driven by the {@code quantization_config}
 * metadata written by Python's {@code QuantizationConfig.model_dump_json()}.
 */
public final class CompressedFile implements AutoCloseable {
    private final FastSafeLoader loader;
    private final Map<String, String> metadata;

    public CompressedFile(Path file) throws IOException {
        this(file, new FastSafeLoader.Options());
    }
    public CompressedFile(Path file, FastSafeLoader.Options opts) throws IOException {
        this.loader = new FastSafeLoader(file, opts);
        this.metadata = loader.metadata();
    }

    public Map<String, String> metadata() { return metadata; }
    public Map<String, FastSafeLoader.TensorEntry> entries() { return loader.entries(); }

    /** Parsed {@code quantization_config} (Python QuantizationConfig). */
    public CompressedTensors.QuantConfig quantizationConfig() {
        return CompressedTensors.QuantConfig.fromMetadata(metadata);
    }

    /** Load compressed tensors and return dequantized PyTorch Tensors. */
    public Map<String, Tensor> loadDequantized() throws IOException {
        Map<String, Tensor> raw = loader.loadAll();
        return CompressedTensors.dequantize(raw, metadata);
    }

    /**
     * Compress a dense weight map with an explicit Python-equivalent scheme and save
     * as safetensors with the exact {@code quantization_config} JSON. Returns the
     * compressed tensor map that was written.
     */
    public static Map<String, Tensor> quantizeAndSave(Map<String, Tensor> tensors, Path out,
                                                      CompressedTensors.QuantScheme scheme) throws IOException {
        CompressedTensors.QuantArgs w = scheme.weights;
        String fmt = scheme.format != null ? scheme.format : CompressedTensors.inferFormat(scheme);
        Map<String, Tensor> compressed = CompressedTensors.compress(tensors, scheme);
        String cfgJson = CompressedTensors.quantizationConfigJson(scheme, fmt);
        Map<String, String> meta = new LinkedHashMap<>();
        meta.put("format", "pt");
        meta.put("quantization_config", cfgJson);
        ai.huggingface.safetensors.SafeTensors.saveFile(compressed, out, meta);
        return compressed;
    }

    /** Default: INT4 pack-quantized, group_size=128, asymmetric, bf16 scales (typical GPTQ/AWQ-style checkpoint). */
    public static Map<String, Tensor> quantizeAndSave(Map<String, Tensor> tensors, Path out) throws IOException {
        CompressedTensors.QuantArgs w = CompressedTensors.QuantArgs.of(4, "int");
        w.groupSize = 128; w.symmetric = false; w.scaleDtype = ScalarType.BFloat16; w.normalize();
        CompressedTensors.QuantScheme scheme = new CompressedTensors.QuantScheme();
        scheme.weights = w; scheme.format = CompressedTensors.FORMAT_PACK;
        return quantizeAndSave(tensors, out, scheme);
    }

    @Override public void close() { loader.close(); }

    /** File size in bytes (for compression-ratio reporting). */
    public static long fileSize(Path p) throws IOException { return Files.size(p); }

    @SuppressWarnings("unused")
    private static Tensor unused(Tensor t) { return t.to(ScalarType.Float); }
}
