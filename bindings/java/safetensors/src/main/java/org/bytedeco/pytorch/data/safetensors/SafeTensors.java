package org.bytedeco.pytorch.data.safetensors;
import org.bytedeco.pytorch.optim.options.*;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.StringTensorDictItem;
import org.bytedeco.pytorch.data.safetensors.format.SafeTensorDType;
import org.bytedeco.pytorch.data.serialize.WeightBagModule;
import org.bytedeco.pytorch.llm.transformers.loading.SafeNamedParameters;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.EmbeddingImpl;

import java.io.EOFException;
import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * High-performance safetensors reader/writer with optional zero-copy
 * {@link Tensor} views over memory-mapped file regions via {@code torch.from_blob}.
 *
 * <p>Format (https://huggingface.co/docs/safetensors):
 * <pre>
 *   u64 header_len | utf-8 JSON header | raw little-endian tensor bytes
 * </pre>
 *
 * <p>Load paths:
 * <pre>
 *   // A) inject into an existing architecture-aware Module
 *   Map&lt;String, Tensor&gt; weights = SafeTensors.loadAsTensors(file, true);
 *   SafeTensors.loadIntoModule(module, weights, true);
 *
 *   // B) build a trainable typed Module from arbitrary safetensors (no Java
 *   //    architecture class required — Linear/Embedding/LayerNorm/… inferred)
 *   WeightBagModule bag = SafeTensors.toModule(file);
 *   bag.freezePrefix("embedding_layer.");
 *   Adam opt = new Adam(bag.parameters(), new AdamOptions(1e-4));
 *   bag.saveSafetensors(new File("finetuned.safetensors"));
 * </pre>
 */
public final class SafeTensors {
    /**
     * Prefer zero-copy {@code from_blob} when a tensor payload is at least this
     * large. Smaller tensors are always copied so short-lived maps stay safe.
     */
    private static final long LARGE_MMAP_THRESHOLD = 1L * 1024 * 1024; // 1 MiB

    /**
     * {@link FileChannel#map} size argument is effectively limited to
     * {@link Integer#MAX_VALUE} (~2 GiB) on HotSpot. Whole-file maps for
     * single-shard models like Llama-1B (~2.5 GiB) fail with
     * {@code Size exceeds Integer.MAX_VALUE}; map per-tensor (or chunk) instead.
     */
    private static final long MAX_MAP_BYTES = Integer.MAX_VALUE;

    /**
     * Strong references to mmap buffers that back zero-copy tensors. Without
     * this, the GC can reclaim a {@link MappedByteBuffer} while a
     * {@code from_blob} Tensor still points into it.
     */
    private static final List<MappedByteBuffer> PINNED_MAPS =
            Collections.synchronizedList(new ArrayList<>());

    private SafeTensors() {}

    // ---- public API ---------------------------------------------------------

    /** Lazy / mmap-backed tensor map (preferred for large models). */
    public static Map<String, Tensor> loadAsTensors(File file) throws IOException {
        return loadAsTensors(file, true);
    }

    /**
     * @param zeroCopy when true, tensors above the mmap threshold share the
     *                 file mapping via {@code from_blob}; otherwise data is copied.
     *                 The mapping is pinned for process lifetime so tensors remain valid.
     */
    public static Map<String, Tensor> loadAsTensors(File file, boolean zeroCopy) throws IOException {
        return loadAsTensors(file, zeroCopy, null);
    }

    /**
     * Load a safetensors file, optionally placing the tensors directly on a
     * target device.
     *
     * <p>When {@code device} is non-{@code null} each tensor is allocated on
     * that device and the raw bytes are copied into device memory in one go —
     * the data never materialises as a CPU tensor first, so there is no
     * CPU→device staging copy.
     *
     * @param device target device, or {@code null} for the default (CPU)
     */
    public static Map<String, Tensor> loadAsTensors(File file, boolean zeroCopy,
                                                    org.bytedeco.pytorch.Device device) throws IOException {
        try (RandomAccessFile raf = new RandomAccessFile(file, "r");
             FileChannel ch = raf.getChannel()) {
            HeaderInfo hi = readHeader(ch);
            Map<String, TensorMeta> meta = parseHeader(hi.json);

            // ★★★ 官方完整性校验（对齐 safetensors/src/tensor.rs 的 validate）★★★
            // 校验：偏移严格连续 / 字节数与 shape×dtype 位宽一致 / 无溢出 / 文件被完整覆盖。
            // 之前完全没有这层校验 —— 损坏或恶意文件会静默产生错误张量。
            validateHeader(meta, hi, ch.size());

            Map<String, Tensor> out = new LinkedHashMap<>();

            long dataLen = ch.size() - hi.dataOffset;
            // Whole-file mmap only when the data region fits in one map (≤ ~2 GiB).
            // Larger single-shard checkpoints (e.g. Llama-1B) use per-tensor maps.
            MappedByteBuffer wholeMap = null;
            if (zeroCopy && dataLen > 0 && dataLen <= MAX_MAP_BYTES) {
                wholeMap = ch.map(FileChannel.MapMode.READ_ONLY, hi.dataOffset, dataLen);
                wholeMap.order(ByteOrder.LITTLE_ENDIAN);
                PINNED_MAPS.add(wholeMap);
            }

            for (Map.Entry<String, TensorMeta> e : meta.entrySet()) {
                String name = e.getKey();
                TensorMeta m = e.getValue();
                SafeDType dtype = SafeDType.fromString(m.dtype);
                if (dtype == null) {
                    throw new IOException("unknown safetensors dtype: " + m.dtype + " for tensor " + name);
                }
                long start = m.dataOffsets[0];
                long end = m.dataOffsets[1];
                long nbytes = end - start;
                long[] shape = m.shape;

                Tensor t;
                if (device != null) {
                    // Direct-to-device load: read the raw bytes once and write
                    // them straight into device memory.
                    t = loadToDevice(ch, hi, start, nbytes, shape, dtype, device);
                } else if (zeroCopy && nbytes >= LARGE_MMAP_THRESHOLD
                        && start >= 0 && start + nbytes <= dataLen
                        && dtype.isNativeLayout()
                        && nbytes <= MAX_MAP_BYTES) {
                    if (wholeMap != null) {
                        t = fromMappedRegion(wholeMap, start, nbytes, shape, dtype);
                    } else {
                        // Per-tensor mmap — works for files larger than Integer.MAX_VALUE.
                        MappedByteBuffer slice = ch.map(
                                FileChannel.MapMode.READ_ONLY,
                                hi.dataOffset + start,
                                nbytes);
                        slice.order(ByteOrder.LITTLE_ENDIAN);
                        PINNED_MAPS.add(slice);
                        t = fromMappedRegion(slice, 0, nbytes, shape, dtype);
                    }
                } else {
                    if (nbytes > Integer.MAX_VALUE) {
                        throw new IOException("tensor too large to copy: " + name + " (" + nbytes + " bytes)");
                    }
                    // FileChannel.read may return partial; loop until full or EOF.
                    ByteBuffer buf = ByteBuffer.allocateDirect((int) nbytes).order(ByteOrder.LITTLE_ENDIAN);
                    ch.position(hi.dataOffset + start);
                    int got = 0;
                    while (buf.hasRemaining()) {
                        int n = ch.read(buf);
                        if (n < 0) {
                            throw new EOFException("short read for " + name
                                    + " got=" + got + " need=" + nbytes
                                    + " (file may be truncated)");
                        }
                        got += n;
                    }
                    buf.flip();
                    t = copyBufferToTensor(buf, shape, dtype);
                }
                out.put(name, t);
            }
            return out;
        }
    }

    /**
     * Read a tensor's raw bytes and place them directly on {@code device}.
     *
     * <p>The payload is memory-mapped (zero-copy) and exposed as a CPU tensor
     * via {@code at::from_blob} — no byte is ever copied into a Java array and
     * no intermediate fp32 tensor is materialised.  A single
     * {@code dst.copy_(src)} then performs the host→device transfer.
     *
     * <p><b>Why not {@code from_blob(..., target_device=device)}?</b>  That
     * overload makes torch <i>alias</i> the host pointer and only relabels the
     * device — verified experimentally: overwriting the host bytes changes the
     * "device" tensor's values.  It is therefore unusable for a real
     * checkpoint load, and {@code copy_} is the correct primitive.
     *
     * <p><b>Memory:</b> the destination is allocated once on the device and the
     * source is a <i>view</i> over the mmap — so the peak cost is
     * {@code 1 × tensor} on the device plus the file mapping, never
     * {@code 2 × model}.  (The previous implementation built a fp32 Java
     * array first, which needed {@code 2 ×} the bf16 size in host RAM per
     * tensor and OOM'd a 16 GB Mac for a 3 B-parameter checkpoint.)
     *
     * <p>Dtypes whose on-disk layout is not byte-identical to the torch
     * representation ({@code BOOL}) fall back to the decoding path, because
     * the byte-level view would be wrong.
     */
    private static Tensor loadToDevice(FileChannel ch, HeaderInfo hi, long start, long nbytes,
                                       long[] shape, SafeDType dtype,
                                       org.bytedeco.pytorch.Device device) throws IOException {
        // BOOL is packed by torch — a raw byte view would be incorrect.
        if (dtype == SafeDType.BOOL) {
            Tensor cpu = loadCpuTensor(ch, hi, start, nbytes, shape, dtype);
            org.bytedeco.pytorch.TensorOptions opts =
                    new org.bytedeco.pytorch.TensorOptions(dtype.toTorch());
            opts = opts.device(new org.bytedeco.pytorch.DeviceOptional(device));
            org.bytedeco.pytorch.Tensor dst =
                    org.bytedeco.pytorch.global.torch.zeros(shape, opts);
            dst.copy_(cpu);
            return dst;
        }

        // Byte-exact CPU view over the payload: mmap when possible, otherwise
        // a direct (off-heap) buffer.  Both are little-endian, matching the
        // safetensors layout.
        BytePointer ptr;
        ByteBuffer heapCopy = null;
        if (nbytes <= MAX_MAP_BYTES) {
            MappedByteBuffer region = ch.map(FileChannel.MapMode.READ_ONLY,
                    hi.dataOffset + start, nbytes);
            region.order(ByteOrder.LITTLE_ENDIAN);
            PINNED_MAPS.add(region);
            ptr = new BytePointer(region);
        } else {
            if (nbytes > Integer.MAX_VALUE) {
                throw new IOException("tensor too large for a single read: " + nbytes + " bytes");
            }
            heapCopy = ByteBuffer.allocateDirect((int) nbytes).order(ByteOrder.LITTLE_ENDIAN);
            ch.position(hi.dataOffset + start);
            int got = 0;
            while (heapCopy.hasRemaining()) {
                int n = ch.read(heapCopy);
                if (n < 0) {
                    throw new EOFException("short read: got=" + got + " need=" + nbytes);
                }
                got += n;
            }
            heapCopy.flip();
            ptr = new BytePointer(heapCopy);
        }

        // 1) CPU view over the raw bytes — no copy, no dtype promotion.
        org.bytedeco.pytorch.TensorOptions cpuOpts =
                new org.bytedeco.pytorch.TensorOptions(dtype.toTorch());
        org.bytedeco.pytorch.Tensor src = org.bytedeco.pytorch.global.torch.from_blob(
                ptr, shape, cpuOpts);
        src.retainReference();
        if (heapCopy != null) {
            PINNED_BUFFERS.add(heapCopy);
        }

        // 2) Allocate the destination ONCE on the device and copy into it.
        org.bytedeco.pytorch.TensorOptions devOpts =
                new org.bytedeco.pytorch.TensorOptions(dtype.toTorch());
        devOpts = devOpts.device(new org.bytedeco.pytorch.DeviceOptional(device));
        org.bytedeco.pytorch.Tensor dst =
                org.bytedeco.pytorch.global.torch.empty(shape, devOpts,
                        new org.bytedeco.pytorch.MemoryFormatOptional());
        dst.copy_(src);
        return dst;
    }

    /**
     * Strong references to off-heap direct buffers backing device tensors.
     */
    private static final List<ByteBuffer> PINNED_BUFFERS =
            Collections.synchronizedList(new ArrayList<>());

    /**
     * Read a tensor's raw bytes into a plain CPU tensor (no device involved).
     */
    private static Tensor loadCpuTensor(FileChannel ch, HeaderInfo hi, long start, long nbytes,
                                        long[] shape, SafeDType dtype) throws IOException {
        if (nbytes > Integer.MAX_VALUE) {
            throw new IOException("tensor too large to copy: " + nbytes + " bytes");
        }
        ByteBuffer buf = ByteBuffer.allocateDirect((int) nbytes).order(ByteOrder.LITTLE_ENDIAN);
        ch.position(hi.dataOffset + start);
        int got = 0;
        while (buf.hasRemaining()) {
            int n = ch.read(buf);
            if (n < 0) {
                throw new EOFException("short read: got=" + got + " need=" + nbytes);
            }
            got += n;
        }
        buf.flip();
        return copyBufferToTensor(buf, shape, dtype);
    }

    /**
     * Drop pinned mmap references. Only call when you are certain no zero-copy
     * tensors loaded by this class are still in use.
     */
    public static void releasePinnedMaps() {
        PINNED_MAPS.clear();
    }

    /**
     * The number of pinned mmap regions.
     *
     * <p>Used by the device-direct loader to check that a shard's file
     * mappings were released after the shard was copied onto the
     * accelerator.</p>
     */
    public static int pinnedMapCount() {
        return PINNED_MAPS.size();
    }

    /**
     * Releases the mmap regions pinned since the given mark.
     *
     * <p>★ Why this exists: the device-direct loader maps every tensor of a
     * shard, copies it into device memory, and then keeps the mapping pinned
     * for the lifetime of the process. On a 16 GB Mac that means the MPS
     * allocation (7.75 GB for a 3 B bf16 checkpoint) <i>plus</i> the pinned
     * file pages (another 7.5 GB) exceed the physical memory — the process is
     * killed by the OS before it can report an error.</p>
     *
     * <p>Once a shard has been copied to the device, its mapping is dead
     * weight: the device tensor owns its own storage. Releasing the pin lets
     * the kernel evict those pages.</p>
     *
     * @param mark the value returned by {@link #pinMark()} before the shard
     */
    public static void releasePinnedMapsSince(int mark) {
        synchronized (PINNED_MAPS) {
            while (PINNED_MAPS.size() > mark) {
                PINNED_MAPS.remove(PINNED_MAPS.size() - 1);
            }
        }
    }

    /**
     * A mark for {@link #releasePinnedMapsSince(int)}.
     */
    public static int pinMark() {
        return PINNED_MAPS.size();
    }

    // ---- torch.load / safetensors.torch.load_file parity -----------------------

    /**
     * Python {@code safetensors.torch.load_file(path)} / {@code torch.load(..., weights_only=True)}
     * equivalent for a single {@code .safetensors} file (or a HF model directory / index).
     *
     * <p>Always returns {@code Map&lt;String, Tensor&gt;}. Use {@link #toModule} /
     * {@link WeightBagModule#fromSafetensors} when a trainable Module is needed.
     */
    public static Map<String, Tensor> loadFile(File file) throws IOException {
        return loadFile(file, LoadOptions.defaults());
    }

    public static Map<String, Tensor> loadFile(String path) throws IOException {
        return loadFile(new File(path), LoadOptions.defaults());
    }

    public static Map<String, Tensor> loadFile(Path path) throws IOException {
        return loadFile(path.toFile(), LoadOptions.defaults());
    }

    /**
     * @param weightsOnly kept for API parity with {@code torch.load}; this method
     *                    always returns a tensor map (never a Module)
     * @param device      {@code map_location} target; {@code null} keeps host/mmap placement
     * @param strict      reserved for inject paths; no-op for pure tensor maps
     */
    public static Map<String, Tensor> loadFile(File file, boolean weightsOnly,
                                               Device device, boolean strict) throws IOException {
        LoadOptions opts = LoadOptions.builder()
                .weightsOnly(weightsOnly)
                .mapLocation(device)
                .strict(strict)
                .build();
        return loadFile(file, opts);
    }

    public static Map<String, Tensor> loadFile(String path, boolean weightsOnly,
                                               Device device, boolean strict) throws IOException {
        return loadFile(new File(path), weightsOnly, device, strict);
    }

    /**
     * Full options path. When {@code file} is a directory or an {@code *.index.json},
     * delegates to {@link ShardedSafeTensors}.
     */
    public static Map<String, Tensor> loadFile(File file, LoadOptions opts) throws IOException {
        Objects.requireNonNull(file, "file");
        if (opts == null) opts = LoadOptions.defaults();
        if (file.isDirectory()) {
            return ShardedSafeTensors.loadDirectory(file.toPath(), opts);
        }
        String name = file.getName().toLowerCase();
        if (name.endsWith(".index.json") || name.endsWith("index.json")) {
            return ShardedSafeTensors.loadIndex(file.toPath(), opts);
        }
        if (!file.isFile()) {
            throw new IOException("not a file: " + file);
        }
        Map<String, Tensor> weights = loadAsTensors(file, opts.zeroCopy);
        if (opts.dequantFp8) {
            weights = ShardedSafeTensors.tryDequantFp8(weights);
        }
        return applyMapLocation(weights, opts);
    }

    public static Map<String, Tensor> loadFile(Path path, LoadOptions opts) throws IOException {
        return loadFile(path.toFile(), opts);
    }

    public static Map<String, Tensor> loadFile(String path, LoadOptions opts) throws IOException {
        return loadFile(new File(path), opts);
    }

    /**
     * Apply {@link LoadOptions#mapLocation} and optional {@link LoadOptions#dtype}
     * cast to every tensor. No-op when both are null.
     *
     * <p>Used by {@link ShardedSafeTensors} and {@link #loadFile} so device placement
     * is consistent across single-file and multi-shard loads.
     *
     * <p>Note: these bindings expose {@code Tensor.to(Device, ScalarType)} (no
     * single-arg {@code to(Device)}); we always pass the current scalar type when
     * only moving device.
     */
    public static Map<String, Tensor> applyMapLocation(Map<String, Tensor> weights, LoadOptions opts) {
        if (weights == null || weights.isEmpty()) return weights;
        if (opts == null) return weights;
        Device device = opts.mapLocation;
        ScalarType dtype = opts.dtype;
        if (device == null && dtype == null) return weights;

        Map<String, Tensor> out = new LinkedHashMap<>(weights.size());
        for (Map.Entry<String, Tensor> e : weights.entrySet()) {
            String key = e.getKey();
            Tensor t = e.getValue();
            if (t == null) {
                out.put(key, null);
                continue;
            }
            try {
                if (t.isNull() || !t.defined()) {
                    out.put(key, t);
                    continue;
                }
                Tensor moved = t;
                if (device != null && dtype != null) {
                    moved = t.to(device, dtype);
                } else if (device != null) {
                    moved = t.to(device, t.scalar_type());
                } else {
                    // dtype-only cast (stay on current device)
                    moved = t.to(dtype);
                }
                // Retain so ByVal return is not GC'd under the map
                if (moved != null && !moved.isNull()) {
                    try { moved.retainReference(); } catch (Throwable ignored) {}
                }
                out.put(key, moved);
            } catch (Throwable ex) {
                System.err.println("SafeTensors.applyMapLocation: skip '" + key + "': " + ex);
                out.put(key, t);
            }
        }
        return out;
    }

    /**
     * Move / cast a single tensor map without a full {@link LoadOptions} bag.
     */
    public static Map<String, Tensor> applyMapLocation(Map<String, Tensor> weights, Device device) {
        if (device == null) return weights;
        return applyMapLocation(weights, LoadOptions.builder().mapLocation(device).build());
    }

    public static Map<String, Tensor> applyMapLocation(Map<String, Tensor> weights, String deviceSpec) {
        if (deviceSpec == null || deviceSpec.isBlank()) return weights;
        return applyMapLocation(weights, LoadOptions.parseDevice(deviceSpec));
    }

    /** List tensor names without loading data. */
    public static List<String> listTensors(File file) throws IOException {
        try (RandomAccessFile raf = new RandomAccessFile(file, "r");
             FileChannel ch = raf.getChannel()) {
            HeaderInfo hi = readHeader(ch);
            return new ArrayList<>(parseHeader(hi.json).keySet());
        }
    }

    /**
     * Write tensors to a safetensors file (copy-out; always little-endian).
     */
    public static void save(Map<String, Tensor> tensors, File file) throws IOException {
        save(tensors, file, null);
    }

    public static void save(Map<String, Tensor> tensors, File file, Map<String, String> metadata) throws IOException {
        // Materialize contiguous CPU copies and compute offsets.
        // Defensive: skip null / undefined / dangling @ByRef handles so a single
        // bad leaf (e.g. BatchNorm num_batches_tracked after retain failed) does
        // not SIGSEGV the whole save.
        Map<String, byte[]> payloads = new LinkedHashMap<>();
        Map<String, TensorMeta> metas = new LinkedHashMap<>();
        long offset = 0;
        for (Map.Entry<String, Tensor> e : tensors.entrySet()) {
            String name = e.getKey();
            Tensor src = e.getValue();
            if (src == null || src.isNull()) continue;
            Tensor t;
            try {
                if (!src.defined()) continue;
                // Retain first so contiguous()/cpu() can't race a temporary ByRef.
                t = new Tensor(src).contiguous().cpu();
            } catch (Throwable ex) {
                System.err.println("SafeTensors.save: skip '" + name + "': " + ex);
                continue;
            }
            if (t == null || t.isNull() || !t.defined()) continue;
            SafeDType dtype = SafeDType.fromTorch(t.scalar_type());
            long[] shape = shapeOf(t);
            byte[] raw = tensorToBytes(t, dtype);
            long[] offs = new long[]{offset, offset + raw.length};
            offset += raw.length;
            payloads.put(name, raw);
            metas.put(name, new TensorMeta(dtype.typeName(), shape, offs));
        }
        if (payloads.isEmpty()) {
            // 允许「零张量」：有些推荐模型本身就是无参数子模块
            // （例如 DeepFM 的 FFM 交互项），它的「结构」就是完整定义。
            // 这种情况下写出一个合法的空 safetensors（只有 header，没有数据块），
            // 保证目录结构与有参数的模型完全一致，可以正常被 load_file 读回。
            String emptyHeader = buildHeaderJson(metas, metadata);
            byte[] headerBytes = padHeader(emptyHeader);
            try (RandomAccessFile raf = new RandomAccessFile(file, "rw");
                 FileChannel ch = raf.getChannel()) {
                raf.setLength(0);
                ByteBuffer lenBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
                lenBuf.putLong(headerBytes.length);
                lenBuf.flip();
                ch.write(lenBuf);
                ch.write(ByteBuffer.wrap(headerBytes));
            }
            return;
        }

        String headerJson = buildHeaderJson(metas, metadata);
        byte[] headerBytes = padHeader(headerJson);

        try (RandomAccessFile raf = new RandomAccessFile(file, "rw");
             FileChannel ch = raf.getChannel()) {
            raf.setLength(0);
            ByteBuffer lenBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            lenBuf.putLong(headerBytes.length);
            lenBuf.flip();
            ch.write(lenBuf);
            ch.write(ByteBuffer.wrap(headerBytes));
            for (byte[] raw : payloads.values()) {
                ch.write(ByteBuffer.wrap(raw));
            }
        }
    }

    // ---- state-dict → trainable Module (arbitrary safetensors) ------------------

    /**
     * Build a trainable typed {@link WeightBagModule} from a safetensors file.
     * Reads {@code module_structure} metadata when present so ReLU/Dropout are exact.
     */
    public static WeightBagModule toModule(File file) throws IOException {
        return WeightBagModule.fromSafetensors(file, true);
    }

    /**
     * @param requiresGrad set requires_grad on every parameter
     * @param zeroCopy     when loading the file, prefer mmap/from_blob for large
     *                     tensors (still cloned into the bag when requiresGrad)
     */
    public static WeightBagModule toModule(File file, boolean requiresGrad, boolean zeroCopy)
            throws IOException {
        // zeroCopy is honored inside fromSafetensors via loadAsTensors(true) by default;
        // for explicit control, load then build:
        Map<String, Tensor> weights = loadAsTensors(file, zeroCopy);
        Map<String, String> meta = readMetadata(file);
        Map<String, String> structure = null;
        if (meta != null) {
            String enc = meta.get("module_structure");
            if (enc == null) enc = meta.get("structure");
            if (enc != null && !enc.isEmpty()) {
                structure = org.bytedeco.pytorch.data.serialize.StateDictModuleBuilder
                        .decodeStructureMeta(enc);
            }
        }
        return new WeightBagModule(weights, requiresGrad, true, true, structure);
    }

    public static WeightBagModule toModule(String path) throws IOException {
        return toModule(new File(path));
    }

    /**
     * Build a trainable typed {@link WeightBagModule} from an in-memory state-dict.
     * Clones tensors so the bag owns storage; infers Linear/Embedding/… leaves
     * and Sequential gap-fill for ReLU/Dropout.
     */
    public static WeightBagModule toModule(Map<String, Tensor> weights) {
        return toModule(weights, true);
    }

    public static WeightBagModule toModule(Map<String, Tensor> weights, boolean requiresGrad) {
        return WeightBagModule.fromTyped(weights, requiresGrad);
    }

    /**
     * Save a live Module's {@code named_parameters(true)} to safetensors.
     *
     * @return number of tensors written
     */
    public static int saveModule(Module module, File file) throws IOException {
        return saveModule(module, file, null);
    }

    public static int saveModule(Module module, File file, Map<String, String> metadata)
            throws IOException {
        if (module == null) throw new IllegalArgumentException("module required");
        Map<String, Tensor> sd = collectNamedParameters(module);
        if (sd.isEmpty()) {
            throw new IOException("module has no named_parameters to save: " + module);
        }
        save(sd, file, metadata);
        return sd.size();
    }

    // ---- inject into existing Module ----------------------------------------

    /**
     * Copy matching named parameters <b>and buffers</b> from {@code weights}
     * into {@code module}.
     *
     * <p>Primary path: {@code module.named_parameters(true)} exact key match,
     * then loose suffix / prefix variants. Falls back to Linear/Embedding
     * typed walk when named_parameters is empty (rare).</p>
     *
     * <p><b>为什么必须连 buffer 一起灌</b>：很多推荐模型把「记忆 / 位置嵌入」
     * 这类<b>不是 Parameter 但参与前向</b>的张量注册成 buffer
     * （例如 SKVMN 的 {@code Mk} / {@code Mv0}、DKVMN 的记忆矩阵）。
     * 只灌 parameters 的话，回读出来的模块这些 buffer 仍然是<b>随机初始化</b>的，
     * 于是 safetensors / gguf / pickle 三条「存盘再回填」的通路都会出现
     * 数值偏差（ONNX / AOT / TorchScript 因为不经过回填，所以看不出来）。
     * 这里把 named_buffers 也一并注入，三条通路才真正与 eager 等幂。</p>
     *
     * @param strict if true, missing module keys or shape mismatches throw
     * @return number of tensors written
     */
    public static int loadIntoModule(Module module, Map<String, Tensor> weights, boolean strict) {
        if (module == null || weights == null || weights.isEmpty()) return 0;

        Map<String, Tensor> params = collectNamedParameters(module);
        int written = 0;
        if (!params.isEmpty()) {
            written += loadIntoNamedParameters(params, weights, strict, /*isBuffer=*/false);
        } else {
            // Fallback for modules that don't surface named_parameters yet
            try {
                written += loadIntoModuleRecursive(module, "", weights, strict);
            } catch (RuntimeException e) {
                if (strict) throw e;
            }
        }

        // ---- buffer 也要回填 ----
        Map<String, Tensor> buffers = collectNamedBuffers(module);
        if (!buffers.isEmpty()) {
            // buffer 回填不允许 strict 抛错：像 num_batches_tracked 这类
            // 运行时状态本来就不一定会被存进文件里。
            written += loadIntoNamedParameters(buffers, weights, /*strict=*/false, /*isBuffer=*/true);
        }
        return written;
    }

    /**
     * Collect {@code module.named_buffers(recurse=true)} as a Java map.
     *
     * <p>与 {@link #collectNamedParameters} 一样，返回的是模块的<b>活句柄</b>
     * （{@code copy_} 会真正改到模块自己的 buffer 上）。</p>
     */
    public static Map<String, Tensor> collectNamedBuffers(Module module) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        if (module == null) return out;
        try {
            org.bytedeco.pytorch.StringTensorDict dict =
                    module.named_buffers(/*recurse=*/true);
            if (dict == null || dict.isNull()) return out;
            long n = dict.size();
            for (long i = 0; i < n; i++) {
                org.bytedeco.pytorch.StringTensorDictItem item = dict.get(i);
                if (item == null || item.isNull()) continue;
                String key = null;
                try {
                    if (item.key() != null) key = item.key().getString();
                } catch (Throwable ignored) {
                }
                if (key == null) continue;
                Tensor val = null;
                try {
                    val = item.value();
                } catch (Throwable ignored) {
                }
                if (val == null || val.isNull()) continue;
                out.put(key, val);
            }
        } catch (Throwable ignored) {
        }
        return out;
    }

    // ---- load verification (non-throwing) ---------------------------------

    /**
     * 检查一个 safetensors 文件能否**完整**灌进目标 Module。
     *
     * <p>★ 为什么需要这个 ★</p>
     *
     * <p>{@link #loadIntoModule(Module, Map, boolean)} 在
     * {@code strict=false} 时，遇到<b>形状不匹配</b>的参数会
     * <b>静默跳过</b>（只记在局部变量 {@code shapeMismatch} 里，
     * 根本不往调用方抛，也不打日志）。</p>
     *
     * <p>这在双塔召回里是个<b>灾难级</b>的静默故障：</p>
     * <pre>
     *   训练时用 13 个用户字段 → userTower.layer_0 是 [256, 104]
     *   上线时改成 12 个用户字段 → userTower.layer_0 是 [256,  96]
     *   ⇒ 该层权重被跳过 ⇒ 线上用户塔用的是<b>随机初始化</b>的权重
     *   ⇒ 召回结果全是噪声，但程序不报错、指标看起来「只是偏低」
     * </pre>
     *
     * <p>本方法让调用方能在加载后<b>立刻</b>知道哪些参数没灌上，
     * 从而选择「拒绝加载」而不是「带着随机权重继续跑」。</p>
     *
     * @param module  目标模块（结构已定义好）
     * @param weights 权重表
     * @return 校验报告；{@link LoadReport#ok()} 为 false 表示有缺失或形状不匹配
     */
    public static LoadReport verifyLoadable(Module module, Map<String, Tensor> weights) {
        LoadReport report = new LoadReport();
        if (module == null || weights == null || weights.isEmpty()) {
            report.missing.add("<empty>");
            return report;
        }
        Map<String, Tensor> params = collectNamedParameters(module);
        if (params.isEmpty()) {
            report.missing.add("<no named_parameters>");
            return report;
        }
        for (Map.Entry<String, Tensor> pe : params.entrySet()) {
            String key = pe.getKey();
            Tensor dest = pe.getValue();
            if (dest == null || !dest.defined()) {
                report.missing.add(key);
                continue;
            }
            Tensor src = weights.get(key);
            if (src == null) src = findLoose(weights, key);
            if (src == null || !src.defined()) {
                report.missing.add(key);
                continue;
            }
            if (!shapesEqual(src, dest)) {
                report.shapeMismatch.add(key
                        + " src=" + shapeStr(src) + " dest=" + shapeStr(dest));
                continue;
            }
            report.loadable.add(key);
        }
        return report;
    }

    /**
     * 加载结果的校验报告。
     */
    public static final class LoadReport {
        /** 可以正常灌入的参数名。 */
        public final List<String> loadable = new ArrayList<>();
        /** 在权重文件里找不到的参数名。 */
        public final List<String> missing = new ArrayList<>();
        /** 形状不匹配（src != dest）的参数名及描述。 */
        public final List<String> shapeMismatch = new ArrayList<>();

        /** 没有任何缺失与形状不匹配 ⇒ 可以安全加载。 */
        public boolean ok() {
            return missing.isEmpty() && shapeMismatch.isEmpty();
        }

        /** 简短的诊断信息，用于日志。 */
        public String summary() {
            return "loadable=" + loadable.size()
                    + " missing=" + missing.size()
                    + " shapeMismatch=" + shapeMismatch.size()
                    + (missing.isEmpty() ? "" : " missing=" + missing)
                    + (shapeMismatch.isEmpty() ? "" : " shapeMismatch=" + shapeMismatch);
        }

        @Override
        public String toString() {
            return summary();
        }
    }

    /**
     * Zero-copy convenience: load safetensors and inject into a Module.
     */
    public static int loadModuleFromFile(Module module, File file, boolean zeroCopy, boolean strict)
            throws IOException {
        Map<String, Tensor> weights = loadAsTensors(file, zeroCopy);
        return loadIntoModule(module, weights, strict);
    }

    /**
     * Collect {@code module.named_parameters(recurse=true)} as a Java map.
     */
    public static Map<String, Tensor> collectNamedParameters(Module module) {
        // Keeps the C++ dictionary alive — see SafeNamedParameters.
        return SafeNamedParameters.collect(module);
    }

    // ---- named_parameters injection -----------------------------------------

    private static int loadIntoNamedParameters(Map<String, Tensor> params,
                                               Map<String, Tensor> weights,
                                               boolean strict,
                                               boolean isBuffer) {
        int written = 0;
        List<String> missing = new ArrayList<>();
        List<String> shapeMismatch = new ArrayList<>();
        Set<String> used = new LinkedHashSet<>();

        for (Map.Entry<String, Tensor> pe : params.entrySet()) {
            String key = pe.getKey();
            Tensor dest = pe.getValue();
            if (dest == null || !dest.defined()) {
                missing.add(key);
                continue;
            }
            Tensor src = weights.get(key);
            if (src == null) src = findLoose(weights, key);
            if (src == null || !src.defined()) {
                missing.add(key);
                continue;
            }
            if (!shapesEqual(src, dest)) {
                shapeMismatch.add(key + " src=" + shapeStr(src) + " dest=" + shapeStr(dest));
                continue;
            }
            try (org.bytedeco.pytorch.NoGradGuard guard = new org.bytedeco.pytorch.NoGradGuard()) {
                // ★ 设备对齐 ★
                // safetensors 是 mmap 读进来的，src 一定在 **CPU**；
                // 而目标 Module 的参数在 **MPS**。
                // 直接 copy_ 会把 CPU 张量喂进 Metal 缓冲接口，抛
                //   "Passed CPU tensor to MPS op
                //    Exception raised from mtl_setBuffer at OperationUtils.h:483"
                dest.copy_(alignToDevice(dest, src));
            }
            written++;
            used.add(key);
        }

        if (strict) {
            if (!missing.isEmpty() || !shapeMismatch.isEmpty()) {
                throw new IllegalStateException(
                        "loadIntoModule strict failure: missing=" + missing
                                + " shapeMismatch=" + shapeMismatch
                                + " written=" + written);
            }
        }
        return written;
    }

    private static Tensor findLoose(Map<String, Tensor> weights, String key) {
        if (weights.containsKey(key)) return weights.get(key);
        // strip common wrappers
        String[] strips = {"module.", "model.", "net.", "state_dict."};
        for (String s : strips) {
            if (key.startsWith(s) && weights.containsKey(key.substring(s.length()))) {
                return weights.get(key.substring(s.length()));
            }
            String with = s + key;
            if (weights.containsKey(with)) return weights.get(with);
        }
        for (Map.Entry<String, Tensor> e : weights.entrySet()) {
            String k = e.getKey();
            if (k.equals(key) || k.endsWith("." + key) || key.endsWith("." + k)) {
                return e.getValue();
            }
        }
        return null;
    }

    private static boolean shapesEqual(Tensor a, Tensor b) {
        if (a.dim() != b.dim()) return false;
        for (int i = 0; i < a.dim(); i++) {
            if (a.sizes().get(i) != b.sizes().get(i)) return false;
        }
        return true;
    }

    private static String shapeStr(Tensor t) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < t.dim(); i++) {
            if (i > 0) sb.append(',');
            sb.append(t.sizes().get(i));
        }
        return sb.append(']').toString();
    }

    // ---- recursive Linear/Embedding fallback --------------------------------

    private static int loadIntoModuleRecursive(Module m, String prefix,
                                               Map<String, Tensor> weights, boolean strict) {
        int n = 0;
        try {
            LinearImpl lin = m.asLinear();
            if (lin != null && !lin.isNull()) {
                n += copyParam(weights, prefix + "weight", lin.weight(), strict);
                if (lin.bias() != null && lin.bias().defined()) {
                    n += copyParam(weights, prefix + "bias", lin.bias(), strict);
                }
                return n;
            }
        } catch (Throwable ignored) {}
        try {
            EmbeddingImpl emb = m.asEmbedding();
            if (emb != null && !emb.isNull()) {
                n += copyParam(weights, prefix + "weight", emb.weight(), strict);
                return n;
            }
        } catch (Throwable ignored) {}

        try {
            org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDict kids = m.named_children();
            if (kids != null && !kids.isNull() && kids.size() > 0) {
                for (int i = 0; i < kids.size(); i++) {
                    org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDictItem item = kids.get(i);
                    if (item == null || item.isNull()) continue;
                    String key = item.key() != null ? item.key().getString() : String.valueOf(i);
                    Module child = item.value();
                    if (child == null || child.isNull()) continue;
                    String childPrefix = prefix.isEmpty() ? key + "." : prefix + key + ".";
                    n += loadIntoModuleRecursive(child, childPrefix, weights, strict);
                }
            }
        } catch (Throwable ignored) {}
        return n;
    }

    private static int copyParam(Map<String, Tensor> weights, String key, Tensor dest, boolean strict) {
        if (dest == null || !dest.defined()) return 0;
        Tensor src = weights.get(key);
        if (src == null) src = findLoose(weights, key);
        if (src == null) {
            if (strict) throw new IllegalStateException("Missing weight key: " + key);
            return 0;
        }
        if (!shapesEqual(src, dest)) {
            if (strict) throw new IllegalStateException("Shape mismatch for " + key
                    + " src=" + shapeStr(src) + " dest=" + shapeStr(dest));
            return 0;
        }
        try (org.bytedeco.pytorch.NoGradGuard guard = new org.bytedeco.pytorch.NoGradGuard()) {
            // ★ 设备对齐 ★（同上：src 来自 mmap，恒为 CPU）
            dest.copy_(alignToDevice(dest, src));
        }
        return 1;
    }

    // ==================================================================
    // 设备对齐
    // ==================================================================
    //
    // safetensors 通过 {@code at::from_blob} 把文件 mmap 成 **CPU** 张量。
    // 目标 Module 的参数可能已经在 **MPS**（Apple Silicon 默认设备）。
    // 直接 {@code dest.copy_(src)} 等于把 CPU storage 喂给 Metal 缓冲接口，
    // libtorch 抛：
    //   "Passed CPU tensor to MPS op
    //    Exception raised from mtl_setBuffer at OperationUtils.h:483"
    //
    // 修法：拷贝前把 src 搬到 dest 所在的设备（同设备时原样返回，零开销）。
    private static Tensor alignToDevice(Tensor dest, Tensor src) {
        if (dest == null || src == null) return src;
        if (!dest.defined() || !src.defined()) return src;
        try {
            org.bytedeco.pytorch.Device dd = dest.device();
            org.bytedeco.pytorch.Device sd = src.device();
            if (dd == null || sd == null) return src;
            if (dd.is_mps() == sd.is_mps() && dd.is_cuda() == sd.is_cuda()) {
                return src;
            }
            return src.to(dd, src.scalar_type());
        } catch (Throwable t) {
            return src;
        }
    }

    // ---- buffer → Tensor ----------------------------------------------------

    /**
     * Pin a mmap buffer so GC cannot reclaim it while zero-copy tensors still
     * point into it. Used by {@link SafeOpen#close()}.
     */
    public static void pinMappedBuffer(MappedByteBuffer buf) {
        if (buf != null) PINNED_MAPS.add(buf);
    }

    /**
     * Package/public bridge for {@link SafeOpen} copy path — same as private
     * {@link #copyBufferToTensor}.
     */
    public static Tensor copyBufferToTensorPublic(ByteBuffer buf, long[] shape, SafeDType dtype) {
        return copyBufferToTensor(buf, shape, dtype);
    }

    private static Tensor fromMappedRegion(MappedByteBuffer whole, long start, long nbytes,
                                           long[] shape, SafeDType dtype) {
        // Duplicate and slice the region; keep as direct buffer
        ByteBuffer slice = whole.duplicate().order(ByteOrder.LITTLE_ENDIAN);
        // MappedByteBuffer supports long positions only via duplicate + absolute ops;
        // for regions within Integer.MAX_VALUE of the map start we can slice.
        if (start > Integer.MAX_VALUE || nbytes > Integer.MAX_VALUE) {
            throw new IllegalArgumentException(
                    "zero-copy region exceeds 2GiB slice limit; use copy path or split tensors");
        }
        slice.position((int) start);
        slice.limit((int) (start + nbytes));
        ByteBuffer region = slice.slice().order(ByteOrder.LITTLE_ENDIAN);

        // from_blob shares storage without copy. PINNED_MAPS keeps `whole` alive.
        BytePointer ptr = new BytePointer(region);
        TensorOptions opts = new TensorOptions(dtype.toTorch());
        Tensor t = torch.from_blob(ptr, shape, opts);
        t.retainReference();
        return t;
    }

    /**
     * 把一维张量整形成目标形状，<b>正确处理 0 维（标量）</b>。
     *
     * <p>★ 为什么不能直接返回原张量 ★
     * {@code torch.tensor(long[]{7})} 得到的是 <b>shape [1]</b> 的张量，
     * 而不是 0 维标量。safetensors 里 {@code "shape":[]} 表示标量
     * （典型例子：BatchNorm 的 {@code num_batches_tracked}）。
     * 如果这里跳过 reshape，读回来的就是 shape [1]，
     * 回填到目标（0 维）时会触发广播失败：
     *   "output with shape [] doesn't match the broadcast shape [1]"
     * 必须显式 reshape 到空 shape 才是真正的 0 维标量。</p>
     */
    private static Tensor reshapeTo(Tensor t, long[] shape) {
        if (shape.length == 0) {
            // reshape 到空 shape → 0 维标量
            return t.reshape(new long[]{});
        }
        return t.reshape(shape);
    }

    private static Tensor copyBufferToTensor(ByteBuffer buf, long[] shape, SafeDType dtype) {
        long n = 1;
        for (long s : shape) n *= s;
        switch (dtype) {
            case F32: {
                float[] data = new float[(int) n];
                buf.asFloatBuffer().get(data);
                Tensor t = torch.tensor(data);
                return reshapeTo(t, shape);
            }
            case F64: {
                double[] data = new double[(int) n];
                buf.asDoubleBuffer().get(data);
                Tensor t = torch.tensor(data);
                return reshapeTo(t, shape);
            }
            case I64: {
                long[] data = new long[(int) n];
                buf.asLongBuffer().get(data);
                Tensor t = torch.tensor(data);
                return reshapeTo(t, shape);
            }
            case I32: {
                int[] data = new int[(int) n];
                buf.asIntBuffer().get(data);
                Tensor t = torch.tensor(data);
                return reshapeTo(t, shape);
            }
            case I16: {
                short[] data = new short[(int) n];
                buf.asShortBuffer().get(data);
                Tensor t = torch.tensor(data);
                return reshapeTo(t, shape);
            }
            case F16:
            case BF16: {
                // promote to float32 for usability
                float[] data = new float[(int) n];
                for (int i = 0; i < n; i++) {
                    short h = buf.getShort();
                    data[i] = dtype == SafeDType.F16 ? halfToFloat(h) : bfloat16ToFloat(h);
                }
                Tensor t = torch.tensor(data);
                Tensor out = reshapeTo(t, shape);
                return out.to(dtype.toTorch());
            }
            case F8_E4M3:
            case F8_E5M2: {
                // raw bytes → UInt8 view → cast to Float8 torch dtype
                byte[] data = new byte[(int) n];
                buf.get(data);
                Tensor t = reshapeTo(torch.tensor(data).to(torch.kByte()), shape);
                return t.view(dtype.toTorch());
            }
            case I8:
            case U8: {
                byte[] data = new byte[(int) n];
                buf.get(data);
                Tensor t = torch.tensor(data);
                if (dtype == SafeDType.U8) t = t.to(torch.kByte());
                return reshapeTo(t, shape);
            }
            case BOOL: {
                boolean[][] as2d = new boolean[1][(int) n];
                for (int i = 0; i < n; i++) as2d[0][i] = buf.get() != 0;
                return reshapeTo(torch.tensor(as2d), shape);
            }
            default:
                throw new IllegalArgumentException("Unsupported dtype " + dtype);
        }
    }

    private static byte[] tensorToBytes(Tensor t, SafeDType dtype) {
        Tensor c = t.contiguous().cpu();
        long n = c.numel();
        ByteBuffer buf = ByteBuffer.allocate((int) (n * dtype.sizeBytes())).order(ByteOrder.LITTLE_ENDIAN);
        switch (dtype) {
            case F32: {
                FloatPointer p = c.data_ptr_float();
                for (int i = 0; i < n; i++) buf.putFloat(p.get(i));
                break;
            }
            case F64: {
                org.bytedeco.javacpp.DoublePointer p = c.data_ptr_double();
                for (int i = 0; i < n; i++) buf.putDouble(p.get(i));
                break;
            }
            case I64: {
                org.bytedeco.javacpp.LongPointer p = c.data_ptr_long();
                for (int i = 0; i < n; i++) buf.putLong(p.get(i));
                break;
            }
            case I32: {
                org.bytedeco.javacpp.IntPointer p = c.data_ptr_int();
                for (int i = 0; i < n; i++) buf.putInt(p.get(i));
                break;
            }
            case I16: {
                org.bytedeco.javacpp.ShortPointer p = c.data_ptr_short();
                for (int i = 0; i < n; i++) buf.putShort(p.get(i));
                break;
            }
            case F16: {
                Tensor f = c.to(torch.kFloat());
                FloatPointer p = f.data_ptr_float();
                for (int i = 0; i < n; i++) buf.putShort(floatToHalf(p.get(i)));
                break;
            }
            case BF16: {
                Tensor f = c.to(torch.kFloat());
                FloatPointer p = f.data_ptr_float();
                for (int i = 0; i < n; i++) buf.putShort(floatToBFloat16(p.get(i)));
                break;
            }
            case I8: {
                BytePointer p = c.data_ptr_char();
                for (int i = 0; i < n; i++) buf.put(p.get(i));
                break;
            }
            case U8: {
                BytePointer p = c.data_ptr_byte();
                for (int i = 0; i < n; i++) buf.put(p.get(i));
                break;
            }
            case BOOL: {
                Tensor flat = c.reshape(n);
                for (int i = 0; i < n; i++) buf.put((byte) (flat.get((long) i).item_bool() ? 1 : 0));
                break;
            }
            default:
                throw new IllegalArgumentException("Unsupported dtype " + dtype);
        }
        return buf.array();
    }

    // ---- header parsing (minimal JSON subset, no external deps) -------------

    private static final class HeaderInfo {
        final String json;
        final long dataOffset;
        HeaderInfo(String json, long dataOffset) {
            this.json = json;
            this.dataOffset = dataOffset;
        }
    }

    private static final class TensorMeta {
        final String dtype;
        final long[] shape;
        final long[] dataOffsets; // [begin, end) relative to data section
        TensorMeta(String dtype, long[] shape, long[] dataOffsets) {
            this.dtype = dtype;
            this.shape = shape;
            this.dataOffsets = dataOffsets;
        }
    }

    private static HeaderInfo readHeader(FileChannel ch) throws IOException {
        ByteBuffer lenBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
        // ★ 必须循环读满 8 字节（FileChannel.read 不保证一次读满）★
        SafeTensorsCore.readFully(ch, lenBuf);
        lenBuf.flip();
        long headerLen = lenBuf.getLong();
        if (headerLen <= 0 || headerLen > SafeTensorsCore.MAX_HEADER_SIZE) {
            throw new IOException("invalid safetensors header length: " + headerLen);
        }
        ByteBuffer hdr = ByteBuffer.allocate((int) headerLen);
        // ★ 必须循环读满整个头部 —— 原实现单次 read 会短读，导致大模型加载失败 ★
        SafeTensorsCore.readFully(ch, hdr);
        String json = new String(hdr.array(), StandardCharsets.UTF_8);
        long dataOffset = 8 + headerLen;
        return new HeaderInfo(json, dataOffset);
    }

    /**
     * Read {@code __metadata__} string map from a safetensors header
     * (no tensor payloads loaded). Used for {@code module_structure} etc.
     */
    public static Map<String, String> readMetadata(File file) throws IOException {
        try (RandomAccessFile raf = new RandomAccessFile(file, "r");
             FileChannel ch = raf.getChannel()) {
            HeaderInfo hi = readHeader(ch);
            return parseMetadata(hi.json);
        }
    }

    /**
     * Parse {@code "__metadata__":{...}} from a safetensors header JSON.
     * Values may contain {@code ;} / {@code =} (structure meta encoding).
     */
    static Map<String, String> parseMetadata(String json) {
        Map<String, String> out = new LinkedHashMap<>();
        if (json == null) return out;
        int idx = json.indexOf("\"__metadata__\"");
        if (idx < 0) return out;
        int brace = json.indexOf('{', idx);
        if (brace < 0) return out;
        // scan matching brace (no nested objects expected in our metadata values)
        int depth = 0;
        int end = -1;
        for (int i = brace; i < json.length(); i++) {
            char c = json.charAt(i);
            if (c == '{') depth++;
            else if (c == '}') {
                depth--;
                if (depth == 0) { end = i; break; }
            }
        }
        if (end < 0) return out;
        String body = json.substring(brace + 1, end);
        // Match "key":"value" with escaped quotes
        Pattern p = Pattern.compile("\"((?:\\\\.|[^\"\\\\])*)\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\])*)\"");
        Matcher m = p.matcher(body);
        while (m.find()) {
            out.put(unescapeJson(m.group(1)), unescapeJson(m.group(2)));
        }
        return out;
    }

    private static String unescapeJson(String s) {
        if (s == null) return null;
        return s.replace("\\\"", "\"").replace("\\\\", "\\");
    }

    /**
     * 官方完整性校验（对齐 Rust {@code safetensors/src/tensor.rs} 的 {@code Metadata::validate}）。
     *
     * <p><b>校验项</b>：</p>
     * <ol>
     *   <li>各张量 {@code data_offsets} 必须<b>严格连续</b>，从 0 开始；</li>
     *   <li>每张量的字节数必须等于 {@code shape × dtype 位宽 / 8}；</li>
     *   <li>形状乘法不得溢出；</li>
     *   <li>位宽非 8 倍数（亚字节类型）不允许；</li>
     *   <li>最后一个张量的结束偏移必须<b>正好等于</b>文件数据区长度
     *       （文件尾部有未覆盖字节 → {@code MetadataIncompleteBuffer}）。</li>
     * </ol>
     *
     * @param metas    解析出的张量元数据
     * @param hi       头部信息
     * @param fileSize 文件总长度
     * @throws SafeTensorsCore.SafeTensorException 校验失败
     */
    private static void validateHeader(Map<String, TensorMeta> metas,
                                       HeaderInfo hi, long fileSize)
            throws SafeTensorsCore.SafeTensorException {
        // ★ 按偏移顺序校验（官方用 index_map 保序）★
        List<TensorMeta> ordered = new ArrayList<>(metas.values());
        ordered.sort((a, b) -> Long.compare(a.dataOffsets[0], b.dataOffsets[0]));

        long start = 0;
        for (TensorMeta m : ordered) {
            long s = m.dataOffsets[0];
            long e = m.dataOffsets[1];
            if (s != start || e < s) {
                throw new SafeTensorsCore.SafeTensorException("InvalidOffset",
                        "张量偏移非法: [" + s + "," + e + "]，期望起点 " + start);
            }
            start = e;

            SafeTensorDType dt = SafeTensorDType.fromJsonName(m.dtype);
            if (dt == null) {
                // 非官方 dtype（量化类型等）：跳过尺寸校验，但偏移连续性仍已检查
                continue;
            }
            long nbits = dt.bits();
            boolean hasZero = false;
            try {
                for (long d : m.shape) {
                    if (d == 0) { hasZero = true; continue; }
                    nbits = Math.multiplyExact(nbits, d);
                }
            } catch (ArithmeticException ex) {
                throw new SafeTensorsCore.SafeTensorException("ValidationOverflow",
                        "计算张量字节数时溢出: shape=" + Arrays.toString(m.shape));
            }
            if (hasZero) nbits = 0;
            if (nbits % 8 != 0) {
                throw new SafeTensorsCore.SafeTensorException("MisalignedSlice",
                        "张量位宽 " + nbits + " 不是整字节对齐");
            }
            long size = nbits / 8;
            if (e - s != size) {
                throw new SafeTensorsCore.SafeTensorException("TensorInvalidInfo",
                        "张量字节数不匹配: 声明 " + (e - s) + " 字节，应为 " + size
                                + " 字节 (shape=" + Arrays.toString(m.shape)
                                + ", dtype=" + m.dtype + ")");
            }
        }

        // ★ 文件必须被完整覆盖 ★
        long dataLen = fileSize - hi.dataOffset;
        if (start != dataLen) {
            throw new SafeTensorsCore.SafeTensorException("MetadataIncompleteBuffer",
                    "元数据不完整：数据区实际长度 " + dataLen
                            + " 字节，但张量偏移覆盖 " + start + " 字节");
        }
    }

    /**
     * 解析 safetensors 头部 JSON。
     *
     * <p><b>★ 已升级为真正的 JSON 解析器</b>（不再用正则）。</p>
     *
     * <p>原实现用正则 {@code "([^"]+)"\s*:\s*\{([^}]*)\}}，存在三个致命缺陷：</p>
     * <ol>
     *   <li><b>无法处理嵌套</b>：{@code [^}]*} 遇到嵌套对象就提前截断；</li>
     *   <li><b>无法处理转义</b>：张量名含 {@code "} 或 {@code \} 时解析错乱；</li>
     *   <li><b>无法处理 Unicode 转义</b>：{@code \u4f60} 被当成字面量。</li>
     * </ol>
     *
     * <p>现改用 {@link JsonValue.JsonParser}，严格遵循 RFC 8259 语法，
     * 且正确处理 UTF-16 代理对（{@code \ud83d\ude00} → 😀）。</p>
     */
    private static Map<String, TensorMeta> parseHeader(String json) {
        Map<String, TensorMeta> out = new LinkedHashMap<>();
        org.bytedeco.pytorch.data.json.JsonValue root;
        try {
            root = org.bytedeco.pytorch.data.json.JsonParser.parse(json);
        } catch (org.bytedeco.pytorch.data.json.JsonException e) {
            // 头部非法：返回空表，由调用方决定如何处理
            return out;
        }
        if (!root.isObject()) return out;
        for (Map.Entry<String, org.bytedeco.pytorch.data.json.JsonValue> e
                : root.asObject().entrySet()) {
            String name = e.getKey();
            if ("__metadata__".equals(name)) continue;
            org.bytedeco.pytorch.data.json.JsonValue v = e.getValue();
            if (!v.isObject()) continue;

            org.bytedeco.pytorch.data.json.JsonValue dt =
                    v.get("dtype", org.bytedeco.pytorch.data.json.JsonValue.NULL);
            if (!dt.isString()) continue;
            String dtype = dt.asString();

            org.bytedeco.pytorch.data.json.JsonValue sh =
                    v.get("shape", org.bytedeco.pytorch.data.json.JsonValue.NULL);
            if (!sh.isArray()) continue;
            List<org.bytedeco.pytorch.data.json.JsonValue> dims = sh.asArray();
            long[] shape = new long[dims.size()];
            for (int i = 0; i < dims.size(); i++) {
                org.bytedeco.pytorch.data.json.JsonValue d = dims.get(i);
                if (!d.isNumber()) { shape = null; break; }
                shape[i] = d.asLong();
            }
            if (shape == null) continue;

            org.bytedeco.pytorch.data.json.JsonValue off =
                    v.get("data_offsets", org.bytedeco.pytorch.data.json.JsonValue.NULL);
            if (!off.isArray()) continue;
            List<org.bytedeco.pytorch.data.json.JsonValue> ov = off.asArray();
            if (ov.size() < 2) continue;
            long[] offsets = new long[]{ov.get(0).asLong(), ov.get(1).asLong()};

            out.put(name, new TensorMeta(dtype, shape, offsets));
        }
        return out;
    }

    private static String extractStr(String body, String key) {
        Matcher m = Pattern.compile("\"" + key + "\"\\s*:\\s*\"([^\"]+)\"").matcher(body);
        return m.find() ? m.group(1) : null;
    }

    private static long[] extractLongArray(String body, String key) {
        Matcher m = Pattern.compile("\"" + key + "\"\\s*:\\s*\\[([^\\]]*)\\]").matcher(body);
        if (!m.find()) return null;
        String raw = m.group(1).trim();
        if (raw.isEmpty()) return new long[0];
        String[] parts = raw.split(",");
        long[] out = new long[parts.length];
        for (int i = 0; i < parts.length; i++) out[i] = Long.parseLong(parts[i].trim());
        return out;
    }

    private static String buildHeaderJson(Map<String, TensorMeta> metas, Map<String, String> metadata) {
        StringBuilder sb = new StringBuilder();
        sb.append('{');
        boolean first = true;
        if (metadata != null && !metadata.isEmpty()) {
            sb.append("\"__metadata__\":{");
            boolean mf = true;
            for (Map.Entry<String, String> e : metadata.entrySet()) {
                if (!mf) sb.append(',');
                sb.append('"').append(escape(e.getKey())).append("\":\"")
                        .append(escape(e.getValue())).append('"');
                mf = false;
            }
            sb.append('}');
            first = false;
        }
        for (Map.Entry<String, TensorMeta> e : metas.entrySet()) {
            if (!first) sb.append(',');
            first = false;
            TensorMeta m = e.getValue();
            sb.append('"').append(escape(e.getKey())).append("\":{");
            sb.append("\"dtype\":\"").append(m.dtype).append("\",");
            sb.append("\"shape\":[");
            for (int i = 0; i < m.shape.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(m.shape[i]);
            }
            sb.append("],\"data_offsets\":[")
                    .append(m.dataOffsets[0]).append(',').append(m.dataOffsets[1])
                    .append("]}");
        }
        sb.append('}');
        return sb.toString();
    }

    private static byte[] padHeader(String json) {
        // header must be 8-byte aligned after the 8-byte length prefix
        byte[] raw = json.getBytes(StandardCharsets.UTF_8);
        int pad = (8 - (raw.length % 8)) % 8;
        if (pad == 0) return raw;
        byte[] out = new byte[raw.length + pad];
        System.arraycopy(raw, 0, out, 0, raw.length);
        // pad with spaces
        for (int i = raw.length; i < out.length; i++) out[i] = ' ';
        return out;
    }

    private static String escape(String s) {
        return s.replace("\\", "\\\\").replace("\"", "\\\"");
    }

    private static long[] shapeOf(Tensor t) {
        long[] s = new long[(int) t.dim()];
        for (int i = 0; i < s.length; i++) s[i] = t.sizes().get(i);
        return s;
    }

    // half/bfloat helpers
    private static short floatToHalf(float fval) {
        int fbits = Float.floatToIntBits(fval);
        int sign = (fbits >>> 16) & 0x8000;
        int val = (fbits & 0x7fffffff) + 0x1000;
        if (val >= 0x47800000) {
            if ((fbits & 0x7fffffff) >= 0x47800000) {
                return (short) (sign | 0x7c00 | ((fbits & 0x007fffff) >>> 13));
            }
            return (short) (sign | 0x7bff);
        }
        if (val >= 0x38800000) return (short) (sign | ((val - 0x38000000) >>> 13));
        if (val < 0x33000000) return (short) sign;
        val = (fbits & 0x7fffffff) >>> 23;
        return (short) (sign | ((((fbits & 0x7fffff) | 0x800000) + (0x800000 >>> (val - 102))) >>> (126 - val)));
    }

    private static float halfToFloat(short hbits) {
        int mant = hbits & 0x03ff;
        int exp = hbits & 0x7c00;
        if (exp == 0x7c00) exp = 0x3fc00;
        else if (exp != 0) {
            exp += 0x1c000;
        } else if (mant != 0) {
            exp = 0x1c400;
            do { mant <<= 1; exp -= 0x400; } while ((mant & 0x400) == 0);
            mant &= 0x3ff;
        }
        return Float.intBitsToFloat((hbits & 0x8000) << 16 | (exp | mant) << 13);
    }

    private static short floatToBFloat16(float f) {
        return (short) (Float.floatToIntBits(f) >>> 16);
    }

    private static float bfloat16ToFloat(short bits) {
        return Float.intBitsToFloat((bits & 0xffff) << 16);
    }
}
