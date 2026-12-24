package org.bytedeco.pytorch.data.safetensors;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

import java.io.EOFException;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>分片 safetensors 读取器</b> —— 直接从 {@code .chunks/} 目录按 offset 读，
 * 不需要把几十 GB 的文件先合并成一个。
 *
 * <p><b>为什么必须这么做</b></p>
 *
 * <p>超大模型的权重被切成多个 {@code .part} 文件
 * （如 {@code .chunks/model-00001-of-00001.safetensors.000.part} … {@code .011.part}）。</p>
 *
 * <p>safetensors 的格式是：</p>
 * <pre>
 *   [8 bytes  little-endian header_len]
 *   [header_len bytes  JSON header]
 *   [payload ...]      &lt;- 张量数据，offset 相对于 payload 起点
 * </pre>
 *
 * <p>也就是说 header 里的 {@code data_offsets} 是<b>相对整个文件</b>的偏移。
 * 合并成一个 19.5GB 文件在 16GB 内存 / 14GB 可用磁盘的机器上是不可行的 ——
 * 磁盘根本放不下第二份。</p>
 *
 * <p><b>本读取器的做法</b></p>
 * <ol>
 *   <li>只读<b>第一个</b>分片的前 {@code 8 + headerLen} 字节，解析出完整 JSON header
 *       （含全部张量的 dtype / shape / data_offsets）；</li>
 *   <li>建立「绝对偏移 → (分片文件, 分片内偏移)」的映射；</li>
 *   <li>读某个张量时，只 open 需要的那几个分片，用 {@code RandomAccessFile.seek} +
 *       {@code read} 精确取回那段字节。</li>
 * </ol>
 *
 * <p><b>内存策略</b>：读取是<b>按需</b>的 —— 只有真正被 {@link #load(String)}
 * 请求的张量才会进内存。这让小内存机器可以：</p>
 * <ul>
 *   <li>先只加载 embedding + 若干层（做架构验证）；</li>
 *   <li>专家权重按层懒加载；</li>
 *   <li>或者配合 LoRA，只加载需要梯度的部分。</li>
 * </ul>
 */
public final class ChunkedSafeTensors {

    /**
     * 单个张量的元信息。
     */
    public static final class TensorInfo {
        /** 张量名。 */
        public final String name;
        /** safetensors dtype 名（如 {@code F16}）。 */
        public final String dtype;
        /** 张量形状。 */
        public final long[] shape;
        /** 起始偏移（相对 payload 起点）。 */
        public final long startOffset;
        /** 结束偏移（相对 payload 起点）。 */
        public final long endOffset;

        public TensorInfo(String name, String dtype, long[] shape, long startOffset, long endOffset) {
            this.name = name;
            this.dtype = dtype;
            this.shape = shape;
            this.startOffset = startOffset;
            this.endOffset = endOffset;
        }

        /** 元素个数。 */
        public long numel() {
            long n = 1L;
            for (long s : shape) n *= s;
            return n;
        }

        /** 字节数。 */
        public long nbytes() {
            return endOffset - startOffset;
        }
    }

    private final Path chunkDir;
    private final String logicalName;

    /** 解析出来的 header（全部张量）。 */
    private Map<String, TensorInfo> header;

    /** 元信息（safetensors 的 {@code __metadata__}）。 */
    private Map<String, String> metadata = Collections.emptyMap();

    /** 逻辑文件 → 分片列表（按序号升序）。 */
    private final List<Path> parts;

    /** 第一个分片的 header 长度。 */
    private final long firstHeaderLen;

    /** 分片 → 该分片<b>承载的 payload 字节数</b>。 */
    private final long[] partPayloadLen;

    public ChunkedSafeTensors(Path chunkDir, String logicalName) throws IOException {
        this.chunkDir = chunkDir;
        this.logicalName = logicalName;
        this.parts = findParts(chunkDir, logicalName);
        if (parts.isEmpty()) {
            throw new IOException("[safetensors] 在 " + chunkDir + " 下找不到 " + logicalName + " 的分片");
        }
        this.firstHeaderLen = readHeaderLen(parts.get(0));
        long[] payloadLen = new long[parts.size()];
        for (int i = 0; i < parts.size(); i++) {
            payloadLen[i] = (i == 0)
                    ? Files.size(parts.get(i)) - 8L - firstHeaderLen
                    : Files.size(parts.get(i));
        }
        this.partPayloadLen = payloadLen;
        this.header = readHeader();
    }

    /** 全部张量的元信息。 */
    public Map<String, TensorInfo> header() {
        return header;
    }

    /** safetensors 的 {@code __metadata__}。 */
    public Map<String, String> metadata() {
        return metadata;
    }

    /** 分片列表。 */
    public List<Path> parts() {
        return Collections.unmodifiableList(parts);
    }

    /** payload 总长度。 */
    public long payloadLength() {
        long sum = 0;
        for (long l : partPayloadLen) sum += l;
        return sum;
    }

    /** 每个分片承载的 payload 字节数（索引与 {@link #parts()} 对应）。 */
    public long[] partPayloadLengths() {
        return partPayloadLen.clone();
    }

    /** 第一个分片的 header 长度。 */
    public long firstHeaderLength() {
        return firstHeaderLen;
    }

    /**
     * 找出某个逻辑文件对应的所有分片（按 {@code .NNN.part} 序号排序）。
     */
    private static List<Path> findParts(Path chunkDir, String name) throws IOException {
        if (!Files.isDirectory(chunkDir)) return Collections.emptyList();
        List<Path> out = new ArrayList<>();
        try (java.util.stream.Stream<Path> s = Files.list(chunkDir)) {
            s.filter(p -> p.getFileName().toString().startsWith(name + "."))
                    .filter(p -> p.getFileName().toString().endsWith(".part"))
                    .forEach(out::add);
        }
        out.sort((a, b) -> Integer.compare(partSeq(a.getFileName().toString()),
                partSeq(b.getFileName().toString())));
        return out;
    }

    /** 从文件名里解析分片序号（{@code .NNN.part}）。 */
    private static int partSeq(String fileName) {
        int idx = fileName.lastIndexOf('.');
        if (idx < 0) return 0;
        int start = idx;
        while (start > 0 && Character.isDigit(fileName.charAt(start - 1))) start--;
        if (start >= idx) return 0;
        try {
            return Integer.parseInt(fileName.substring(start, idx));
        } catch (NumberFormatException e) {
            return 0;
        }
    }

    /**
     * 读取 header。
     *
     * <p>header 只存在于<b>第一个</b>分片；后续分片是纯 payload。</p>
     */
    private Map<String, TensorInfo> readHeader() throws IOException {
        Path first = parts.get(0);
        byte[] lenBuf = new byte[8];
        try (RandomAccessFile raf = new RandomAccessFile(first.toFile(), "r")) {
            raf.readFully(lenBuf);
            long headerLen = ByteBuffer.wrap(lenBuf).order(ByteOrder.LITTLE_ENDIAN).getLong();
            if (headerLen <= 0 || headerLen > 100 * 1024 * 1024) {
                throw new IOException("[safetensors] " + first + " 的 header 长度异常：" + headerLen);
            }
            byte[] hb = new byte[(int) headerLen];
            raf.readFully(hb);
            String json = new String(hb, StandardCharsets.UTF_8);
            return parseHeader(json);
        }
    }

    /**
     * 解析 safetensors 的 JSON header。
     *
     * <p>这里用一个<b>不依赖 Jackson</b> 的轻量解析器 —— safetensors 的 header
     * 结构非常规整（每个张量是一个对象，字段固定），正则足够。</p>
     */
    private Map<String, TensorInfo> parseHeader(String json) {
        Map<String, TensorInfo> out = new LinkedHashMap<>();
        // 逐个对象切分：{"name":{"dtype":..,"shape":[..],"data_offsets":[..,..]}, ...}
        java.util.regex.Matcher m = java.util.regex.Pattern.compile(
                "\"([^\"]+)\"\\s*:\\s*\\{([^}]*)\\}").matcher(json);
        while (m.find()) {
            String key = m.group(1);
            String body = m.group(2);
            if ("__metadata__".equals(key)) {
                metadata = parseMetadata(body);
                continue;
            }
            String dtype = extractString(body, "dtype");
            long[] shape = extractLongArray(body, "shape");
            long[] offs = extractLongArray(body, "data_offsets");
            if (dtype == null || shape == null || offs == null || offs.length < 2) continue;
            out.put(key, new TensorInfo(key, dtype, shape, offs[0], offs[1]));
        }
        return out;
    }

    private static Map<String, String> parseMetadata(String body) {
        Map<String, String> out = new LinkedHashMap<>();
        java.util.regex.Matcher m = java.util.regex.Pattern.compile(
                "\"([^\"]+)\"\\s*:\\s*\"([^\"]*)\"").matcher(body);
        while (m.find()) {
            out.put(m.group(1), m.group(2));
        }
        return out;
    }

    private static String extractString(String body, String field) {
        java.util.regex.Matcher m = java.util.regex.Pattern.compile(
                "\"" + field + "\"\\s*:\\s*\"([^\"]*)\"").matcher(body);
        return m.find() ? m.group(1) : null;
    }

    private static long[] extractLongArray(String body, String field) {
        java.util.regex.Matcher m = java.util.regex.Pattern.compile(
                "\"" + field + "\"\\s*:\\s*\\[([^\\]]*)\\]").matcher(body);
        if (!m.find()) return null;
        String inner = m.group(1).trim();
        if (inner.isEmpty()) return new long[0];
        String[] parts = inner.split(",");
        long[] out = new long[parts.length];
        for (int i = 0; i < parts.length; i++) {
            out[i] = Long.parseLong(parts[i].trim());
        }
        return out;
    }

    /**
     * 读取 header 长度（第一个分片）。
     */
    private static long readHeaderLen(Path p) throws IOException {        byte[] lenBuf = new byte[8];
        try (RandomAccessFile raf = new RandomAccessFile(p.toFile(), "r")) {
            raf.readFully(lenBuf);
        }
        return ByteBuffer.wrap(lenBuf).order(ByteOrder.LITTLE_ENDIAN).getLong();
    }

    /**
     * 读取某个张量的<b>原始字节</b>（不做 dtype 转换）。跨分片时自动拼接。
     *
     * <p><b>偏移换算</b>：safetensors 的 {@code data_offsets} 是相对
     * <b>payload 起点</b>的偏移，而 {@code RandomAccessFile.seek} 用的是<b>文件内偏移</b>。
     * 两者差一个「该分片 header 之前的字节数」。</p>
     */
    public byte[] readRawBytes(String name) throws IOException {
        TensorInfo info = header.get(name);
        if (info == null) {
            throw new IOException("没有这个张量：" + name);
        }
        byte[] out = new byte[(int) info.nbytes()];
        int written = 0;
        long cursor = info.startOffset;
        int idx = 0;

        while (written < out.length) {
            if (idx >= parts.size()) {
                throw new EOFException("[safetensors] 读 " + name
                        + " 时 payload 结束（已读 " + written + "/" + out.length + "）");
            }
            long partPayload = partPayloadLen[idx];
            long inPart = cursor;
            if (inPart >= partPayload) {
                // 完全落在后面的分片
                cursor -= partPayload;
                idx++;
                continue;
            }
            int n = (int) Math.min(out.length - written, partPayload - inPart);
            long fileOffset = (idx == 0) ? 8L + firstHeaderLen + inPart : inPart;
            readInto(parts.get(idx), fileOffset, out, written, n, name);
            written += n;
            cursor = 0;
            idx++;
        }
        return out;
    }

    /**
     * 读取某个张量的<b>字节子区间</b>（相对该张量 payload 起点的偏移）。
     *
     * <p><b>为什么要这个</b>：NVFP4 的 MoE 专家权重要<b>按专家</b>反量化
     * （每个专家 2304×1152），而不是整块读进内存。整块读是 340MB，
     * 按专家读只有 1.3MB —— 这就是「流式」在量化权重上的真正价值。</p>
     *
     * @param name   张量名
     * @param offset 相对张量 payload 起点的字节偏移
     * @param len    读取字节数
     */
    public byte[] readRawBytes(String name, long offset, int len) throws IOException {
        TensorInfo info = header.get(name);
        if (info == null) {
            throw new IOException("没有这个张量：" + name);
        }
        if (offset < 0 || offset + len > info.nbytes()) {
            throw new IOException("读 " + name + " 的子区间越界：offset=" + offset
                    + " len=" + len + " 总量=" + info.nbytes());
        }
        byte[] out = new byte[len];
        long cursor = info.startOffset + offset;
        int written = 0;
        int idx = 0;

        while (written < len) {
            if (idx >= parts.size()) {
                throw new EOFException("[safetensors] 读 " + name
                        + " 时 payload 结束（已读 " + written + "/" + len + "）");
            }
            long partPayload = partPayloadLen[idx];
            if (cursor >= partPayload) {
                cursor -= partPayload;
                idx++;
                continue;
            }
            int n = (int) Math.min(len - written, partPayload - cursor);
            long fileOffset = (idx == 0) ? 8L + firstHeaderLen + cursor : cursor;
            readInto(parts.get(idx), fileOffset, out, written, n, name);
            written += n;
            cursor += n;
            if (cursor >= partPayload) {
                cursor -= partPayload;
                idx++;
            }
        }
        return out;
    }

    /**
     * 把某个张量的<b>一段</b>原始字节读进调用方给的缓冲（不分配新数组）。
     *
     * <p><b>为什么需要它</b>：大模型的单个张量可能几百 MB 到几个 GB。
     * 回读验证若把「源 + 回读」两份都读进堆，堆必爆。
     * 分块读让峰值内存与张量大小<b>无关</b> —— 这是 130GB / 400GB
     * 模型能跑通验证的前提。</p>
     *
     * @param name   张量名
     * @param offset 张量内的字节偏移
     * @param len    读取长度
     * @param dst    目标缓冲（长度必须 ≥ len）
     */
    public void readRawBytes(String name, long offset, int len, byte[] dst) throws IOException {
        TensorInfo info = header.get(name);
        if (info == null) {
            throw new IOException("没有这个张量：" + name);
        }
        if (offset < 0 || offset + len > info.nbytes()) {
            throw new IOException("读 " + name + " 的子区间越界：offset=" + offset
                    + " len=" + len + " 总量=" + info.nbytes());
        }
        if (dst == null || dst.length < len) {
            throw new IOException("目标缓冲太小：" + dst.length + " < " + len);
        }
        long cursor = info.startOffset + offset;
        int written = 0;
        int idx = 0;

        while (written < len) {
            if (idx >= parts.size()) {
                throw new EOFException("[safetensors] 读 " + name
                        + " 时 payload 结束（已读 " + written + "/" + len + "）");
            }
            long partPayload = partPayloadLen[idx];
            if (cursor >= partPayload) {
                cursor -= partPayload;
                idx++;
                continue;
            }
            int n = (int) Math.min(len - written, partPayload - cursor);
            long fileOffset = (idx == 0) ? 8L + firstHeaderLen + cursor : cursor;
            readInto(parts.get(idx), fileOffset, dst, written, n, name);
            written += n;
            cursor += n;
            if (cursor >= partPayload) {
                cursor -= partPayload;
                idx++;
            }
        }
    }

    /** 从某个分片的指定文件偏移读 n 字节到 out 的 dstOff 处。 */
    private void readInto(Path p, long fileOffset, byte[] out, int dstOff, int n, String tensorName)
            throws IOException {
        try (RandomAccessFile raf = new RandomAccessFile(p.toFile(), "r")) {
            raf.seek(fileOffset);
            int got = 0;
            while (got < n) {
                int r = raf.read(out, dstOff + got, n - got);
                if (r < 0) {
                    throw new EOFException("[safetensors] 读 " + tensorName + " 时在 "
                            + p.getFileName() + " 提前结束（" + got + "/" + n + "）");
                }
                got += r;
            }
        }
    }

    /**
     * 读取某个张量并转成 PyTorch {@link Tensor}。
     *
     * @param name   张量名。
     * @param device 目标设备（{@code null} / {@code "cpu"} 表示 CPU）。
     * @return 张量。
     */
    public Tensor load(String name, Device device) throws IOException {
        TensorInfo info = header.get(name);
        if (info == null) {
            throw new IOException("没有这个张量：" + name);
        }
        byte[] bytes = readRawBytes(name);
        SafeDType dtype = SafeDType.fromString(info.dtype);
        if (dtype == null) {
            throw new IOException("不支持的 dtype：" + info.dtype + "（张量 " + name + "）");
        }

        // 用 from_blob 把字节当成 tensor 的底层存储 —— 零拷贝，
        // 不需要在 Java 侧再构造一份 float[]。
        //
        // 关键：from_blob 的 strides 参数不能传 null。
        // libtorch 的 TensorMaker::computeStorageNbytes 会检查
        // sizes.size() == strides.size()，传 null（空数组）会直接抛
        // "dimensionality of sizes (2) must match dimensionality of strides (0)"。
        // 所以必须自己算连续布局的 strides。
        BytePointer ptr = new BytePointer(bytes);
        // from_blob 传的是 null deleter —— 意味着 PyTorch 不拥有这块内存，
        // 释放责任在 Java 侧。但 GC 可能在我们还用 tensor 的时候把 BytePointer
        // 回收掉（连带 native 内存被 deallocate），导致 use-after-free。
        // retainReference() 阻止这一点。
        ptr.retainReference();
        long[] shape = info.shape;
        long[] strides = contiguousStrides(shape);
        TensorOptions opts = new TensorOptions(dtype.toTorch());

        if (device == null || device.is_cpu()) {
            return torch.from_blob(ptr, shape, strides, null, opts, new DeviceOptional());
        }
        // 不能直接 from_blob 到 MPS / CUDA —— blob 是 CPU 主机内存，
        // 必须先在 CPU 上建好，再搬到目标设备。
        Tensor t = torch.from_blob(ptr, shape, strides, null, opts, new DeviceOptional());
        return t.to(device, dtype.toTorch());
    }

    /** 读取某个张量到 CPU。 */
    public Tensor load(String name) throws IOException {
        return load(name, null);
    }

    /**
     * 连续布局的 strides。
     *
     * <p>{@code strides[n-1] = 1}，{@code strides[i] = strides[i+1] * shape[i+1]}。</p>
     */
    public static long[] contiguousStrides(long[] shape) {
        int n = shape.length;
        long[] strides = new long[n];
        if (n == 0) return strides;
        strides[n - 1] = 1L;
        for (int i = n - 2; i >= 0; i--) {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        return strides;
    }

    /**
     * 列出所有张量名。
     */
    public List<String> tensorNames() {
        return new ArrayList<>(header.keySet());
    }

    /**
     * 判断某个张量是否存在。
     */
    public boolean contains(String name) {
        return header.containsKey(name);
    }
}
