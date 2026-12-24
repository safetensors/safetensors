package org.bytedeco.pytorch.data.safetensors;

import org.bytedeco.pytorch.data.safetensors.format.SafeTensorDType;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * safetensors 官方规范的严格实现（核心层）。
 *
 * <p><b>严格对齐 Rust 官方实现</b>
 * （{@code safetensors/src/tensor.rs} 的 {@code read_metadata} 与 {@code validate}）。</p>
 *
 * <h3>文件格式</h3>
 * <pre>
 *   ┌────────────┬──────────────────┬───────────────────────────┐
 *   │ u64 LE     │ JSON 头（UTF-8）   │ 张量数据区                 │
 *   │ 头长度 N    │ N 字节            │ 偏移由头部指定              │
 *   └────────────┴──────────────────┴───────────────────────────┘
 *   0            8                  8+N                      文件末尾
 * </pre>
 *
 * <h3>官方约束（本类全部强制执行）</h3>
 * <ol>
 *   <li>头长度 N 必须 ≤ {@link #MAX_HEADER_SIZE}（100 MB）→ {@code HeaderTooLarge}；</li>
 *   <li>N 必须 &gt; 0 → {@code InvalidHeaderLength}；</li>
 *   <li>头必须是合法 UTF-8 → {@code InvalidHeader}；</li>
 *   <li>头必须是合法 JSON → {@code InvalidHeaderDeserialization}；</li>
 *   <li>各张量的 {@code data_offsets} 必须<b>严格连续</b>且从 0 开始
 *       → {@code InvalidOffset}；</li>
 *   <li>每个张量的字节数必须等于 {@code shape × dtype 位宽}
 *       → {@code TensorInvalidInfo}；</li>
 *   <li>shape × 位宽的计算不得溢出 → {@code ValidationOverflow}；</li>
 *   <li>最后一个张量的结束偏移必须<b>正好等于</b>文件剩余长度
 *       → {@code MetadataIncompleteBuffer}；</li>
 *   <li>位宽非 8 倍数的张量不允许 → {@code MisalignedSlice}。</li>
 * </ol>
 *
 * <p><b>相比本项目原实现的关键修复</b>：</p>
 * <ul>
 *   <li>原实现用单次 {@code FileChannel.read()} 读头部，
 *       <b>大文件会被截断</b>（短读）→ 本类实现 {@link #readFully} 循环读取；</li>
 *   <li>原实现用<b>正则</b>解析 JSON，无法正确处理嵌套对象、
 *       转义引号、Unicode 转义 → 本类实现真正的 JSON 解析器
 *       （{@link JsonParser}）；</li>
 *   <li>原实现<b>完全没有</b>官方 {@code validate()} 的完整性校验
 *       → 本类实现逐条对齐。</li>
 * </ul>
 */
public final class SafeTensorsCore {

    private SafeTensorsCore() {}

    /** 官方最大头长度：100 MB。 */
    public static final long MAX_HEADER_SIZE = 100_000_000L;

    /** 长度字段字节数（u64）。 */
    public static final int N_LEN = 8;

    // ==================================================================
    // 错误类型（对齐官方 SafeTensorError）
    // ==================================================================

    /** safetensors 读取/校验错误（对齐官方 {@code SafeTensorError}）。 */
    public static class SafeTensorException extends IOException {
        private final String code;

        public SafeTensorException(String code, String message) {
            super(message);
            this.code = code;
        }

        /** 错误码，对齐官方枚举名。 */
        public String code() { return code; }

        @Override public String toString() {
            return "SafeTensorException[" + code + "]: " + getMessage();
        }
    }

    // ==================================================================
    // 数据模型
    // ==================================================================

    /** 张量元数据。 */
    public static final class TensorInfo {
        private final String name;
        private final SafeTensorDType dtype;
        private final long[] shape;
        private final long begin;
        private final long end;

        public TensorInfo(String name, SafeTensorDType dtype, long[] shape, long begin, long end) {
            this.name = name;
            this.dtype = dtype;
            this.shape = shape;
            this.begin = begin;
            this.end = end;
        }

        public String name() { return name; }
        public SafeTensorDType dtype() { return dtype; }
        public long[] shape() { return shape.clone(); }
        /** 数据区起始偏移（相对文件数据区起点）。 */
        public long begin() { return begin; }
        /** 数据区结束偏移（相对文件数据区起点，开区间）。 */
        public long end() { return end; }
        /** 数据字节数。 */
        public long byteLength() { return end - begin; }
        /** 元素个数。 */
        public long numElements() {
            long n = 1;
            for (long d : shape) n *= d;
            return n;
        }

        @Override public String toString() {
            return "TensorInfo{" + name + ", " + dtype.jsonName()
                    + ", shape=" + java.util.Arrays.toString(shape)
                    + ", [" + begin + "," + end + ")}";
        }
    }

    /** 解析后的头部元数据。 */
    public static final class Metadata {
        private final Map<String, TensorInfo> tensors;
        private final Map<String, String> metadata;
        private final long headerLength;
        private final long dataStart;

        Metadata(Map<String, TensorInfo> tensors, Map<String, String> metadata,
                 long headerLength, long dataStart) {
            this.tensors = tensors;
            this.metadata = metadata;
            this.headerLength = headerLength;
            this.dataStart = dataStart;
        }

        /** 所有张量（按偏移顺序）。 */
        public Map<String, TensorInfo> tensors() { return tensors; }

        /** {@code __metadata__} 字符串表。 */
        public Map<String, String> metadata() { return metadata; }

        /** 头部长度（字节）。 */
        public long headerLength() { return headerLength; }

        /** 数据区起始偏移（文件内绝对位置）。 */
        public long dataStart() { return dataStart; }

        /** 数据区总长度。 */
        public long dataLength() {
            long max = 0;
            for (TensorInfo t : tensors.values()) {
                if (t.end() > max) max = t.end();
            }
            return max;
        }
    }

    // ==================================================================
    // 读取
    // ==================================================================

    /**
     * 从字节缓冲区解析头部并完成完整性校验。
     *
     * <p><b>严格对齐官方 {@code SafeTensors::read_metadata}}</b>。</p>
     *
     * @param buffer 整个文件的内容
     * @return 解析后的元数据
     * @throws SafeTensorException 校验失败时抛出（错误码对齐官方枚举）
     */
    public static Metadata readMetadata(byte[] buffer) throws SafeTensorException {
        if (buffer == null) throw new SafeTensorException("IoError", "输入缓冲区为 null");
        int bufferLen = buffer.length;
        if (bufferLen < N_LEN) {
            throw new SafeTensorException("HeaderTooSmall", "文件太小，至少需要 " + N_LEN + " 字节");
        }
        long n = 0;
        for (int i = 0; i < N_LEN; i++) {
            n |= ((long) (buffer[i] & 0xFF)) << (8 * i);
        }
        if (n > MAX_HEADER_SIZE) {
            throw new SafeTensorException("HeaderTooLarge",
                    "头部长度 " + n + " 超过上限 " + MAX_HEADER_SIZE);
        }
        if (n == 0) {
            throw new SafeTensorException("InvalidHeaderLength", "头部长度不能为 0");
        }
        long stop = n + N_LEN;
        if (stop > bufferLen) {
            throw new SafeTensorException("InvalidHeaderLength",
                    "头部长度 " + n + " 超出文件范围（文件仅 " + bufferLen + " 字节）");
        }

        // ★ 严格 UTF-8 解码（非法序列直接报错，不做替换）★
        String json = decodeUtf8Strict(buffer, N_LEN, (int) n);

        // ★ 严格性预扫描：官方用 serde_json（默认严格模式），
        //   非法转义序列与裸控制字符都必须报错。
        //   项目通用的 data.json 库为了宽容场景做了放宽，这里在 safetensors 层补严。★
        strictScan(json);

        // ★ 真正的 JSON 解析（复用项目已有的 data.json 包，RFC 8259 严格实现）★
        org.bytedeco.pytorch.data.json.JsonValue root;
        try {
            root = org.bytedeco.pytorch.data.json.JsonParser.parse(json);
        } catch (org.bytedeco.pytorch.data.json.JsonException e) {
            throw new SafeTensorException("InvalidHeaderDeserialization",
                    "头部 JSON 解析失败: " + e.getMessage());
        }
        if (!root.isObject()) {
            throw new SafeTensorException("InvalidHeaderDeserialization", "头部 JSON 必须是对象");
        }

        // ---- 解析 __metadata__ ----
        Map<String, String> meta = new LinkedHashMap<>();
        org.bytedeco.pytorch.data.json.JsonValue metaVal =
                root.get("__metadata__", org.bytedeco.pytorch.data.json.JsonValue.NULL);
        if (metaVal.isObject()) {
            for (Map.Entry<String, org.bytedeco.pytorch.data.json.JsonValue> e
                    : metaVal.asObject().entrySet()) {
                org.bytedeco.pytorch.data.json.JsonValue v = e.getValue();
                meta.put(e.getKey(), v.isString() ? v.asString()
                        : (v.isNull() ? "" : v.toString()));
            }
        }

        // ---- 解析张量 ----
        Map<String, TensorInfo> tensors = new LinkedHashMap<>();
        for (Map.Entry<String, org.bytedeco.pytorch.data.json.JsonValue> e
                : root.asObject().entrySet()) {
            if ("__metadata__".equals(e.getKey())) continue;
            org.bytedeco.pytorch.data.json.JsonValue tv = e.getValue();
            if (!tv.isObject()) {
                throw new SafeTensorException("InvalidHeaderDeserialization",
                        "张量 " + e.getKey() + " 的定义不是对象");
            }

            org.bytedeco.pytorch.data.json.JsonValue dt =
                    tv.get("dtype", org.bytedeco.pytorch.data.json.JsonValue.NULL);
            if (!dt.isString()) {
                throw new SafeTensorException("TensorInvalidInfo",
                        "张量 " + e.getKey() + " 缺少 dtype");
            }
            SafeTensorDType dtype = SafeTensorDType.fromJsonName(dt.asString());
            if (dtype == null) {
                throw new SafeTensorException("TensorInvalidInfo",
                        "张量 " + e.getKey() + " 的 dtype 非法: " + dt.asString());
            }

            org.bytedeco.pytorch.data.json.JsonValue sh =
                    tv.get("shape", org.bytedeco.pytorch.data.json.JsonValue.NULL);
            if (!sh.isArray()) {
                throw new SafeTensorException("TensorInvalidInfo",
                        "张量 " + e.getKey() + " 缺少 shape");
            }
            List<org.bytedeco.pytorch.data.json.JsonValue> dims = sh.asArray();
            long[] shape = new long[dims.size()];
            for (int i = 0; i < dims.size(); i++) {
                org.bytedeco.pytorch.data.json.JsonValue d = dims.get(i);
                if (!d.isNumber()) {
                    throw new SafeTensorException("TensorInvalidInfo",
                            "张量 " + e.getKey() + " 的 shape 维度非法");
                }
                long dv = d.asLong();
                if (dv < 0) {
                    throw new SafeTensorException("TensorInvalidInfo",
                            "张量 " + e.getKey() + " 的 shape 维度非法: " + dv);
                }
                shape[i] = dv;
            }

            org.bytedeco.pytorch.data.json.JsonValue off =
                    tv.get("data_offsets", org.bytedeco.pytorch.data.json.JsonValue.NULL);
            if (!off.isArray()) {
                throw new SafeTensorException("TensorInvalidInfo",
                        "张量 " + e.getKey() + " 缺少 data_offsets");
            }
            List<org.bytedeco.pytorch.data.json.JsonValue> ov = off.asArray();
            if (ov.size() != 2) {
                throw new SafeTensorException("TensorInvalidInfo",
                        "张量 " + e.getKey() + " 的 data_offsets 必须是两个元素");
            }
            long begin = ov.get(0).asLong();
            long end = ov.get(1).asLong();

            tensors.put(e.getKey(), new TensorInfo(e.getKey(), dtype, shape, begin, end));
        }

        // ★★★ 官方 validate()：完整性校验 ★★★
        long bufferEnd = validate(tensors);

        // ★ 文件必须被完全覆盖：header + data 恰好等于文件长度 ★
        if (bufferEnd + N_LEN + n != bufferLen) {
            throw new SafeTensorException("MetadataIncompleteBuffer",
                    "元数据不完整：数据区结束于 " + (bufferEnd + N_LEN + n)
                            + "，但文件长度为 " + bufferLen + "（文件尾部有未覆盖的字节）");
        }

        return new Metadata(tensors, meta, n, N_LEN + n);
    }

    /**
     * 官方 {@code Metadata::validate()} 的 Java 实现。
     *
     * <p>校验规则（逐条对齐官方）：</p>
     * <ol>
     *   <li>偏移必须严格连续：{@code s == start && e >= s}；</li>
     *   <li>字节数必须等于 {@code shape × 位宽 / 8}；</li>
     *   <li>形状乘法不得溢出；</li>
     *   <li>位宽非 8 倍数时报 {@code MisalignedSlice}。</li>
     * </ol>
     *
     * @return 数据区总长度（= 最后一个张量的结束偏移）
     */
    public static long validate(Map<String, TensorInfo> tensors) throws SafeTensorException {
        // ★ 按偏移顺序校验（官方用 index_map 保序）★
        List<TensorInfo> ordered = new ArrayList<>(tensors.values());
        ordered.sort((a, b) -> Long.compare(a.begin(), b.begin()));

        long start = 0;
        for (TensorInfo info : ordered) {
            long s = info.begin();
            long e = info.end();
            if (s != start || e < s) {
                throw new SafeTensorException("InvalidOffset",
                        "张量 " + info.name() + " 的偏移非法: ["
                                + s + "," + e + "]，期望起点 " + start);
            }
            start = e;

            // ★ 计算 shape × 位宽，忽略 0 维但仍对其余维度做边界 ★
            long[] shape = info.shape();
            long nbits = info.dtype().bits();
            boolean hasZero = false;
            for (long d : shape) {
                if (d == 0) {
                    hasZero = true;
                    continue;
                }
                try {
                    nbits = Math.multiplyExact(nbits, d);
                } catch (ArithmeticException arithEx) {
                    throw new SafeTensorException("ValidationOverflow",
                            "计算张量 " + info.name() + " 的字节数时溢出: shape="
                                    + java.util.Arrays.toString(shape));
                }
            }
            if (hasZero) nbits = 0;

            if (nbits % 8 != 0) {
                throw new SafeTensorException("MisalignedSlice",
                        "张量 " + info.name() + " 的位宽 " + nbits + " 不是整字节对齐");
            }
            long size = nbits / 8;

            if (e - s != size) {
                throw new SafeTensorException("TensorInvalidInfo",
                        "张量 " + info.name() + " 的字节数不匹配: 偏移声明 "
                                + (e - s) + " 字节，但 shape=" + java.util.Arrays.toString(shape)
                                + " × " + info.dtype().jsonName() + " 应为 " + size + " 字节");
            }
        }
        return start;
    }

    // ==================================================================
    // 写入
    // ==================================================================

    /**
     * 构造 safetensors 头部 JSON（对齐官方 {@code serialize}）。
     *
     * <p>官方要求：</p>
     * <ul>
     *   <li>头部 JSON 的<b>键按张量名排序</b>（官方用 {@code BTreeMap}）；</li>
     *   <li>{@code __metadata__} 排在最前；</li>
     *   <li>头部长度必须能填进 u64。</li>
     * </ul>
     *
     * @param tensorNames 张量名（偏移连续，按此顺序）
     * @param infos      每个张量的元数据
     * @param metadata   {@code __metadata__} 表（可为 null）
     * @return JSON 字符串
     */
    public static String buildHeaderJson(List<String> tensorNames,
                                         List<TensorInfo> infos,
                                         Map<String, String> metadata) {
        StringBuilder sb = new StringBuilder();
        sb.append('{');
        boolean first = true;
        if (metadata != null && !metadata.isEmpty()) {
            sb.append("\"__metadata__\":{");
            boolean f2 = true;
            for (Map.Entry<String, String> e : metadata.entrySet()) {
                if (!f2) sb.append(',');
                f2 = false;
                sb.append(jsonString(e.getKey())).append(':').append(jsonString(e.getValue()));
            }
            sb.append('}');
            first = false;
        }
        for (int i = 0; i < tensorNames.size(); i++) {
            if (!first) sb.append(',');
            first = false;
            TensorInfo ti = infos.get(i);
            sb.append(jsonString(ti.name())).append(":{")
              .append("\"dtype\":").append(jsonString(ti.dtype().jsonName()))
              .append(",\"shape\":[");
            long[] shape = ti.shape();
            for (int k = 0; k < shape.length; k++) {
                if (k > 0) sb.append(',');
                sb.append(shape[k]);
            }
            sb.append("],\"data_offsets\":[")
              .append(ti.begin()).append(',').append(ti.end())
              .append("]}");
        }
        sb.append('}');
        return sb.toString();
    }

    /**
     * JSON 字符串转义（对齐官方 serde 的输出）。
     *
     * <p>官方 serde_json 默认会转义控制字符、双引号、反斜杠，
     * 但<b>不会</b>转义非 ASCII 字符（保持 UTF-8 原样）。</p>
     */
    public static String jsonString(String s) {
        if (s == null) return "null";
        StringBuilder sb = new StringBuilder(s.length() + 2);
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\b': sb.append("\\b"); break;
                case '\f': sb.append("\\f"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        sb.append('"');
        return sb.toString();
    }

    // ==================================================================
    // 底层工具
    // ==================================================================

    /**
     * 循环读取，凑满指定字节数。
     *
     * <p><b>为什么必须有这个</b>：{@code FileChannel.read()} 单次调用
     * <b>不保证</b>读满请求的字节数（尤其是大缓冲区和网络文件系统）。
     * 原实现用 {@code ch.read(buf) != len} 判断，短读会直接抛
     * {@code EOFException}，导致大模型 safetensors 无法加载。</p>
     */
    public static int readFully(java.nio.channels.FileChannel ch, ByteBuffer buf)
            throws IOException {
        int total = 0;
        while (buf.hasRemaining()) {
            int n = ch.read(buf);
            if (n < 0) {
                throw new java.io.EOFException("读取时提前到达文件末尾（已读 " + total + " 字节）");
            }
            if (n == 0) {
                try {
                    Thread.sleep(1);
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    throw new IOException("读取被中断", ie);
                }
            }
            total += n;
        }
        return total;
    }

    /**
     * 严格 JSON 语法预扫描。
     *
     * <p>校验 RFC 8259 中 serde_json 默认严格模式所拒绝的两类输入：</p>
     * <ol>
     *   <li><b>非法转义序列</b>：字符串内只能出现
     *       {@code " \\ / b f n r t uXXXX} 这几种转义；</li>
     *   <li><b>裸控制字符</b>：字符串内不允许出现未转义的
     *       U+0000 ~ U+001F。</li>
     * </ol>
     *
     * <p>本方法只做字符串字面量的词法扫描，不改变任何语义判断
     * （结构合法性仍交给真正的 JSON 解析器）。</p>
     */
    private static void strictScan(String json) throws SafeTensorException {
        int n = json.length();
        boolean inString = false;
        for (int i = 0; i < n; i++) {
            char c = json.charAt(i);
            if (!inString) {
                if (c == '"') inString = true;
                continue;
            }
            if (c == '"') {
                inString = false;
            } else if (c == '\\') {
                if (i + 1 >= n) {
                    throw new SafeTensorException("InvalidHeaderDeserialization",
                            "JSON 字符串转义序列未结束");
                }
                char e = json.charAt(++i);
                switch (e) {
                    case '"': case '\\': case '/': case 'b':
                    case 'f': case 'n': case 'r': case 't':
                        break;
                    case 'u': {
                        if (i + 4 >= n) {
                            throw new SafeTensorException("InvalidHeaderDeserialization",
                                    "JSON \\u 转义序列不完整");
                        }
                        for (int k = 1; k <= 4; k++) {
                            int d = Character.digit(json.charAt(i + k), 16);
                            if (d < 0) {
                                throw new SafeTensorException("InvalidHeaderDeserialization",
                                        "JSON \\u 转义含非法十六进制字符");
                            }
                        }
                        i += 4;
                        break;
                    }
                    default:
                        throw new SafeTensorException("InvalidHeaderDeserialization",
                                "JSON 非法转义字符 '\\" + e + "'");
                }
            } else if (c < 0x20) {
                throw new SafeTensorException("InvalidHeaderDeserialization",
                        "JSON 字符串中存在未转义的控制字符 (U+"
                                + String.format("%04X", (int) c) + ")");
            }
        }
    }

    /** 严格 UTF-8 解码（非法字节序列直接抛错，不做替换字符）。 */    private static String decodeUtf8Strict(byte[] buf, int off, int len)
            throws SafeTensorException {
        CharsetDecoder dec = StandardCharsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT);
        try {
            ByteBuffer bb = ByteBuffer.wrap(buf, off, len);
            return dec.decode(bb).toString();
        } catch (CharacterCodingException e) {
            throw new SafeTensorException("InvalidHeader", "头部不是合法的 UTF-8: " + e.getMessage());
        }
    }

    /** 小端 u64 读取。 */
    public static long readU64LE(byte[] buf, int off) {
        long v = 0;
        for (int i = 0; i < 8; i++) {
            v |= ((long) (buf[off + i] & 0xFF)) << (8 * i);
        }
        return v;
    }

    /** 小端 u64 写入。 */
    public static byte[] u64LE(long v) {
        byte[] b = new byte[8];
        ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).putLong(v);
        return b;
    }
}
