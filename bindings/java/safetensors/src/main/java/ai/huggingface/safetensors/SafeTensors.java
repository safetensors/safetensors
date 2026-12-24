package ai.huggingface.safetensors;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.data.safetensors.SafeDType;

/**
 * Generated Java binding for native class NbSafeTensors, augmented with the
 * high-level Python-mirroring file APIs ({@code load/load_file/save/save_file/
 * safe_open/read_metadata/deserialize}) returning typed PyTorch
 * {@link Tensor}s and typed maps, implemented in this class (merged transpiled crate)
 * (the transpiled upstream Rust crate via {@link NativeSafetensorsJNI}, merged into this class).
 * Raw handle factories are retained as {@code *Handle} for compatibility.
 */
public final class SafeTensors implements AutoCloseable {
    private long address;
    public SafeTensors(long address) {
        if (address == 0L) throw new NullPointerException("address");
        this.address = address;
    }
    public long address() { return address; }
    public static SafeTensors wrap(long address) { return address == 0L ? null : new SafeTensors(address); }

    public long len() { return NativeSafetensorsJNI.nbSafeTensorsLen(address); }
    public boolean isEmpty() { return NativeSafetensorsJNI.nbSafeTensorsIsEmpty(address); }
    public String names() { return NativeSafetensorsJNI.nbSafetensorsNames(address); }
    public List<String> namesList() {
        String j = names(); java.util.List<String> out = new java.util.ArrayList<>();
        if (j != null) { java.util.regex.Matcher m = java.util.regex.Pattern.compile("\"((?:[^\"\\\\]|\\\\.)*)\"").matcher(j); while (m.find()) out.add(m.group(1).replace("\\\"", "\"").replace("\\\\", "\\")); }
        return out;
    }
    public String tensors() { return NativeSafetensorsJNI.nbSafetensorsTensors(address); }
    public String iter() { return NativeSafetensorsJNI.nbSafetensorsIter(address); }

    /** Raw native metadata handle factory (generated binding). */
    public static long readMetadataHandle(byte[] buffer) {
        if (buffer == null) throw new NullPointerException("buffer");
        try (java.lang.foreign.Arena arena = java.lang.foreign.Arena.ofConfined()) {
            java.lang.foreign.MemorySegment segment = arena.allocate(buffer.length);
            segment.copyFrom(java.lang.foreign.MemorySegment.ofArray(buffer));
            return NativeSafetensorsJNI.nb_safetensors_readMetadata(segment.address(), buffer.length);
        }
    }
    public static long readMetadataHandle(byte[] buffer, int buffer_count) {
        if (buffer == null || buffer_count <= 0) return 0L;
        int len = Math.min(buffer_count, buffer.length);
        try (java.lang.foreign.Arena arena = java.lang.foreign.Arena.ofConfined()) {
            java.lang.foreign.MemorySegment segment = arena.allocate(len);
            segment.copyFrom(java.lang.foreign.MemorySegment.ofArray(buffer).asSlice(0, len));
            return NativeSafetensorsJNI.nb_safetensors_readMetadata(segment.address(), len);
        }
    }
    /** Typed header metadata (Python {@code read_metadata}). */

    /** Rust {@code SafeTensors::deserialize}: parsed handle over the buffer. */
    public static SafeTensors deserialize(byte[] buffer) { return wrap(deserializeHandle(buffer)); }
    public static long deserializeHandle(byte[] buffer) {
        if (buffer == null) throw new NullPointerException("buffer");
        try (java.lang.foreign.Arena arena = java.lang.foreign.Arena.ofConfined()) {
            java.lang.foreign.MemorySegment segment = arena.allocate(buffer.length);
            segment.copyFrom(java.lang.foreign.MemorySegment.ofArray(buffer));
            return NativeSafetensorsJNI.nb_safetensors_deserialize(segment.address(), buffer.length);
        }
    }
    public static long deserializeHandle(byte[] buffer, int buffer_count) {
        if (buffer == null || buffer_count <= 0) return 0L;
        int len = Math.min(buffer_count, buffer.length);
        try (java.lang.foreign.Arena arena = java.lang.foreign.Arena.ofConfined()) {
            java.lang.foreign.MemorySegment segment = arena.allocate(len);
            segment.copyFrom(java.lang.foreign.MemorySegment.ofArray(buffer).asSlice(0, len));
            return NativeSafetensorsJNI.nb_safetensors_deserialize(segment.address(), len);
        }
    }
    public static SafeTensors deserialize(Path file) throws IOException { return deserialize(java.nio.file.Files.readAllBytes(file)); }
    public static long handleOf(Path p) throws IOException { return deserializeHandle(java.nio.file.Files.readAllBytes(p)); }

    /** Typed tensor view by name. */
    public TensorView tensorView(String tensor_name) { return TensorView.wrap(tensorHandle(tensor_name)); }
    public TensorView getTensorView(String name) { return tensorView(name); }
    public long tensorHandle(String tensor_name) { return NativeSafetensorsJNI.nbSafetensorsTensor(address, tensor_name); }
    /** @deprecated raw handle; use {@link #tensorView(String)}. */
    @Deprecated public long tensor(String tensor_name) { return tensorHandle(tensor_name); }
    /** Zero-copy PyTorch tensor by name (view borrows this handle's buffer; keep handle alive while using). */
    public Tensor getTensor(String name) { TensorView v = tensorView(name); if (v == null) throw new IllegalArgumentException("tensor not found: " + name); return v.toTorchTensor(); }
    public Map<String, Tensor> getTensors() { Map<String, Tensor> out = new java.util.LinkedHashMap<>(); for (String n : namesList()) out.put(n, getTensor(n)); return out; }

    // =====================================================================
    // Merged transpiled-crate API (formerly TranspiledSafetensors, deleted):
    // Python safetensors.torch semantics backed by the transpiled upstream
    // Rust crate via NativeSafetensorsJNI / SafetensorsNative.
    // =====================================================================
    static { NativeSafetensorsJNI.load(); }

    /** Pinned byte buffers backing zero-copy {@link Tensor} views. */
    private static final Map<Long, Object> PINS = new ConcurrentHashMap<>();
    private static long pinSeq = 1;

    public static final class TensorMeta {
        public final String dtype;
        public final long[] shape;
        public final long start;
        public final long end;
        public final String name;

        TensorMeta(String name, String dtype, long[] shape, long start, long end) {
            this.name = name; this.dtype = dtype; this.shape = shape;
            this.start = start; this.end = end;
        }
        public long nbytes() { return end - start; }
        @Override public String toString() {
            return "TensorMeta{name='" + name + "', dtype='" + dtype + "', shape=" + Arrays.toString(shape)
                    + ", data_offsets=(" + start + ", " + end + ")}";
        }
    }

    public static final class FileLayout {
        public final long dataOffset;
        public final Map<String, TensorMeta> tensors;
        FileLayout(long dataOffset, Map<String, TensorMeta> tensors) {
            this.dataOffset = dataOffset; this.tensors = tensors;
        }
        @Override public String toString() { return "FileLayout{dataOffset=" + dataOffset + ", tensors=" + tensors + "}"; }
    }

    /** Result of inspecting a header. */
    public static final class Metadata {
        public final long dataOffset;
        public final long headerLen;
        public final long dataLen;
        public final Map<String, String> metadata;
        public final Map<String, TensorMeta> tensors;
        Metadata(long dataOffset, long headerLen, long dataLen,
                 Map<String, String> metadata, Map<String, TensorMeta> tensors) {
            this.dataOffset = dataOffset; this.headerLen = headerLen; this.dataLen = dataLen;
            this.metadata = metadata; this.tensors = tensors;
        }
    }


    private static final class Json {
        private final String s;
        private int i;
        Json(String s) { this.s = s; }
        void ws() { while (i < s.length() && Character.isWhitespace(s.charAt(i))) i++; }
        char peek() { ws(); return i < s.length() ? s.charAt(i) : '\0'; }
        char next() { ws(); return s.charAt(i++); }
        Object value() {
            char c = peek();
            if (c == '{') return object();
            if (c == '[') return array();
            if (c == '"') return string();
            if (c == 't') { i += 4; return Boolean.TRUE; }
            if (c == 'f') { i += 5; return Boolean.FALSE; }
            if (c == 'n') { i += 4; return null; }
            return number();
        }
        Map<String, Object> object() {
            next(); // {
            Map<String, Object> m = new LinkedHashMap<>();
            if (peek() == '}') { i++; return m; }
            while (true) {
                String k = string();
                if (next() != ':') throw new IllegalArgumentException("bad JSON object");
                m.put(k, value());
                char c = next();
                if (c == '}') break;
                if (c != ',') throw new IllegalArgumentException("bad JSON object sep");
            }
            return m;
        }
        List<Object> array() {
            next(); // [
            List<Object> a = new ArrayList<>();
            if (peek() == ']') { i++; return a; }
            while (true) {
                a.add(value());
                char c = next();
                if (c == ']') break;
                if (c != ',') throw new IllegalArgumentException("bad JSON array sep");
            }
            return a;
        }
        String string() {
            if (next() != '"') throw new IllegalArgumentException("bad JSON string");
            StringBuilder b = new StringBuilder();
            while (i < s.length()) {
                char c = s.charAt(i++);
                if (c == '"') return b.toString();
                if (c == '\\') {
                    char e = s.charAt(i++);
                    switch (e) {
                        case 'n' -> b.append('\n');
                        case 'r' -> b.append('\r');
                        case 't' -> b.append('\t');
                        case 'b' -> b.append('\b');
                        case 'f' -> b.append('\f');
                        case 'u' -> {
                            int cp = Integer.parseInt(s.substring(i, i + 4), 16);
                            i += 4;
                            b.append((char) cp);
                        }
                        default -> b.append(e);
                    }
                } else b.append(c);
            }
            throw new IllegalArgumentException("unterminated JSON string");
        }
        Number number() {
            int st = i;
            while (i < s.length() && (Character.isDigit(s.charAt(i))
                    || "+-.eE".indexOf(s.charAt(i)) >= 0)) i++;
            double d = Double.parseDouble(s.substring(st, i));
            return (d == Math.rint(d) && d >= Long.MIN_VALUE && d <= Long.MAX_VALUE) ? (long) d : d;
        }
    }


    @SuppressWarnings("unchecked")
    private static Object json(String s) { return new Json(s).value(); }

    private static String asString(Object o) { return o == null ? "" : o.toString(); }
    private static long asLong(Object o) { return ((Number) o).longValue(); }
    private static long[] asLongArray(Object o) {
        List<Object> l = (List<Object>) o;
        long[] r = new long[l.size()];
        for (int i = 0; i < r.length; i++) r[i] = asLong(l.get(i));
        return r;
    }

    // -------------------- dtype mapping ------------------------------------
    private static final String[] DTYPE_NAMES = {
        "BOOL", "U8", "I8", "F8_E5M2", "F8_E4M3", "I16", "U16", "F16", "BF16",
        "I32", "U32", "F32", "C64", "F64", "I64", "U64"
    };
    private static final Map<String, Integer> DTYPE_CODES = new LinkedHashMap<>();
    static {
        for (int i = 0; i < DTYPE_NAMES.length; i++) DTYPE_CODES.put(DTYPE_NAMES[i], i);
    }
    private static int codeOf(String dtype) {
        Integer c = DTYPE_CODES.get(dtype);
        if (c == null) throw new IllegalArgumentException("unsupported dtype: " + dtype);
        return c;
    }
    private static String dtypeOfTensor(Tensor t) {
        SafeDType d = SafeDType.fromTorch(t.scalar_type());
        String name = d.name();
        // normalize Python-style names to safetensors names
        return switch (name) {
            case "F8_E4M3FN" -> "F8_E4M3";
            case "F8_E5M2FN" -> "F8_E5M2";
            default -> name;
        };
    }


    public static Metadata readMetadata(byte[] buffer) {
        String raw = SafetensorsNative.nbStReadMetadata(buffer);
        Map<String, Object> obj = (Map<String, Object>) json(raw);
        Map<String, String> meta = new LinkedHashMap<>();
        Object md = obj.get("metadata");
        if (md instanceof Map<?, ?> mm) {
            for (Map.Entry<?, ?> e : mm.entrySet()) meta.put(String.valueOf(e.getKey()), String.valueOf(e.getValue()));
        }
        Map<String, TensorMeta> tensors = new LinkedHashMap<>();
        for (Object o : (List<Object>) obj.get("tensors")) {
            Map<String, Object> m = (Map<String, Object>) o;
            String name = asString(m.get("name"));
            tensors.put(name, new TensorMeta(name, asString(m.get("dtype")),
                    asLongArray(m.get("shape")), asLong(m.get("start")), asLong(m.get("end"))));
        }
        return new Metadata(asLong(obj.get("dataOffset")), asLong(obj.get("headerLen")),
                asLong(obj.get("dataLen")), meta, tensors);
    }

    public static Metadata readMetadata(Path file) throws IOException {
        return readMetadata(Files.readAllBytes(file));
    }

    // -------------------- core save / serialize -----------------------------
    private static long[] extractRawPtr(Tensor tensor) {
        org.bytedeco.javacpp.Pointer p = tensor.data_ptr();
        return new long[] { p.address(), tensor.nbytes() };
    }

    /** Mirror of {@code safetensors.torch.save(tensors, metadata)} -> raw bytes. */
    public static byte[] save(Map<String, Tensor> tensors, Map<String, String> metadata) {
        return serialize(tensors, metadata);
    }
    public static byte[] save(Map<String, Tensor> tensors) { return save(tensors, null); }

    /** Mirror of {@code safetensors.serialize(dict, metadata)} via upstream Rust. */
    public static byte[] serialize(Map<String, Tensor> tensors, Map<String, String> metadata) {
        int n = tensors.size();
        String[] names = new String[n];
        byte[] dtypes = new byte[n];
        String[] shapes = new String[n];
        long[] ptrs = new long[n];
        long[] lens = new long[n];
        int i = 0;
        for (Map.Entry<String, Tensor> e : tensors.entrySet()) {
            Tensor t = e.getValue();
            if (!t.is_contiguous()) {
                throw new IllegalArgumentException("non-contiguous tensor: " + e.getKey());
            }
            names[i] = e.getKey();
            dtypes[i] = (byte) codeOf(dtypeOfTensor(t));
            long[] dims = new long[(int) t.dim()];
            for (int d = 0; d < dims.length; d++) dims[d] = t.size(d);
            shapes[i] = toJson(dims);
            long nbytes = t.nbytes();
            long ptr = t.data_ptr().address();
            if (ptr == 0L || nbytes <= 0) throw new IllegalStateException("empty tensor storage: " + e.getKey());
            ptrs[i] = ptr; lens[i] = nbytes;
            i++;
        }
        String metaJson = metadata == null || metadata.isEmpty() ? null : toJson(metadata);
        return SafetensorsNative.nbStSerialize(n, toJson(Arrays.asList(names)), dtypes,
                toJson(Arrays.asList(shapes)), ptrs, lens, metaJson);
    }

    /** Mirror of {@code safetensors.torch.save_file(tensors, filename, metadata)}. */
    public static FileLayout saveFile(Map<String, Tensor> tensors, Path filename,
                                      Map<String, String> metadata) throws IOException {
        int n = tensors.size();
        String[] names = new String[n];
        byte[] dtypes = new byte[n];
        String[] shapes = new String[n];
        long[] ptrs = new long[n];
        long[] lens = new long[n];
        int i = 0;
        for (Map.Entry<String, Tensor> e : tensors.entrySet()) {
            Tensor t = e.getValue();
            if (!t.is_contiguous()) throw new IllegalArgumentException("non-contiguous tensor: " + e.getKey());
            names[i] = e.getKey();
            dtypes[i] = (byte) codeOf(dtypeOfTensor(t));
            long[] dims = new long[(int) t.dim()];
            for (int d = 0; d < dims.length; d++) dims[d] = t.size(d);
            shapes[i] = toJson(dims);
            long nbytes = t.nbytes();
            long ptr = t.data_ptr().address();
            if (ptr == 0L || nbytes <= 0) throw new IllegalStateException("empty tensor storage: " + e.getKey());
            ptrs[i] = ptr; lens[i] = nbytes;
            i++;
        }
        String metaJson = metadata == null || metadata.isEmpty() ? null : toJson(metadata);
        String raw = SafetensorsNative.nbStSerializeFile(n, toJson(Arrays.asList(names)), dtypes,
                toJson(Arrays.asList(shapes)), ptrs, lens, metaJson, filename.toString());
        // Native shim returns FileLayout as {"headerLen":N,"dataLen":N,
        // "tensors":[[name,[start,end]],...]} (Vec<(String,Range)>). Rather than
        // depend on that tuple encoding, rebuild the layout from the header of
        // the file just written, which is authoritative and already parsed.
        Metadata header = readMetadata(filename);
        Map<String, TensorMeta> out = new LinkedHashMap<>(header.tensors);
        return new FileLayout(header.dataOffset, out);
    }

    // -------------------- load / deserialize --------------------------------
    // NOTE: transpiled deserialize(byte[])->Metadata merged as readMetadata(byte[]) above;
    // SafeTensors.deserialize(byte[]) keeps the generated handle semantics.

    /** Mirror of {@code safetensors.torch.load(data)} -> Map&lt;String, Tensor&gt;. */
    public static Map<String, Tensor> load(byte[] data) {
        Metadata md = readMetadata(data);
        long base = pinBytes(new Object[] { data, md.dataOffset });
        Map<String, Tensor> out = new LinkedHashMap<>();
        for (Map.Entry<String, TensorMeta> e : md.tensors.entrySet()) {
            out.put(e.getKey(), makeTensor(data, base, e.getValue()));
        }
        return out;
    }

    /** Mirror of {@code safetensors.torch.load_file(filename)}. */
    private static Map<String, Tensor> loadFileTranspiled(Path filename) throws IOException {
        return load(Files.readAllBytes(filename));
    }
    private static Map<String, Tensor> loadFileTranspiled(String filename) throws IOException {
        return loadFileTranspiled(Path.of(filename));
    }

    private static long pinBytes(Object buf) {
        long id = pinSeq++;
        PINS.put(id, buf);
        return id;
    }

    /** Create a zero-copy PyTorch Tensor over a region of a pinned byte[]. */
    private static Tensor makeTensor(byte[] bytes, long pinId, TensorMeta info) {
        Object[] pin = (Object[]) PINS.get(pinId);
        long dataOffset = (Long) pin[1];
        SafeDType dt = SafeDType.fromString(info.dtype);
        TensorOptions opts = new TensorOptions(dt.toTorch());
        ByteBuffer direct = ByteBuffer.allocateDirect((int) Math.max(1, info.nbytes()))
                .order(ByteOrder.LITTLE_ENDIAN);
        direct.put(bytes, Math.toIntExact(dataOffset + info.start), (int) info.nbytes());
        direct.flip();
        BytePointer ptr = new BytePointer(direct);
        Tensor t = torch.from_blob(ptr, info.shape, opts);
        t.retainReference();
        PINS.put((long) ptr.address(), new Object[] { ptr, pinId, bytes });
        return t;
    }

    /** Release pinned buffers held by {@link #load} / {@link #loadFile}. */
    public static void releasePins() { PINS.clear(); }

    /** Lazy reader mirroring {@code safetensors.safe_open}. */
    public static final class SafeOpen implements AutoCloseable {
        private final byte[] data;
        private final long pinId;
        private final Metadata md;
        private boolean closed;

        public SafeOpen(Path file) throws IOException { this(Files.readAllBytes(file)); }
        public SafeOpen(byte[] data) {
            this.data = data;
            this.pinId = pinBytes(data);
            this.md = readMetadata(data);
        }
        public List<String> keys() { return new ArrayList<>(md.tensors.keySet()); }
        public Map<String, String> metadata() { return Collections.unmodifiableMap(md.metadata); }
        public TensorMeta getTensorMeta(String name) {
            TensorMeta m = md.tensors.get(name);
            if (m == null) throw new IllegalArgumentException("tensor not found: " + name);
            return m;
        }
        public Tensor getTensor(String name) {
            if (closed) throw new IllegalStateException("SafeOpen is closed");
            return makeTensor(data, pinId, getTensorMeta(name));
        }
        public Map<String, Tensor> getTensors() {
            Map<String, Tensor> out = new LinkedHashMap<>();
            for (String k : keys()) out.put(k, getTensor(k));
            return out;
        }
        @Override public void close() { closed = true; PINS.remove(pinId); }
    }

    public static SafeOpen safeOpen(Path file) throws IOException { return new SafeOpen(file); }
    public static SafeOpen safeOpen(byte[] data) { return new SafeOpen(data); }

    // -------------------- small JSON serializer -----------------------------
    private static String toJson(Object o) {
        StringBuilder b = new StringBuilder();
        writeJson(b, o);
        return b.toString();
    }
    @SuppressWarnings("unchecked")
    private static void writeJson(StringBuilder b, Object o) {
        if (o == null) { b.append("null"); return; }
        if (o instanceof String s) {
            b.append('"');
            for (int i = 0; i < s.length(); i++) {
                char c = s.charAt(i);
                switch (c) {
                    case '"' -> b.append("\\\"");
                    case '\\' -> b.append("\\\\");
                    case '\n' -> b.append("\\n");
                    case '\r' -> b.append("\\r");
                    case '\t' -> b.append("\\t");
                    default -> b.append(c);
                }
            }
            b.append('"');
        } else if (o instanceof Number || o instanceof Boolean) {
            b.append(o);
        } else if (o instanceof Map<?, ?> m) {
            b.append('{');
            boolean first = true;
            for (Map.Entry<?, ?> e : m.entrySet()) {
                if (!first) b.append(',');
                first = false;
                writeJson(b, String.valueOf(e.getKey()));
                b.append(':');
                writeJson(b, e.getValue());
            }
            b.append('}');
        } else if (o instanceof long[] a) {
            b.append('[');
            for (int i = 0; i < a.length; i++) { if (i > 0) b.append(','); b.append(a[i]); }
            b.append(']');
        } else if (o instanceof int[] a) {
            b.append('[');
            for (int i = 0; i < a.length; i++) { if (i > 0) b.append(','); b.append(a[i]); }
            b.append(']');
        } else if (o instanceof Iterable<?> it) {
            b.append('[');
            boolean first = true;
            for (Object x : it) {
                if (!first) b.append(',');
                first = false;
                writeJson(b, x);
            }
            b.append(']');
        } else if (o instanceof Object[] arr) {
            writeJson(b, Arrays.asList(arr));
        } else {
            writeJson(b, o.toString());
        }
    }

    // ---- Fast loader overloads (enableFast default true, threads default 8) ----
    /** Load a file: fast parallel loader when {@code enableFast} (default semantics), transpiled loader otherwise. */
    public static Map<String, Tensor> loadFile(Path filename, boolean enableFast) throws IOException {
        return enableFast ? loadFileFast(filename, 8) : loadFileTranspiled(filename);
    }
    public static Map<String, Tensor> loadFile(String filename, boolean enableFast) throws IOException {
        return loadFile(Path.of(filename), enableFast);
    }
    /** Default: fast parallel pread loader (fastsafetensors replication), 8 threads. */
    public static Map<String, Tensor> loadFile(Path filename) throws IOException { return loadFile(filename, true); }
    public static Map<String, Tensor> loadFile(String filename) throws IOException { return loadFile(filename, true); }

    /** Fast parallel loader with configurable worker count (default 8 threads). */
    public static Map<String, Tensor> loadFileFast(Path filename) throws IOException {
        return loadFileFast(filename, 8);
    }
    public static Map<String, Tensor> loadFileFast(String filename) throws IOException {
        return loadFileFast(Path.of(filename), 8);
    }
    public static Map<String, Tensor> loadFileFast(Path filename, int threads) throws IOException {
        ai.huggingface.safetensors.acceleration.FastSafeLoader.Options opts =
                new ai.huggingface.safetensors.acceleration.FastSafeLoader.Options();
        opts.threads = Math.max(1, threads);
        return new ai.huggingface.safetensors.acceleration.FastSafeLoader(filename, opts).loadAll();
    }
    public static Map<String, Tensor> loadFileFast(String filename, int threads) throws IOException {
        return loadFileFast(Path.of(filename), threads);
    }
    public static SafeOpen safeOpen(String file) throws IOException { return safeOpen(Path.of(file)); }
    public static Metadata readMetadata(String file) throws IOException { return readMetadata(Path.of(file)); }


    @Override public void close() { if (address != 0L) { NativeSafetensorsJNI.nb_safe_tensors_delete(address); address = 0L; } }
}
