package org.bytedeco.pytorch.data.safetensors.router;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.safetensors.SafeDType;
import org.bytedeco.pytorch.data.safetensors.SafeOpen;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;


/**
 * Unified Safetensors API router.
 *
 * <p>Selects between the transpiled Rust implementation ({@code safetensors} upstream
 * crate via nativebridge JNI) and the replicated zero-copy JavaCPP implementation
 * ({@code org.bytedeco.pytorch.data.safetensors}). The default backend is
 * {@link Backend#TRANSPILED_RUST}; both backends implement the same Python
 * {@code safetensors.torch} semantics.
 */
public final class SafetensorsRouter {
    public enum Backend { TRANSPILED_RUST, REPLICA_JAVACPP, FAST_PARALLEL }

    private static volatile Backend defaultBackend = Backend.TRANSPILED_RUST;

    private SafetensorsRouter() {}

    public static Backend getDefaultBackend() { return defaultBackend; }
    public static void setDefaultBackend(Backend backend) {
        if (backend == null) throw new IllegalArgumentException("backend == null");
        defaultBackend = backend;
    }

    /** Information about a tensor in a file header (framework-neutral). */
    public static final class TensorMeta {
        public final String name;
        public final String dtype;
        public final long[] shape;
        public final long start;
        public final long end;
        public TensorMeta(String name, String dtype, long[] shape, long start, long end) {
            this.name = name; this.dtype = dtype; this.shape = shape;
            this.start = start; this.end = end;
        }
        public long nbytes() { return end - start; }
        @Override public String toString() {
            return "TensorMeta{" + name + ", " + dtype + ", "
                    + java.util.Arrays.toString(shape) + ", [" + start + "," + end + "])}";
        }
    }

    public static final class Layout {
        public final long dataOffset;
        public final Map<String, TensorMeta> tensors;
        public Layout(long dataOffset, Map<String, TensorMeta> tensors) {
            this.dataOffset = dataOffset; this.tensors = tensors;
        }
    }

    // -------------------- save ----------------------------------------------
    public static byte[] save(Map<String, Tensor> tensors, Map<String, String> metadata) {
        return save(tensors, metadata, defaultBackend);
    }
    public static byte[] save(Map<String, Tensor> tensors, Map<String, String> metadata, Backend backend) {
        return switch (backend) {
            case TRANSPILED_RUST -> ai.huggingface.safetensors.SafeTensors.save(tensors, metadata);
            case REPLICA_JAVACPP, FAST_PARALLEL -> {
                try {
                    java.nio.file.Path tmp = java.nio.file.Files.createTempFile("nb_st_replica_", ".safetensors");
                    try {
                        SafeTensors.save(tensors, tmp.toFile(), metadata);
                        yield java.nio.file.Files.readAllBytes(tmp);
                    } finally { java.nio.file.Files.deleteIfExists(tmp); }
                } catch (IOException e) { throw new RuntimeException(e); }
            }
        };
    }

    public static Layout saveFile(Map<String, Tensor> tensors, Path filename,
                                  Map<String, String> metadata) throws IOException {
        return saveFile(tensors, filename, metadata, defaultBackend);
    }
    public static Layout saveFile(Map<String, Tensor> tensors, Path filename,
                                  Map<String, String> metadata, Backend backend) throws IOException {
        return switch (backend) {
            case TRANSPILED_RUST -> {
                ai.huggingface.safetensors.SafeTensors.FileLayout l = ai.huggingface.safetensors.SafeTensors.saveFile(tensors, filename, metadata);
                java.util.Map<String, TensorMeta> m = new java.util.LinkedHashMap<>();
                for (java.util.Map.Entry<String, ai.huggingface.safetensors.SafeTensors.TensorMeta> e : l.tensors.entrySet()) {
                    m.put(e.getKey(), new TensorMeta(e.getKey(), e.getValue().dtype, e.getValue().shape,
                            e.getValue().start, e.getValue().end));
                }
                yield new Layout(l.dataOffset, m);
            }
            case REPLICA_JAVACPP, FAST_PARALLEL -> {
                SafeTensors.save(tensors, filename.toFile(), metadata);
                Map<String, String> md = SafeTensors.readMetadata(filename.toFile());
                java.util.Map<String, TensorMeta> m = new java.util.LinkedHashMap<>();
                long offset = 0;
                // Derive header length from the file itself (8-byte length prefix).
                byte[] head = new byte[8];
                try (java.io.RandomAccessFile raf = new java.io.RandomAccessFile(filename.toFile(), "r")) {
                    raf.readFully(head);
                }
                long headerLen = 0;
                for (int i = 0; i < 8; i++) headerLen |= (head[i] & 0xFFL) << (8 * i);
                offset = 8 + headerLen;
                // Replica stores metadata map; tensor layout read via SafeOpen.
                try (SafeOpen so = SafeOpen.open(filename.toFile())) {
                    for (SafeOpen.TensorInfo ti : so.tensorInfos().values()) {
                        m.put(ti.name, new TensorMeta(ti.name, ti.dtype, ti.shape, ti.start, ti.end));
                    }
                }
                yield new Layout(offset, m);
            }
        };
    }

    // -------------------- load ----------------------------------------------
    public static Map<String, Tensor> load(byte[] data) { return load(data, defaultBackend); }
    public static Map<String, Tensor> load(byte[] data, Backend backend) {
        return switch (backend) {
            case TRANSPILED_RUST -> ai.huggingface.safetensors.SafeTensors.load(data);
            case REPLICA_JAVACPP -> {
                try {
                    java.nio.file.Path tmp = java.nio.file.Files.createTempFile("nb_st_replica_", ".safetensors");
                    try {
                        java.nio.file.Files.write(tmp, data);
                        yield SafeTensors.loadAsTensors(tmp.toFile(), true);
                    } finally { java.nio.file.Files.deleteIfExists(tmp); }
                } catch (IOException e) { throw new RuntimeException(e); }
            }
            case FAST_PARALLEL -> {
                try {
                    java.nio.file.Path tmp = java.nio.file.Files.createTempFile("nb_st_fast_", ".safetensors");
                    try {
                        java.nio.file.Files.write(tmp, data);
                        try (ai.huggingface.safetensors.acceleration.FastSafeLoader loader =
                                     new ai.huggingface.safetensors.acceleration.FastSafeLoader(tmp)) {
                            yield loader.loadAll();
                        }
                    } finally { java.nio.file.Files.deleteIfExists(tmp); }
                } catch (IOException e) { throw new RuntimeException(e); }
            }
        };
    }

    public static Map<String, Tensor> loadFile(Path file) throws IOException {
        return loadFile(file, defaultBackend);
    }
    public static Map<String, Tensor> loadFile(Path file, Backend backend) throws IOException {
        return switch (backend) {
            case TRANSPILED_RUST -> ai.huggingface.safetensors.SafeTensors.loadFile(file, false);
            case REPLICA_JAVACPP -> SafeTensors.loadAsTensors(file.toFile(), true);
            case FAST_PARALLEL -> {
                // True zero-copy: pin the FFM arena for process lifetime so the
                // returned from_blob Tensor views stay valid after loader.close().
                try (ai.huggingface.safetensors.acceleration.FastSafeLoader loader =
                             new ai.huggingface.safetensors.acceleration.FastSafeLoader(file)) {
                    yield loader.loadAll();
                }
            }
        };
    }

    /** Lazy handle mirroring {@code safetensors.safe_open}. */
    public interface SafeHandle extends AutoCloseable {
        java.util.List<String> keys();
        Map<String, String> metadata();
        TensorMeta getTensorMeta(String name);
        Tensor getTensor(String name) throws IOException;
        Map<String, Tensor> getTensors() throws IOException;
        @Override void close();
    }

    public static SafeHandle safeOpen(Path file) throws IOException { return safeOpen(file, defaultBackend); }
    public static SafeHandle safeOpen(Path file, Backend backend) throws IOException {
        return switch (backend) {
            case TRANSPILED_RUST -> {
                ai.huggingface.safetensors.SafeTensors.SafeOpen so = ai.huggingface.safetensors.SafeTensors.safeOpen(file);
                yield new SafeHandle() {
                    public java.util.List<String> keys() { return so.keys(); }
                    public Map<String, String> metadata() { return so.metadata(); }
                    public TensorMeta getTensorMeta(String name) {
                        ai.huggingface.safetensors.SafeTensors.TensorMeta m = so.getTensorMeta(name);
                        return new TensorMeta(m.name, m.dtype, m.shape, m.start, m.end);
                    }
                    public Tensor getTensor(String name) { return so.getTensor(name); }
                    public Map<String, Tensor> getTensors() { return so.getTensors(); }
                    public void close() { so.close(); }
                };
            }
            case REPLICA_JAVACPP, FAST_PARALLEL -> {
                SafeOpen so = SafeOpen.open(file.toFile());
                yield new SafeHandle() {
                    public java.util.List<String> keys() { return so.keys(); }
                    public Map<String, String> metadata() { return so.metadata(); }
                    public TensorMeta getTensorMeta(String name) {
                        SafeOpen.TensorInfo m = so.tensorInfos().get(name);
                        if (m == null) throw new IllegalArgumentException("tensor not found: " + name);
                        return new TensorMeta(m.name, m.dtype, m.shape, m.start, m.end);
                    }
                    public Tensor getTensor(String name) throws IOException { return so.getTensor(name); }
                    public Map<String, Tensor> getTensors() throws IOException { return so.loadAll(); }
                    public void close() { try { so.close(); } catch (IOException ignored) {} }
                };
            }
        };
    }

    public static Map<String, String> readMetadata(Path file) throws IOException {
        return switch (defaultBackend) {
            case TRANSPILED_RUST -> ai.huggingface.safetensors.SafeTensors.readMetadata(file).metadata;
            case REPLICA_JAVACPP, FAST_PARALLEL -> SafeTensors.readMetadata(file.toFile());
        };
    }
}
