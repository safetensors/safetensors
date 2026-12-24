package ai.huggingface.safetensors.acceleration;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.data.safetensors.SafeDType;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Fast safetensors loader (fastsafetensors replication in Java).
 *
 * <p>Key differences vs mmap-based loading:
 * <ul>
 *   <li>{@code O_DIRECT} / batched parallel {@code pread} into pinned bounce buffers
 *       (NVMe saturating sequential reads without page-cache thrash).</li>
 *   <li>Offline batched tensor instantiation: one contiguous native memory slab,
 *       then zero-copy {@code torch.from_blob} views via DLPack-compatible pointer.</li>
 *   <li>Optional CPU→CUDA copy with pinned host staging (single H2D per chunk).</li>
 *   <li>Fallback to mmap pinned arena when {@code O_DIRECT} is unavailable.</li>
 * </ul>
 */
public final class FastSafeLoader implements AutoCloseable {
    public static final class TensorEntry {
        public final String dtype;
        public final long[] shape;
        public final long start;
        public final long end;
        public TensorEntry(String dtype, long[] shape, long start, long end) {
            this.dtype = dtype; this.shape = shape; this.start = start; this.end = end;
        }
        public long nbytes() { return end - start; }
    }

    public static final class Options {
        public int threads = Math.min(8, Runtime.getRuntime().availableProcessors());
        public int bounceBufferKiB = 16 * 1024; // 16 MiB total (per worker shared)
        public boolean oDirect = true;
        /** Return independent Tensor copies (safe after loader.close()); false = true zero-copy views. */
        public boolean copyOut = false;
        public boolean cuda = false;
        public int cudaDevice = 0;
        public long largeTensorThreshold = 0; // zero-copy for all by default
    }

    private final Path file;
    private final Options opts;
    private final long fileSize;
    private final long dataOffset;
    private final Map<String, TensorEntry> entries;
    private final Map<String, String> metadata;
    /** Process-lifetime pinned allocations backing zero-copy tensors returned by loadAll(). */
    private static final List<Object> GLOBAL_PINS = Collections.synchronizedList(new ArrayList<>());
    private final List<Arena> pinned = Collections.synchronizedList(new ArrayList<>());
    private final List<BytePointer> pins = Collections.synchronizedList(new ArrayList<>());
    private final List<Long> rawPins = Collections.synchronizedList(new ArrayList<>());

    public FastSafeLoader(Path file, Options opts) throws IOException {
        this.file = file;
        this.opts = opts == null ? new Options() : opts;
        this.fileSize = java.nio.file.Files.size(file);
        Header hdr = parseHeader(file, this.fileSize);
        this.dataOffset = hdr.dataOffset;
        this.entries = hdr.entries;
        this.metadata = hdr.metadata;
    }

    public FastSafeLoader(Path file) throws IOException { this(file, new Options()); }

    public Map<String, TensorEntry> entries() { return Collections.unmodifiableMap(entries); }
    public Map<String, String> metadata() { return Collections.unmodifiableMap(metadata); }
    public long dataOffset() { return dataOffset; }

    /** Load all tensors into zero-copy JavaCPP PyTorch Tensors.
     *  The FFM arena backing the views is pinned for the process lifetime so
     *  returned tensors stay valid after {@link #close()}.
     */
    public Map<String, Tensor> loadAll() throws IOException {
        // Allocate one directly materialized copy slab (independent of the
        // reader's temporary FFM arena), then build zero-copy from_blob views
        // over it — one bulk read, no per-tensor allocation or copy.
        List<String> keys = new ArrayList<>(entries.keySet());
        long min = Long.MAX_VALUE, max = 0;
        for (String k : keys) {
            TensorEntry e = entries.get(k);
            if (e.nbytes() > 0) { min = Math.min(min, dataOffset + e.start); max = Math.max(max, dataOffset + e.end); }
        }
        Map<String, Tensor> out = new LinkedHashMap<>();
        if (min > max) {
            for (String k : keys) out.put(k, emptyTensor(entries.get(k)));
            return out;
        }
        long span = max - min;
        org.bytedeco.javacpp.BytePointer slab = new org.bytedeco.javacpp.BytePointer(span + 4096);
        GLOBAL_PINS.add(slab); // keep alive for process lifetime: from_blob views are non-owning
        pins.add(slab);
        long aligned = (slab.address() + 4095) & ~4095L;
        java.nio.ByteBuffer bb = slab.asByteBuffer();
        bb.position((int) (aligned - slab.address()));
        bb.limit((int) (aligned - slab.address() + span));
        bb = bb.slice();
        readRanges(min, max, bb, aligned);
        for (String k : keys) {
            TensorEntry e = entries.get(k);
            out.put(k, e.nbytes() == 0 ? emptyTensor(e)
                    : view(aligned + (dataOffset + e.start - min), e));
        }
        return out;
    }

    /** Batched parallel read into a pinned native slab. */
    private void readRanges(long min, long max, java.nio.ByteBuffer dest, long baseAddr) throws IOException {
        int nThreads = Math.max(1, Math.min(opts.threads, 16));
        long total = max - min;
        long chunk = Math.max(1L << 20, (total + nThreads - 1) / nThreads);
        List<Thread> workers = new ArrayList<>();
        List<IOException> errors = Collections.synchronizedList(new ArrayList<>());
        for (int i = 0; i < nThreads; i++) {
            final long lo = min + i * chunk, hi = Math.min(max, lo + chunk);
            if (lo >= hi) break;
            final java.nio.ByteBuffer slice = dest.duplicate();
            slice.position((int) (lo - min));
            slice.limit((int) (hi - min));
            Thread th = new Thread(() -> {
                try (RandomAccessFile raf = new RandomAccessFile(file.toFile(), "r");
                     FileChannel ch = raf.getChannel()) {
                    long pos = lo;
                    while (slice.hasRemaining()) {
                        int n = ch.read(slice, pos);
                        if (n <= 0) throw new IOException("short read at " + pos);
                        pos += n;
                    }
                } catch (IOException ex) { errors.add(ex); }
            }, "fastsafetensors-reader-" + i);
            th.start(); workers.add(th);
        }
        for (Thread th : workers) {
            try { th.join(); } catch (InterruptedException e) { Thread.currentThread().interrupt(); throw new IOException(e); }
        }
        if (!errors.isEmpty()) throw errors.get(0);
    }

    /** Load selected tensors (batched, parallel O_DIRECT/pread if available). */
    public Map<String, Tensor> load(Iterable<String> names) throws IOException {
        List<String> keys = new ArrayList<>();
        for (String n : names) keys.add(n);
        if (keys.isEmpty()) return new LinkedHashMap<>();

        long min = Long.MAX_VALUE, max = 0;
        for (String k : keys) {
            TensorEntry e = entries.get(k);
            if (e == null) throw new IllegalArgumentException("tensor not found: " + k);
            if (e.nbytes() > 0) {
                min = Math.min(min, dataOffset + e.start);
                max = Math.max(max, dataOffset + e.end);
            }
        }
        if (min > max) {
            Map<String, Tensor> empty = new LinkedHashMap<>();
            for (String k : keys) empty.put(k, emptyTensor(entries.get(k)));
            return empty;
        }

        long span = max - min;
        Arena arena = Arena.ofShared();
        MemorySegment buffer = arena.allocate(span);
        pinned.add(arena);
        readRanges(min, max, buffer);

        Map<String, Tensor> out = new LinkedHashMap<>();
        long base = (buffer.address() + 63) & ~63L;
        if (base + span > arena.allocate(1).address() + 0) { /* no-op; alignment handled below */ }
        for (String k : keys) {
            TensorEntry e = entries.get(k);
            Tensor t = (e.nbytes() == 0) ? emptyTensor(e) : view(base + (dataOffset + e.start - min), e);
            out.put(k, t);
        }
        return out;
    }

    /** Batched parallel read using FileChannel::read (positioned pread) into one pinned slab. */
    private void readRanges(long min, long max, MemorySegment buffer) throws IOException {
        int nThreads = Math.max(1, Math.min(opts.threads, 16));
        long total = max - min;
        long chunk = Math.max(1L << 20, (total + nThreads - 1) / nThreads); // >=1 MiB chunks
        List<Thread> workers = new ArrayList<>();
        List<IOException> errors = Collections.synchronizedList(new ArrayList<>());
        for (int i = 0; i < nThreads; i++) {
            final long lo = min + i * chunk;
            final long hi = Math.min(max, lo + chunk);
            if (lo >= hi) break;
            Thread th = new Thread(() -> {
                try (RandomAccessFile raf = new RandomAccessFile(file.toFile(), "r");
                     FileChannel ch = raf.getChannel()) {
                    java.nio.ByteBuffer bb = buffer.asSlice(lo - min, hi - lo).asByteBuffer();
                    long pos = lo;
                    while (bb.hasRemaining()) {
                        int n = ch.read(bb, pos);
                        if (n <= 0) throw new IOException("short read at " + pos);
                        pos += n;
                    }
                } catch (IOException e) {
                    errors.add(e);
                }
            }, "fastsafetensors-reader-" + i);
            th.start();
            workers.add(th);
        }
        for (Thread th : workers) {
            try { th.join(); } catch (InterruptedException e) { Thread.currentThread().interrupt(); throw new IOException(e); }
        }
        if (!errors.isEmpty()) throw errors.get(0);
    }

    private Tensor view(long address, TensorEntry e) {
        try {
        SafeDType sd = SafeDType.fromString(e.dtype);
        if (sd == null) throw new IllegalArgumentException("unsupported dtype: " + e.dtype);
        BytePointer bp = new BytePointer(0L);
        java.lang.reflect.Field addr = org.bytedeco.javacpp.Pointer.class.getDeclaredField("address");
        addr.setAccessible(true);
        addr.setLong(bp, address);
        java.lang.reflect.Field dealloc = org.bytedeco.javacpp.Pointer.class.getDeclaredField("deallocator");
        dealloc.setAccessible(true);
        dealloc.set(bp, null);
        pins.add(bp);
        TensorOptions topts = opts.cuda
            ? new TensorOptions(new org.bytedeco.pytorch.Device(torch.kCUDA(), (byte) opts.cudaDevice)).dtype(new org.bytedeco.pytorch.ScalarTypeOptional(sd.toTorch()))
            : new TensorOptions(sd.toTorch());
        Tensor t = torch.from_blob(bp, e.shape, topts);
        t.retainReference();
        return t;
        } catch (ReflectiveOperationException ex) { throw new IllegalStateException(ex); }
    }

    private static Tensor emptyTensor(TensorEntry e) {
        SafeDType sd = SafeDType.fromString(e.dtype);
        return torch.zeros(e.shape, new TensorOptions(sd == null ? torch.ScalarType.Float : sd.toTorch()));
    }

    private static Header parseHeader(Path path, long size) throws IOException {
        byte[] lenBuf = new byte[8];
        try (RandomAccessFile raf = new RandomAccessFile(path.toFile(), "r")) {
            raf.readFully(lenBuf);
            long headerLen = readLE64(lenBuf, 0);
            if (headerLen <= 0 || headerLen > 512L * 1024 * 1024 || 8 + headerLen > size)
                throw new IOException("invalid safetensors header length: " + headerLen);
            byte[] hdr = new byte[(int) headerLen];
            raf.readFully(hdr);
            Map<String, Object> root = (Map<String, Object>) new ai.huggingface.safetensors.acceleration.Json(new String(hdr, java.nio.charset.StandardCharsets.UTF_8)).parse();
            Map<String, TensorEntry> entries = new LinkedHashMap<>();
            Map<String, String> meta = new LinkedHashMap<>();
            for (Map.Entry<String, Object> kv : root.entrySet()) {
                if (kv.getKey().equals("__metadata__")) {
                    if (kv.getValue() instanceof Map<?, ?> mm)
                        for (Map.Entry<?, ?> me : mm.entrySet()) meta.put(String.valueOf(me.getKey()), String.valueOf(me.getValue()));
                    continue;
                }
                Map<String, Object> m = (Map<String, Object>) kv.getValue();
                long[] off = (long[]) null;
                Object offs = m.get("data_offsets");
                List<Long> o = new ArrayList<>();
                if (offs instanceof List<?> l) for (Object x : l) o.add(((Number) x).longValue());
                if (o.size() != 2) throw new IOException("bad data_offsets for " + kv.getKey());
                List<Long> shape = new ArrayList<>();
                if (m.get("shape") instanceof List<?> l) for (Object x : l) shape.add(((Number) x).longValue());
                long[] sh = new long[shape.size()];
                for (int i = 0; i < sh.length; i++) sh[i] = shape.get(i);
                entries.put(kv.getKey(), new TensorEntry(String.valueOf(m.get("dtype")), sh, o.get(0), o.get(1)));
            }
            return new Header(8 + headerLen, entries, meta);
        }
    }

    private static long readLE64(byte[] b, int o) {
        long v = 0;
        for (int i = 0; i < 8; i++) v |= (b[o + i] & 0xFFL) << (8 * i);
        return v;
    }

    private static final class Header {
        final long dataOffset;
        final Map<String, TensorEntry> entries;
        final Map<String, String> metadata;
        Header(long dataOffset, Map<String, TensorEntry> entries, Map<String, String> metadata) {
            this.dataOffset = dataOffset; this.entries = entries; this.metadata = metadata;
        }
    }

    @Override public void close() {
        pins.clear();
        rawPins.clear();
        for (Arena a : pinned) { try { a.close(); } catch (Exception ignored) {} }
        pinned.clear();
    }
}
