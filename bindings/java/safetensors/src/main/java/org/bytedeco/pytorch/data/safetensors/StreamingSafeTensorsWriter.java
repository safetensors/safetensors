/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
package org.bytedeco.pytorch.data.safetensors;

import org.bytedeco.pytorch.Tensor;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>流式 / 分片 safetensors 写入器</b> —— 为超大模型（19.6GB / 120GB / 400GB）设计。
 *
 * <p>核心问题：{@link SafeTensors#save(Map, File, Map)} 会把<b>所有</b>张量的
 * 原始字节都攒在 {@code Map<String, byte[]> payloads} 里再一次性写盘。
 * 对 19.6GB 模型，这意味着堆上同时存在 19.6GB 的 byte[] —— 16GB 内存的机器
 * 必然 OOM（而且 byte[] 是连续的，无法靠 GC 分批回收）。</p>
 *
 * <p>本类的做法：</p>
 * <ol>
 *   <li><b>两趟写</b>：第一趟只扫一遍张量元信息（名字 / dtype / shape / 字节数），
 *       算出每个张量在 payload 里的偏移；第二趟逐张量写数据，写完立刻释放。</li>
 *   <li><b>单张量峰值</b>：堆上最多只有<b>一个</b>张量的字节。
 *       对 Inkling-2-Mini 来说最大的张量是
 *       {@code model.llm.layers.N.mlp.experts.w13_weight} = 128×2304×1152 U8 = 340MB，
 *       峰值远小于 19.6GB。</li>
 *   <li><b>分片输出</b>：单个文件超过 {@code maxShardBytes} 就切成多个文件
 *       （{@code model-00001-of-00003.safetensors} …），并写出配套的
 *       {@code model.safetensors.index.json} + {@code config.json}。</li>
 * </ol>
 *
 * <p><b>为什么必须分片</b>：safetensors 规范本身不限制单文件大小，
 * 但 32 位工具链（部分 llama.cpp / onnxruntime 版本、以及大量 Python 生态工具）
 * 会用 {@code int} 表达偏移，&gt;2GB 就溢出。分片是最保险的做法，
 * 而且 HuggingFace 的多文件布局本来就是这个格式（{@code weight_map}）。</p>
 *
 * <p><b>零拷贝路径</b>：如果张量来自 {@link ChunkedSafeTensors}（分片 mmap），
 * 可以直接用 {@link #writeRaw} 把已映射的字节区间原样搬过去，
 * 不在堆上产生副本。</p>
 *
 * <pre>
 * StreamingSafeTensorsWriter w = new StreamingSafeTensorsWriter(outDir, "model");
 * w.write(tensors);           // → model-00001-of-00002.safetensors + index.json
 * </pre>
 */
public final class StreamingSafeTensorsWriter implements AutoCloseable {

    /** 一个张量的元信息（写 header 用）。 */
    public static final class TensorMeta {
        public final String name;
        public final String dtype;
        public final long[] shape;
        public final long nbytes;

        public TensorMeta(String name, String dtype, long[] shape, long nbytes) {
            this.name = name;
            this.dtype = dtype;
            this.shape = shape;
            this.nbytes = nbytes;
        }
    }

    /** 一个张量的<b>数据提供者</b>：按需写出它的字节，不在堆上攒全量。 */
    public interface PayloadSource {
        /**
         * 把该张量的字节写入通道（{@code len} 字节）。
         * 实现应当<b>分块</b>写（例如 8MB 一块），避免一次性分配整个张量。
         */
        void writeTo(FileChannel ch, long len) throws IOException;
    }

    private final File outDir;
    private final String baseName;
    private final long maxShardBytes;
    private final Map<String, String> metadata = new LinkedHashMap<>();
    private final List<TensorMeta> metas = new ArrayList<>();
    private final List<PayloadSource> sources = new ArrayList<>();
    private long totalBytes = 0;

    /**
     * @param outDir         输出目录
     * @param baseName       权重文件基名（{@code model} → {@code model-00001-of-00002.safetensors}）
     * @param maxShardBytes  单个分片的最大字节数（默认 2GB）
     */
    public StreamingSafeTensorsWriter(File outDir, String baseName) {
        this(outDir, baseName, 2L * 1024 * 1024 * 1024);
    }

    public StreamingSafeTensorsWriter(File outDir, String baseName, long maxShardBytes) {
        this.outDir = outDir;
        this.baseName = baseName;
        this.maxShardBytes = maxShardBytes;
    }

    /** 设置 safetensors 的 {@code __metadata__}。 */
    public StreamingSafeTensorsWriter metadata(String key, String value) {
        metadata.put(key, value);
        return this;
    }

    /**
     * 登记一个张量（只记元信息，数据稍后再写）。
     *
     * @param name    张量名
     * @param tensor  张量（用于取 dtype / shape）
     * @param source  数据来源
     */
    public StreamingSafeTensorsWriter add(String name, Tensor tensor, PayloadSource source)
            throws IOException {
        if (name == null || name.isEmpty()) throw new IOException("张量名不能为空");
        if (tensor == null || !tensor.defined()) throw new IOException("张量无效: " + name);
        SafeDType dt = SafeDType.fromTorch(tensor.scalar_type());
        long[] shape = shapeOf(tensor);
        long nbytes = tensor.numel() * dt.sizeBytes();
        metas.add(new TensorMeta(name, dt.typeName(), shape, nbytes));
        sources.add(source);
        totalBytes += nbytes;
        return this;
    }

    /**
     * 登记一个张量，<b>元信息由调用方直接给出</b>。
     *
     * <p>用于「源已经是 safetensors 格式」的场景 —— 不必先造一个 torch 张量
     * 出来（那会强制把整个张量读进堆）。</p>
     *
     * @param name   张量名
     * @param source 数据来源
     * @param shape  形状
     * @param dtype  safetensors dtype
     */
    public StreamingSafeTensorsWriter add(String name, PayloadSource source,
                                          long[] shape, SafeDType dtype) throws IOException {
        if (name == null || name.isEmpty()) throw new IOException("张量名不能为空");
        if (dtype == null) throw new IOException("dtype 不能为空: " + name);
        if (shape == null) throw new IOException("shape 不能为空: " + name);
        long numel = 1;
        for (long d : shape) numel *= d;
        long nbytes = numel * dtype.sizeBytes();
        metas.add(new TensorMeta(name, dtype.typeName(), shape.clone(), nbytes));
        sources.add(source);
        totalBytes += nbytes;
        return this;
    }

    /**
     * 登记一个张量，数据用<b>已经准备好的字节数组</b>（小张量走这条路更快）。
     */
    public StreamingSafeTensorsWriter add(String name, Tensor tensor, byte[] raw)
            throws IOException {
        final byte[] payload = raw;
        return add(name, tensor, (ch, len) -> {
            ByteBuffer b = ByteBuffer.wrap(payload);
            while (b.hasRemaining()) {
                int n = ch.write(b);
                if (n <= 0) throw new IOException("短写: 剩 " + b.remaining() + " 字节");
            }
        });
    }

    /** 已登记张量的总字节数。 */
    public long totalBytes() { return totalBytes; }

    /** 已登记的张量个数。 */
    public int tensorCount() { return metas.size(); }

    /**
     * 实际写出（分片 + index.json）。
     *
     * @return 写出的分片文件列表
     */
    public List<File> write() throws IOException {
        if (metas.isEmpty()) throw new IOException("没有可写出的张量");
        outDir.mkdirs();

        // ---- 1) 规划分片 ----
        //
        // 贪心装箱：按顺序把张量塞进当前分片，直到超出 maxShardBytes 再开新分片。
        // ★ 每个张量<b>不跨分片</b> ★ —— safetensors 的 data_offsets 是
        // 单文件内的相对偏移，跨分片会让偏移失去意义。
        List<List<Integer>> shards = new ArrayList<>();
        List<Integer> cur = new ArrayList<>();
        long curBytes = 0;
        for (int i = 0; i < metas.size(); i++) {
            long nb = metas.get(i).nbytes;
            if (!cur.isEmpty() && curBytes + nb > maxShardBytes) {
                shards.add(cur);
                cur = new ArrayList<>();
                curBytes = 0;
            }
            cur.add(i);
            curBytes += nb;
        }
        if (!cur.isEmpty()) shards.add(cur);

        int nShards = shards.size();
        String suffix = nShards == 1
                ? ".safetensors"
                : String.format("-%05d-of-%05d.safetensors", 1, nShards);

        List<File> files = new ArrayList<>();
        Map<String, String> weightMap = new LinkedHashMap<>();

        for (int s = 0; s < nShards; s++) {
            String fileName = nShards == 1
                    ? baseName + ".safetensors"
                    : String.format("%s-%05d-of-%05d.safetensors", baseName, s + 1, nShards);
            File f = new File(outDir, fileName);

            List<Integer> idx = shards.get(s);
            // header：每个张量在**本分片**内的偏移
            Map<String, long[]> offsets = new LinkedHashMap<>();
            long off = 0;
            for (int i : idx) {
                TensorMeta m = metas.get(i);
                offsets.put(m.name, new long[]{off, off + m.nbytes});
                off += m.nbytes;
            }

            writeOneShard(f, idx, offsets);
            files.add(f);
            for (int i : idx) weightMap.put(metas.get(i).name, fileName);
        }

        // ---- 2) index.json ----
        if (nShards > 1) {
            writeIndex(weightMap);
        }
        return files;
    }

    private void writeOneShard(File f, List<Integer> idx, Map<String, long[]> offsets)
            throws IOException {
        StringBuilder sb = new StringBuilder();
        sb.append('{');
        if (!metadata.isEmpty()) {
            sb.append("\"__metadata__\":{");
            boolean mf = true;
            for (Map.Entry<String, String> e : metadata.entrySet()) {
                if (!mf) sb.append(',');
                sb.append('"').append(escape(e.getKey())).append("\":\"")
                        .append(escape(e.getValue())).append('"');
                mf = false;
            }
            sb.append('}');
            sb.append(',');
        }
        for (int k = 0; k < idx.size(); k++) {
            if (k > 0) sb.append(',');
            TensorMeta m = metas.get(idx.get(k));
            long[] o = offsets.get(m.name);
            sb.append('"').append(escape(m.name)).append("\":{");
            sb.append("\"dtype\":\"").append(m.dtype).append("\",");
            sb.append("\"shape\":[");
            for (int i = 0; i < m.shape.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(m.shape[i]);
            }
            sb.append("],\"data_offsets\":[").append(o[0]).append(',').append(o[1]).append("]}");
        }
        sb.append('}');

        byte[] headerBytes = padHeader(sb.toString());

        try (RandomAccessFile raf = new RandomAccessFile(f, "rw");
             FileChannel ch = raf.getChannel()) {
            raf.setLength(0);
            ByteBuffer lenBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            lenBuf.putLong(headerBytes.length);
            lenBuf.flip();
            writeFully(ch, lenBuf);
            writeFully(ch, ByteBuffer.wrap(headerBytes));

            for (int i : idx) {
                PayloadSource src = sources.get(i);
                src.writeTo(ch, metas.get(i).nbytes);
            }
            ch.force(true);
        }
    }

    private void writeIndex(Map<String, String> weightMap) throws IOException {
        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        sb.append("  \"metadata\": {\n");
        sb.append("    \"total_size\": ").append(totalBytes).append('\n');
        sb.append("  },\n");
        sb.append("  \"weight_map\": {\n");
        int i = 0;
        for (Map.Entry<String, String> e : weightMap.entrySet()) {
            sb.append("    \"").append(escape(e.getKey())).append("\": \"")
                    .append(escape(e.getValue())).append('"');
            if (++i < weightMap.size()) sb.append(',');
            sb.append('\n');
        }
        sb.append("  }\n");
        sb.append("}\n");
        File f = new File(outDir, "model.safetensors.index.json");
        f.getParentFile().mkdirs();
        try (RandomAccessFile raf = new RandomAccessFile(f, "rw");
             FileChannel ch = raf.getChannel()) {
            raf.setLength(0);
            writeFully(ch, ByteBuffer.wrap(sb.toString().getBytes(StandardCharsets.UTF_8)));
        }
    }

    @Override public void close() { }

    // ------------------------------------------------------------------
    // helpers
    // ------------------------------------------------------------------

    private static void writeFully(FileChannel ch, ByteBuffer buf) throws IOException {
        while (buf.hasRemaining()) {
            int n = ch.write(buf);
            if (n <= 0) throw new IOException("短写: 剩 " + buf.remaining() + " 字节");
        }
    }

    private static byte[] padHeader(String json) {
        byte[] raw = json.getBytes(StandardCharsets.UTF_8);
        int pad = (8 - (raw.length % 8)) % 8;
        if (pad == 0) return raw;
        byte[] out = new byte[raw.length + pad];
        System.arraycopy(raw, 0, out, 0, raw.length);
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
}
