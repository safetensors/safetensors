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

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>普通（非分片）safetensors 文件的流式读取器</b>。
 *
 * <p>{@link ChunkedSafeTensors} 只认 {@code <logical>.NNN.part} 布局；
 * 本类认单个 {@code .safetensors} 文件（包括 HuggingFace 那种
 * {@code model-00001-of-00010.safetensors} 的多分片布局里的<b>单个</b>分片）。</p>
 *
 * <p>与 {@link SafeTensors#loadAsTensors} 的区别：本类<b>不把张量读进内存</b>，
 * 只解析 header，需要哪个张量的字节再 seek 过去读 —— 回读验证 19.5GB 的
 * 产物时，这是唯一可行的做法。</p>
 *
 * <pre>
 * PlainSafeTensors st = new PlainSafeTensors(new File("model-00001-of-00002.safetensors"));
 * byte[] raw = st.readRawBytes("model.embed.weight");
 * </pre>
 */
public final class PlainSafeTensors {

    /** 一个张量的元信息。 */
    public static final class TensorInfo {
        public final String name;
        public final String dtype;
        public final long[] shape;
        public final long startOffset;
        public final long endOffset;

        public TensorInfo(String name, String dtype, long[] shape, long startOffset, long endOffset) {
            this.name = name;
            this.dtype = dtype;
            this.shape = shape;
            this.startOffset = startOffset;
            this.endOffset = endOffset;
        }

        public long numel() {
            long n = 1;
            for (long d : shape) n *= d;
            return n;
        }

        public long nbytes() { return endOffset - startOffset; }

        @Override public String toString() {
            return "TensorInfo{" + name + ", " + dtype + ", shape="
                    + java.util.Arrays.toString(shape) + "}";
        }
    }

    private final Path file;
    private final Map<String, TensorInfo> header = new LinkedHashMap<>();
    private final Map<String, String> metadata = new LinkedHashMap<>();
    private final long headerLen;
    private final long dataStart;

    public PlainSafeTensors(Path file) throws IOException {
        this.file = file;
        byte[] lenBuf = new byte[8];
        try (RandomAccessFile raf = new RandomAccessFile(file.toFile(), "r")) {
            raf.readFully(lenBuf);
            this.headerLen = ByteBuffer.wrap(lenBuf).order(ByteOrder.LITTLE_ENDIAN).getLong();
            if (headerLen <= 0 || headerLen > 100 * 1024 * 1024) {
                throw new IOException("safetensors header 长度异常: " + headerLen);
            }
            byte[] hb = new byte[(int) headerLen];
            raf.readFully(hb);
            parse(new String(hb, StandardCharsets.UTF_8));
        }
        this.dataStart = 8L + headerLen;
    }

    /** 全部张量的元信息。 */
    public Map<String, TensorInfo> header() { return header; }

    /** {@code __metadata__}。 */
    public Map<String, String> metadata() { return metadata; }

    /** 全部张量名。 */
    public List<String> tensorNames() { return new ArrayList<>(header.keySet()); }

    /** 某个张量是否存在。 */
    public boolean contains(String name) { return header.containsKey(name); }

    /**
     * 读取某个张量的原始字节。
     *
     * <p>返回完整张量的字节 —— 单个张量可能很大（Inkling 的
     * {@code w13_weight} = 340MB），所以调用方要清楚峰值。</p>
     */
    public byte[] readRawBytes(String name) throws IOException {
        TensorInfo info = header.get(name);
        if (info == null) throw new IOException("没有这个张量: " + name);
        byte[] out = new byte[(int) info.nbytes()];
        try (RandomAccessFile raf = new RandomAccessFile(file.toFile(), "r")) {
            raf.seek(dataStart + info.startOffset);
            int got = 0;
            while (got < out.length) {
                int r = raf.read(out, got, out.length - got);
                if (r < 0) {
                    throw new IOException("读 " + name + " 时提前结束（"
                            + got + "/" + out.length + "）");
                }
                got += r;
            }
        }
        return out;
    }

    /**
     * 把某个张量的原始字节流式拷到通道（<b>不</b>在堆上攒完整张量）。
     *
     * @param name 张量名
     * @param ch   目标通道
     * @param len  字节数（必须等于 {@code nbytes()}）
     */
    public void copyRawBytesTo(String name, java.nio.channels.FileChannel ch, long len)
            throws IOException {
        TensorInfo info = header.get(name);
        if (info == null) throw new IOException("没有这个张量: " + name);
        if (len != info.nbytes()) {
            throw new IOException("拷贝长度不一致: " + name
                    + " 期望 " + info.nbytes() + " 实际 " + len);
        }
        byte[] buf = new byte[8 * 1024 * 1024];
        try (RandomAccessFile raf = new RandomAccessFile(file.toFile(), "r")) {
            raf.seek(dataStart + info.startOffset);
            long done = 0;
            while (done < len) {
                int n = (int) Math.min(buf.length, len - done);
                int got = 0;
                while (got < n) {
                    int r = raf.read(buf, got, n - got);
                    if (r < 0) throw new IOException("读 " + name + " 提前结束");
                    got += r;
                }
                ByteBuffer bb = ByteBuffer.wrap(buf, 0, n);
                while (bb.hasRemaining()) {
                    int w = ch.write(bb);
                    if (w <= 0) throw new IOException("短写: " + name);
                }
                done += n;
            }
        }
    }

    /**
     * 与另一个张量源做<b>流式</b>逐字节比较，返回最大不同字节的差值。
     *
     * <p><b>为什么必须流式</b>：Inkling-2-Mini 的
     * {@code mlp.experts.w13_weight} = 128×2304×1152 U8 = <b>340MB</b>；
     * 400GB 模型里的单个张量可能是 <b>几个 GB</b>。
     * 如果用 {@link #readRawBytes} 把两边都读进堆，
     * 光是「源 + 回读」两份就要 2×张量大小，堆必然爆。</p>
     *
     * <p>本方法两边都按 8MB 分块读，峰值堆内存 = 2×8MB，与张量大小无关。</p>
     *
     * @param other 另一个来源（本类的实例，或 {@code ChunkedSafeTensors}）
     * @param name  张量名
     * @return 最大字节差（0 = 完全一致）
     */
    public long compareBytesStreaming(ChunkedSafeTensors other, String name) throws IOException {
        TensorInfo info = header.get(name);
        if (info == null) throw new IOException("没有这个张量: " + name);
        ChunkedSafeTensors.TensorInfo oInfo = other.header().get(name);
        if (oInfo == null) throw new IOException("对方没有这个张量: " + name);
        long len = info.nbytes();
        if (len != oInfo.nbytes()) {
            throw new IOException("字节数不一致: " + name
                    + " 本地=" + len + " 对方=" + oInfo.nbytes());
        }
        byte[] bufA = new byte[8 * 1024 * 1024];
        byte[] bufB = new byte[8 * 1024 * 1024];
        long maxDiff = 0;
        long done = 0;
        try (RandomAccessFile raf = new RandomAccessFile(file.toFile(), "r")) {
            raf.seek(dataStart + info.startOffset);
            while (done < len) {
                int n = (int) Math.min(bufA.length, len - done);
                int got = 0;
                while (got < n) {
                    int r = raf.read(bufA, got, n - got);
                    if (r < 0) throw new IOException("读 " + name + " 时提前结束");
                    got += r;
                }
                other.readRawBytes(name, done, n, bufB);
                for (int i = 0; i < n; i++) {
                    int d = Math.abs((bufA[i] & 0xFF) - (bufB[i] & 0xFF));
                    if (d > maxDiff) maxDiff = d;
                }
                done += n;
            }
        }
        return maxDiff;
    }

    // ------------------------------------------------------------------
    // header 解析（不依赖 Jackson）
    // ------------------------------------------------------------------

    private void parse(String json) {
        java.util.regex.Matcher m = java.util.regex.Pattern.compile(
                "\"([^\"]+)\"\\s*:\\s*\\{([^}]*)\\}").matcher(json);
        while (m.find()) {
            String key = m.group(1);
            String body = m.group(2);
            if ("__metadata__".equals(key)) {
                java.util.regex.Matcher mm = java.util.regex.Pattern.compile(
                        "\"([^\"]+)\"\\s*:\\s*\"([^\"]*)\"").matcher(body);
                while (mm.find()) metadata.put(mm.group(1), mm.group(2));
                continue;
            }
            String dtype = extractString(body, "dtype");
            long[] shape = extractLongArray(body, "shape");
            long[] offs = extractLongArray(body, "data_offsets");
            if (dtype == null || shape == null || offs == null || offs.length < 2) continue;
            header.put(key, new TensorInfo(key, dtype, shape, offs[0], offs[1]));
        }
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
}
