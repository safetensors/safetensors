/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10|  10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.data.safetensors;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

import java.io.IOException;

/**
 * ★ NVFP4 反量化 ★ —— 对齐 llama.cpp 的 {@code conversion/inkling2.py}。
 *
 * <p><b>为什么必须有这个</b>：{@code Inkling-2-Mini} 的 MoE 专家权重是
 * NVFP4 量化的：</p>
 * <table border="1">
 *   <caption>Inkling-2-Mini 的专家权重布局</caption>
 *   <tr><th>张量</th><th>形状</th><th>dtype</th><th>含义</th></tr>
 *   <tr><td>{@code w13_weight}</td><td>{@code [128, 2304, 1152]}</td><td>U8</td>
 *       <td>gate+up 投影，4bit 打包（每字节 2 个值）</td></tr>
 *   <tr><td>{@code w13_weight_scale}</td><td>{@code [128, 2304, 144]}</td><td>F8_E4M3</td>
 *       <td>每 16 个元素的 block scale</td></tr>
 *   <tr><td>{@code w13_weight_amax}</td><td>{@code [128]}</td><td>F32</td>
 *       <td>每个专家的绝对值上界</td></tr>
 *   <tr><td>{@code w13_weight_outer_scale_denominator}</td><td>{@code [1]}</td><td>F32</td>
 *       <td>外层缩放的分母</td></tr>
 * </table>
 *
 * <p>反量化公式（{@code _dequant_expert_chunk}）：</p>
 * <pre>
 *   1. 拆包：value[2i]   = E2M1[packed &amp; 0x0F]
 *              value[2i+1] = E2M1[packed &gt;&gt; 4]
 *   2. block scale：values.reshape(rows, cols/16, 16) *= E4M3[scale]
 *   3. 外层缩放：values *= amax[expert] / outer_scale_denominator
 * </pre>
 *
 * <p><b>E2M1 表</b>（4bit 浮点，1 位符号 + 2 位指数 + 1 位尾数）：</p>
 * <pre>
 *   {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6}
 * </pre>
 *
 * <p><b>E4M3 表</b>（8bit 浮点，1 位符号 + 4 位指数 + 3 位尾数）按
 * IEEE-754-like 规则计算，见 {@link #e4m3Table()}。</p>
 */
public final class NvFp4 {

    private NvFp4() { }

    /**
     * E2M1 查表：4bit 码 → 浮点值。
     *
     * <p>与 llama.cpp 的 {@code _E2M1} 完全一致：</p>
     * <pre>
     * _E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6,
     *                   -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
     * </pre>
     */
    private static final float[] E2M1 = {
            0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f,
            -0f, -0.5f, -1f, -1.5f, -2f, -3f, -4f, -6f
    };

    /**
     * E4M3 查表：8bit 码 → 浮点值（256 项）。
     *
     * <p>与 llama.cpp 的 {@code _e4m3_table()} 完全一致：</p>
     * <pre>
     * exponent = (codes &amp; 0x7F) &gt;&gt; 3
     * mantissa = codes &amp; 7
     * value = (exponent == 0) ? ldexp(mantissa, -9)
     *                         : ldexp(1 + mantissa/8, exponent - 7)
     * value = sign ? -value : value
     * value[(codes &amp; 0x7F) == 0x7F] = NaN      // E4M3FN 的 NaN 编码
     * </pre>
     */
    private static float[] e4m3Table() {
        float[] t = new float[256];
        for (int c = 0; c < 256; c++) {
            int exp = (c & 0x7F) >> 3;
            int mant = c & 7;
            float v;
            if (exp == 0) {
                // 次正规数：mantissa × 2^-9
                v = (float) (mant * Math.pow(2, -9));
            } else {
                // 正规数：(1 + mantissa/8) × 2^(exp-7)
                v = (float) ((1.0 + mant / 8.0) * Math.pow(2, exp - 7));
            }
            if ((c & 0x80) != 0) v = -v;
            if ((c & 0x7F) == 0x7F) v = Float.NaN;
            t[c] = v;
        }
        return t;
    }

    /** E4M3 查表（惰性初始化，线程安全）。 */
    private static volatile float[] E4M3;

    /** 拿到 E4M3 查表。 */
    public static float[] e4m3() {
        float[] t = E4M3;
        if (t == null) {
            synchronized (NvFp4.class) {
                t = E4M3;
                if (t == null) {
                    t = e4m3Table();
                    E4M3 = t;
                }
            }
        }
        return t;
    }

    /**
     * 反量化 NVFP4 专家权重。
     *
     * @param packed     U8 打包权重，形状 {@code [experts, rows, cols/2]}
     * @param scaleBytes F8_E4M3 block scale，形状 {@code [experts, rows, cols/16]}
     * @param amax       F32 每专家上界，形状 {@code [experts]}（可为 null）
     * @param denominator F32 外层分母，形状 {@code [1]}（可为 null）
     * @param outDtype   输出 dtype（{@code Float} / {@code Half} / {@code BFloat16}）
     * @return 反量化后的权重，形状 {@code [experts, rows, cols]}
     */
    /**
     * 反量化 NVFP4 专家权重（从<b>原始字节</b>）。
     *
     * <p><b>为什么用原始字节而不是 torch 张量</b>：<br>
     * {@code F8_E4M3} 在 PyTorch 里是 {@code float8_e4m3fn}，Java 侧没有
     * 对应的 scalar type 支持；而 {@code data_ptr<uint8_t>()} 会被 libtorch
     * 的 dtype 检查拒绝（"expected scalar type Byte but found
     * Float8_e4m3fn"）。<br>
     * 最干净的办法是<b>直接用 safetensors 文件里的原始字节</b> ——
     * {@link ChunkedSafeTensors#readRawBytes(String)} 给出的是逐位精确的
     * 文件字节，正好就是我们要查表的编码。</p>
     *
     * @param packedBytes U8 打包权重，形状 {@code [experts, rows, cols/2]}（行主序）
     * @param scaleBytes F8_E4M3 原始编码，形状 {@code [experts, srows, scols]}（行主序）
     * @param experts    专家数
     * @param rows       逻辑行数（w13 是 2×inter，w2 是 hidden）
     * @param cols       逻辑列数
     * @param scaleRows  scale 的行数
     * @param scaleCols  scale 的列数
     * @param amax       每个专家的绝对值上界（可为 null）
     * @param denominator 外层缩放分母（可为 null）
     * @param outDtype   输出 dtype
     * @return 反量化结果，形状 {@code [experts, rows, cols]}
     */
    public static Tensor dequantizeBytes(byte[] packedBytes, byte[] scaleBytes,
                                         int experts, int rows, int cols,
                                         int scaleRows, int scaleCols,
                                         float[] amax, float denominator,
                                         org.bytedeco.pytorch.global.torch.ScalarType outDtype) {
        if (scaleCols <= 0 || cols % scaleCols != 0) {
            throw new IllegalArgumentException("scale 列数 " + scaleCols + " 必须整除逻辑列数 " + cols);
        }
        long blockCols = cols / scaleCols;
        if (blockCols != 16) {
            throw new IllegalArgumentException("NVFP4 的 block 宽度必须是 16，实际 " + blockCols);
        }
        float[] e4m3 = e4m3();

        int packedStride = cols / 2;      // 每行多少个打包字节
        int scaleStride = scaleCols;      // 每行多少个 scale
        int expertPackedSize = rows * packedStride;
        int expertScaleSize = rows * scaleStride;

        // 逐专家算，峰值内存 = 1 个专家的 fp32 值
        float[][] out = new float[experts][];
        for (int e = 0; e < experts; e++) {
            int pBase = e * expertPackedSize;
            int sBase = e * expertScaleSize;
            float[] values = new float[rows * cols];
            for (int r = 0; r < rows; r++) {
                int packedRowBase = pBase + r * packedStride;
                int scaleRowBase = sBase + r * scaleStride;
                int outRowBase = r * cols;
                for (int c = 0; c < cols; c += 2) {
                    int b = packedBytes[packedRowBase + (c / 2)] & 0xFF;
                    values[outRowBase + c] = E2M1[b & 0x0F];
                    values[outRowBase + c + 1] = E2M1[(b >> 4) & 0x0F];
                }
                for (int c = 0; c < cols; c += 16) {
                    float sc = e4m3[scaleBytes[scaleRowBase + c / 16] & 0xFF];
                    if (Float.isNaN(sc)) {
                        throw new IllegalStateException("NVFP4 scale 出现 NaN (E4M3FN)，专家 " + e);
                    }
                    for (int k = 0; k < 16; k++) {
                        values[outRowBase + c + k] *= sc;
                    }
                }
            }
            if (amax != null) {
                float outer = amax[e] / denominator;
                for (int i = 0; i < values.length; i++) {
                    values[i] *= outer;
                }
            }
            out[e] = values;
        }

        Tensor result = torch.zeros(new long[]{experts, rows, cols},
                new org.bytedeco.pytorch.TensorOptions(
                        org.bytedeco.pytorch.global.torch.ScalarType.Float));
        for (int e = 0; e < experts; e++) {
            Tensor t = torch.from_blob(
                    new org.bytedeco.javacpp.FloatPointer(out[e]),
                    new long[]{rows, cols},
                    new long[]{cols, 1},
                    null,
                    new org.bytedeco.pytorch.TensorOptions(
                            org.bytedeco.pytorch.global.torch.ScalarType.Float),
                    new org.bytedeco.pytorch.DeviceOptional());
            result.select(0, e).copy_(t);
        }
        if (outDtype != null && outDtype.intern()
                != org.bytedeco.pytorch.global.torch.ScalarType.Float.intern()) {
            return result.to(outDtype);
        }
        return result;
    }

    public static Tensor dequantize(Tensor packed, Tensor scaleBytes, Tensor amax,
                                    Tensor denominator,
                                    org.bytedeco.pytorch.global.torch.ScalarType outDtype) {
        long[] ps = packed.sizes().vec().get();
        // 支持 2 维 [rows, cols/2]（单个专家）和 3 维 [experts, rows, cols/2]。
        long experts = 1;
        long rows;
        long packedCols;
        if (ps.length == 2) {
            rows = ps[0];
            packedCols = ps[1];
        } else if (ps.length == 3) {
            experts = ps[0];
            rows = ps[1];
            packedCols = ps[2];
        } else {
            throw new IllegalArgumentException("packed 必须是 2 维 [rows, cols/2] 或 "
                    + "3 维 [experts, rows, cols/2]，实际 " + ps.length);
        }
        long cols = packedCols * 2;

        float[] e4m3 = e4m3();

        // scale 张量：[experts, srows, scols] 或 [srows, scols]
        long[] ss = scaleBytes.sizes().vec().get();
        int scaleRows;
        int scaleCols;
        if (ss.length == 2) {
            scaleRows = (int) ss[0];
            scaleCols = (int) ss[1];
        } else if (ss.length == 3) {
            scaleRows = (int) ss[1];
            scaleCols = (int) ss[2];
        } else {
            throw new IllegalArgumentException("scale 必须是 2 维或 3 维，实际 " + ss.length);
        }
        long blockCols = cols / scaleCols;
        if (blockCols != 16) {
            throw new IllegalArgumentException("NVFP4 的 block 宽度必须是 16，实际 " + blockCols);
        }

        // 每个专家的 amax / denominator
        float[] amaxArr = null;
        if (amax != null && amax.defined() && !amax.isNull() && amax.numel() > 0) {
            amaxArr = new float[(int) experts];
            for (long e = 0; e < experts; e++) {
                // amax 可能是 [experts] 或已经是 0 维的标量
                amaxArr[(int) e] = (amax.dim() == 0)
                        ? amax.item().toFloat()
                        : amax.select(0, e).item().toFloat();
            }
        }
        float denom = 1f;
        if (denominator != null && denominator.defined() && !denominator.isNull()
                && denominator.numel() > 0) {
            denom = (denominator.dim() == 0)
                    ? denominator.item().toFloat()
                    : denominator.select(0, 0).item().toFloat();
        }

        // ★ 逐专家反量化，峰值内存 = 1 个专家的 fp32 值 ★
        //
        // 完整展开的 fp32 是 128 × 2304 × 2304 × 4 = 2.7GB —— 在 16GB 机器上
        // 一次算完没问题，但如果是 120GB 模型就会爆。逐专家算，峰值只有
        // 2304 × 2304 × 4 = 21MB。
        float[][] out = new float[(int) experts][];
        for (long e = 0; e < experts; e++) {
            Tensor p = experts > 1 ? packed.select(0, e) : packed;
            Tensor s = experts > 1 ? scaleBytes.select(0, e) : scaleBytes;
            out[(int) e] = dequantizeExpert(p, s, (int) rows, (int) cols,
                    scaleRows, scaleCols, e4m3,
                    amaxArr == null ? 0f : amaxArr[(int) e], denom, amaxArr != null);
        }

        // 拼成 [experts, rows, cols] 的 fp32 张量
        Tensor result = torch.zeros(new long[]{experts, rows, cols},
                new org.bytedeco.pytorch.TensorOptions(
                        org.bytedeco.pytorch.global.torch.ScalarType.Float));
        for (long e = 0; e < experts; e++) {
            float[] row = out[(int) e];
            Tensor t = torch.from_blob(
                    new org.bytedeco.javacpp.FloatPointer(row),
                    new long[]{rows, cols},
                    new long[]{cols, 1},
                    null,
                    new org.bytedeco.pytorch.TensorOptions(
                            org.bytedeco.pytorch.global.torch.ScalarType.Float),
                    new org.bytedeco.pytorch.DeviceOptional());
            result.select(0, e).copy_(t);
        }
        if (experts == 1) {
            result = result.select(0, 0);
        }
        if (outDtype != null && outDtype.intern()
                != org.bytedeco.pytorch.global.torch.ScalarType.Float.intern()) {
            return result.to(outDtype);
        }
        return result;
    }

    /**
     * 反量化单个专家。
     *
     * <p>严格对齐 llama.cpp 的 {@code _dequant_expert_chunk}：</p>
     * <ul>
     *   <li>拆包：偶数位取低 4bit，奇数位取高 4bit</li>
     *   <li>block scale：每 16 个连续元素共享一个 scale</li>
     *   <li>外层：{@code × amax / denominator}</li>
     * </ul>
     */
    private static float[] dequantizeExpert(Tensor packed, Tensor scaleBytes,
                                            int rows, int cols, int scaleRows, int scaleCols,
                                            float[] e4m3, float amax, float denom,
                                            boolean hasAmax) {
        // 取出该专家的打包数据（U8 字节）
        byte[] packedBytes = bytesOf(packed);
        // 取出该专家的 scale（U8 字节，F8_E4M3 的原始编码）
        byte[] scaleBytesRaw = bytesOf(scaleBytes);

        float[] values = new float[rows * cols];
        int packedStride = cols / 2;      // 每行多少个打包字节
        int scaleStride = scaleCols;      // 每行多少个 scale

        for (int r = 0; r < rows; r++) {
            int packedRowBase = r * packedStride;
            int scaleRowBase = r * scaleStride;
            int outRowBase = r * cols;
            for (int c = 0; c < cols; c += 2) {
                int packedIdx = packedRowBase + (c / 2);
                int b = packedBytes[packedIdx] & 0xFF;
                values[outRowBase + c] = E2M1[b & 0x0F];
                values[outRowBase + c + 1] = E2M1[(b >> 4) & 0x0F];
            }
            // block scale：每 16 个元素一个
            for (int c = 0; c < cols; c += 16) {
                float sc = e4m3[scaleBytesRaw[scaleRowBase + c / 16] & 0xFF];
                if (Float.isNaN(sc)) {
                    throw new IllegalStateException("NVFP4 scale 出现 NaN (E4M3FN)");
                }
                for (int k = 0; k < 16; k++) {
                    values[outRowBase + c + k] *= sc;
                }
            }
        }
        if (hasAmax) {
            float outer = amax / denom;
            for (int i = 0; i < values.length; i++) {
                values[i] *= outer;
            }
        }
        return values;
    }

    /**
     * 把张量的原始字节取出来（U8 / F8_E4M3 都按单字节处理）。
     *
     * <p><b>为什么必须逐字节读</b>：{@code F8_E4M3} 在 PyTorch 里是
     * {@code float8_e4m3fn}，Java 侧没有对应的 scalar type 支持，
     * {@code to(float32)} 会做<b>数值</b>转换（把 E4M3 的值变成 fp32），
     * 而我们要的是<b>原始编码字节</b>（要自己查 E4M3 表）。
     * 所以走 {@code data_ptr()} 拿原始字节。</p>
     */
    static byte[] bytesOf(Tensor t) {
        Tensor c = t.contiguous();
        // ★ 必须拿到**原始字节**，不能用 data_ptr_byte() ★
        //
        // data_ptr_byte() 对应 data_ptr<uint8_t>()，libtorch 会检查 dtype ——
        // 对 F8_E4M3 张量直接抛 "expected scalar type Byte but found
        // Float8_e4m3fn"。
        //
        // 解决办法：先 view 成 uint8（1 字节宽，字节数不变），
        // 再用 data_ptr_byte() 取字节。这样对 U8 和 F8_E4M3 都成立。
        Tensor asByte = c.view(org.bytedeco.pytorch.global.torch.ScalarType.Byte);
        org.bytedeco.javacpp.BytePointer bp = asByte.data_ptr_byte();
        java.nio.ByteBuffer bb = (java.nio.ByteBuffer) bp.asBuffer();
        byte[] out = new byte[bb.remaining()];
        bb.get(out);
        return out;
    }

    /**
     * 判断某个张量是不是 NVFP4 打包的专家权重。
     *
     * <p>命名规则：{@code *.w13_weight} / {@code *.w2_weight}。</p>
     */
    public static boolean isPackedExpertWeight(String name) {
        return name.endsWith(".w13_weight") || name.endsWith(".w2_weight");
    }
}
