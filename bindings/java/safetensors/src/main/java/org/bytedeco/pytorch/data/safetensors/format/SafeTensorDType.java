package org.bytedeco.pytorch.data.safetensors.format;

import org.bytedeco.pytorch.global.torch.ScalarType;

import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;

/**
 * safetensors 官方 dtype 枚举 —— 严格对齐 Rust {@code safetensors::Dtype}。
 *
 * <p>官方定义（{@code safetensors/src/tensor.rs}）：</p>
 * <pre>
 *   BOOL, F4, F6_E2M3, F6_E3M2, U8, I8,
 *   F8_E5M2, F8_E4M3, F8_E8M0, F8_E4M3FNUZ, F8_E5M2FNUZ,
 *   I16, U16, F16, BF16, I32, U32, F32, C64, F64, I64, U64
 * </pre>
 *
 * <p><b>与本项目原有 {@code SafeDType} 的关系</b>：
 * 本类是「官方规范」版本，只包含 safetensors 格式真正支持的类型；
 * 原有 {@code SafeDType} 额外包含了 GGUF / bitsandbytes 风格的量化类型
 * （NF4 / Q4_0 / Q8_0 等），那些类型<b>不在</b> safetensors 规范内，
 * 本类通过 {@link #fromLegacy(SafeDType)} 做显式映射，
 * 无法映射的会明确报错而不是静默降级。</p>
 *
 * <p><b>位宽表</b>（对齐官方 {@code Dtype::bitsize()}）：</p>
 * <pre>
 *   F4 → 4 bit, F6_E2M3/F6_E3M2 → 6 bit,
 *   BOOL/I8/U8/F8_* → 8 bit, I16/U16/F16/BF16 → 16 bit,
 *   I32/U32/F32/C64 → 32 bit, I64/U64/F64 → 64 bit
 * </pre>
 */
public enum SafeTensorDType {

    // ==================== 布尔 ====================
    /** 布尔（1 字节）。 */
    BOOL("BOOL", 8, ScalarType.Bool),

    // ==================== 4/6 位微缩放（OCP MX 规范） ====================
    /** MXF4（OCP Microscaling MX v1.0）。 */
    F4("F4", 4, null),
    /** MXF6 E2M3（OCP Microscaling MX v1.0）。 */
    F6_E2M3("F6_E2M3", 6, null),
    /** MXF6 E3M2（OCP Microscaling MX v1.0）。 */
    F6_E3M2("F6_E3M2", 6, null),

    // ==================== 8 位 ====================
    /** 无符号 8 位整数。 */
    U8("U8", 8, ScalarType.Byte),
    /** 有符号 8 位整数。 */
    I8("I8", 8, ScalarType.Char),
    /** FP8 E5M2（算子/梯度方向）。 */
    F8_E5M2("F8_E5M2", 8, ScalarType.Float8_e5m2),
    /** FP8 E4M3（数值方向）。 */
    F8_E4M3("F8_E4M3", 8, ScalarType.Float8_e4m3fn),
    /** FP8 E8M0（OCP MX 共享指数，无符号）。 */
    F8_E8M0("F8_E8M0", 8, null),
    /** FP8 E4M3（FNUZ 变体）。 */
    F8_E4M3FNUZ("F8_E4M3FNUZ", 8, null),
    /** FP8 E5M2（FNUZ 变体）。 */
    F8_E5M2FNUZ("F8_E5M2FNUZ", 8, null),

    // ==================== 16 位 ====================
    /** 有符号 16 位整数。 */
    I16("I16", 16, ScalarType.Short),
    /** 无符号 16 位整数。 */
    U16("U16", 16, null),
    /** IEEE 754 半精度浮点。 */
    F16("F16", 16, ScalarType.Half),
    /** 脑浮点（8 位指数 + 7 位尾数）。 */
    BF16("BF16", 16, ScalarType.BFloat16),

    // ==================== 32 位 ====================
    /** 有符号 32 位整数。 */
    I32("I32", 32, ScalarType.Int),
    /** 无符号 32 位整数。 */
    U32("U32", 32, null),
    /** IEEE 754 单精度浮点。 */
    F32("F32", 32, ScalarType.Float),
    /** 复数（两个 32 位分量）。 */
    C64("C64", 32, null),

    // ==================== 64 位 ====================
    /** IEEE 754 双精度浮点。 */
    F64("F64", 64, ScalarType.Double),
    /** 有符号 64 位整数。 */
    I64("I64", 64, ScalarType.Long),
    /** 无符号 64 位整数。 */
    U64("U64", 64, null);

    private static final Map<String, SafeTensorDType> BY_NAME = new LinkedHashMap<>();

    static {
        for (SafeTensorDType d : values()) {
            BY_NAME.put(d.jsonName, d);
        }
    }

    private final String jsonName;
    private final int bits;
    private final ScalarType torchType;

    SafeTensorDType(String jsonName, int bits, ScalarType torchType) {
        this.jsonName = jsonName;
        this.bits = bits;
        this.torchType = torchType;
    }

    /** safetensors 头部 JSON 中使用的名字。 */
    public String jsonName() { return jsonName; }

    /** 每个元素的位宽。 */
    public int bits() { return bits; }

    /** 每元素字节数（位宽非 8 的倍数时向上取整，仅用于分配，实际布局由 pack 决定）。 */
    public int bytesPerElement() { return (bits + 7) / 8; }

    /** 对应的 Torch ScalarType；无直接对应时返回 {@code null}。 */
    public ScalarType torchType() { return torchType; }

    /** 是否有 Torch 原生对应类型（可直接 from_blob 零拷贝加载）。 */
    public boolean hasNativeTorchType() { return torchType != null; }

    /** 是否为浮点类型。 */
    public boolean isFloatingPoint() {
        switch (this) {
            case F4: case F6_E2M3: case F6_E3M2:
            case F8_E5M2: case F8_E4M3: case F8_E8M0:
            case F8_E4M3FNUZ: case F8_E5M2FNUZ:
            case F16: case BF16: case F32: case F64:
                return true;
            default:
                return false;
        }
    }

    /** 是否为有符号整数。 */
    public boolean isSignedInteger() {
        switch (this) {
            case I8: case I16: case I32: case I64:
                return true;
            default:
                return false;
        }
    }

    /** 是否为无符号整数。 */
    public boolean isUnsignedInteger() {
        switch (this) {
            case U8: case U16: case U32: case U64:
                return true;
            default:
                return false;
        }
    }

    /**
     * 计算指定形状的字节数（对齐官方 {@code Dtype::bitsize()} × 元素数）。
     *
     * <p><b>溢出安全</b>：使用 {@code Math.multiplyExact}，溢出时抛
     * {@link ArithmeticException}，对应官方��{@code ValidationOverflow} 错误。</p>
     */
    public long byteSizeOf(long[] shape) {
        long bitsTotal = bits;
        for (long d : shape) {
            if (d < 0) throw new IllegalArgumentException("形状维度不能为负: " + d);
            try {
                bitsTotal = Math.multiplyExact(bitsTotal, d);
            } catch (ArithmeticException e) {
                throw new ArithmeticException("计算张量字节数时溢出: shape=" + java.util.Arrays.toString(shape));
            }
        }
        if (bitsTotal % 8 != 0) {
            throw new IllegalArgumentException(
                    "张量字节数不是整字节对齐（bits=" + bitsTotal + "），dtype=" + jsonName);
        }
        return bitsTotal / 8;
    }

    /** 按 JSON 名字解析（大小写敏感，与官方一致）。 */
    public static SafeTensorDType fromJsonName(String s) {
        if (s == null) return null;
        SafeTensorDType d = BY_NAME.get(s);
        if (d != null) return d;
        // 兼容少量历史别名
        String u = s.toUpperCase(Locale.ROOT);
        switch (u) {
            case "F8_E4M3FN": return F8_E4M3;
            case "FLOAT8_E4M3FN": return F8_E4M3;
            case "FLOAT8_E5M2": return F8_E5M2;
            case "FLOAT32": case "FLOAT": return F32;
            case "FLOAT16": case "HALF": return F16;
            case "BFLOAT16": return BF16;
            case "FLOAT64": case "DOUBLE": return F64;
            case "INT64": case "LONG": return I64;
            case "INT32": case "INT": return I32;
            case "INT16": case "SHORT": return I16;
            case "INT8": case "CHAR": return I8;
            case "UINT8": case "BYTE": case "UBYTE": return U8;
            case "UINT16": return U16;
            case "UINT32": return U32;
            case "UINT64": return U64;
            case "BOOLEAN": return BOOL;
            case "COMPLEX64": return C64;
            default: return null;
        }
    }

    /**
     * 从 Torch ScalarType 反查。
     */
    public static SafeTensorDType fromTorch(ScalarType st) {
        if (st == null) return F32;
        switch (st.intern()) {
            case Bool: return BOOL;
            case Byte: return U8;
            case Char: return I8;
            case Short: return I16;
            case Int: return I32;
            case Long: return I64;
            case Half: return F16;
            case BFloat16: return BF16;
            case Float: return F32;
            case Double: return F64;
            case Float8_e4m3fn: return F8_E4M3;
            case Float8_e5m2: return F8_E5M2;
            default: return F32;
        }
    }

    /**
     * 从本项目旧版 {@link SafeDType} 映射。
     *
     * <p>旧版包含 safetensors 规范外的量化类型（NF4 / Q4_0 等），
     * 这些类型无法用标准 safetensors 表达，映射失败时抛
     * {@link IllegalArgumentException}，避免静默产生错误文件。</p>
     */
    public static SafeTensorDType fromLegacy(SafeDType legacy) {
        if (legacy == null) return null;
        switch (legacy) {
            case BOOL: return BOOL;
            case U8: return U8;
            case I8: return I8;
            case I16: return I16;
            case I32: return I32;
            case I64: return I64;
            case F16: return F16;
            case BF16: return BF16;
            case F32: return F32;
            case F64: return F64;
            case F8_E4M3: return F8_E4M3;
            case F8_E5M2: return F8_E5M2;
            default:
                throw new IllegalArgumentException(
                        "量化类型 " + legacy.getName() + " 不在 safetensors 官方规范内，无法直接表示");
        }
    }

    @Override public String toString() { return jsonName; }
}
