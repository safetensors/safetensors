package ai.huggingface.safetensors;

import ai.huggingface.safetensors.NativeSafetensorsJNI;

/**
 * Dedicated JNI entry points mirroring safetensors Python binding CPU semantics,
 * backed by generated {@link NativeSafetensorsJNI} exports.
 */
public final class SafetensorsNative {
    static { NativeSafetensorsJNI.load(); }

    private SafetensorsNative() {}

    public static byte[] nbStSerialize(int count, String namesJson, byte[] dtypes,
            String shapesJson, long[] dataPtrs, long[] dataLens, String metadataJson) {
        if (count != dtypes.length || count != dataPtrs.length || count != dataLens.length)
            throw new IllegalArgumentException("tensor descriptor length mismatch");
        // Build the tensor descriptor JSON directly from the raw PyTorch pointers.
        StringBuilder tensors = new StringBuilder("[");
        String[] names = parseArray(namesJson);
        String[] shapes = parseArray(shapesJson);
        for (int i = 0; i < count; i++) {
            if (i > 0) tensors.append(',');
            tensors.append("{\"name\":").append(quote(names[i]))
                   .append(",\"dtype\":").append(quote(dtypeName(dtypes[i])))
                   .append(",\"shape\":").append(shapes[i])
                   .append(",\"ptr\":").append(dataPtrs[i])
                   .append(",\"len\":").append(dataLens[i]).append('}');
        }
        tensors.append(']');
        String raw = NativeSafetensorsJNI.nbStFreeSerialize(tensors.toString(), metadataJson);
        String[] pair = parseArray(raw);
        if (pair.length != 2) throw new IllegalStateException("serialize failed: " + raw);
        int len = (int) Long.parseLong(pair[0]);
        String base64 = pair[1].replace("\"", "");
        byte[] out = java.util.Base64.getDecoder().decode(base64);
        if (out.length != len) throw new IllegalStateException("serialize length mismatch");
        return out;
    }

    public static String nbStReadMetadata(byte[] buffer) {
        try (java.lang.foreign.Arena arena = java.lang.foreign.Arena.ofConfined()) {
            java.lang.foreign.MemorySegment seg = arena.allocate(buffer.length);
            seg.copyFrom(java.lang.foreign.MemorySegment.ofArray(buffer));
            return NativeSafetensorsJNI.nbStReadMetadata(seg.address(), buffer.length);
        }
    }

    public static int nbStTensorViewInfo(long handle, String[] shapeOut) {
        long[] tmp = new long[16];
        int dims = NativeSafetensorsJNI.nbStTensorviewInfo(handle, tmp);
        if (shapeOut != null) {
            for (int i = 0; i < dims && i < shapeOut.length; i++) shapeOut[i] = String.valueOf(tmp[i]);
        }
        return dims;
    }

    public static long nbStTensorViewPtr(long handle) {
        return NativeSafetensorsJNI.nbTensorviewDataptr(handle, 0L, 0L);
    }

    public static String nbStSerializeFile(int count, String namesJson, byte[] dtypes,
            String shapesJson, long[] dataPtrs, long[] dataLens, String metadataJson, String filename) {
        String[] names = parseArray(namesJson);
        String[] shapes = parseArray(shapesJson);
        StringBuilder tensors = new StringBuilder("[");
        for (int i = 0; i < count; i++) {
            if (i > 0) tensors.append(',');
            tensors.append("{\"name\":").append(quote(names[i]))
                   .append(",\"dtype\":").append(quote(dtypeName(dtypes[i])))
                   .append(",\"shape\":").append(shapes[i])
                   .append(",\"ptr\":").append(dataPtrs[i])
                   .append(",\"len\":").append(dataLens[i]).append('}');
        }
        tensors.append(']');
        String raw = NativeSafetensorsJNI.nbStSerializeToFile(tensors.toString(), metadataJson, filename);
        if (raw == null || raw.startsWith("{\"error\"")) throw new IllegalStateException("serialize_to_file failed: " + raw);
        return raw;
    }

    private static String quote(String s) {
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }

    private static String dtypeName(byte code) {
        return switch (code) {
            case 0 -> "BOOL";  case 1 -> "U8";      case 2 -> "I8";      case 3 -> "F8_E5M2";
            case 4 -> "F8_E4M3"; case 5 -> "I16";  case 6 -> "U16";     case 7 -> "F16";
            case 8 -> "BF16";  case 9 -> "I32";     case 10 -> "U32";    case 11 -> "F32";
            case 12 -> "C64";  case 13 -> "F64";    case 14 -> "I64";    case 15 -> "U64";
            default -> throw new IllegalArgumentException("dtype code: " + code);
        };
    }

    private static String[] parseArray(String json) {
        if (json == null || json.isEmpty()) return new String[0];
        java.util.List<String> out = new java.util.ArrayList<>();
        int i = 0;
        while (i < json.length()) {
            while (i < json.length() && (Character.isWhitespace(json.charAt(i)) || json.charAt(i) == '[' || json.charAt(i) == ',' || json.charAt(i) == ']')) i++;
            if (i >= json.length()) break;
            if (json.charAt(i) == '"') {
                int start = ++i;
                while (i < json.length() && json.charAt(i) != '"') {
                    if (json.charAt(i) == '\\') i++;
                    i++;
                }
                String item = json.substring(start, i);
                i++;
                out.add(item.replace("\\\"", "\"").replace("\\\\", "\\"));
            } else {
                int start = i;
                while (i < json.length() && ",]} \t\r\n".indexOf(json.charAt(i)) < 0) i++;
                out.add(json.substring(start, i));
            }
        }
        return out.toArray(new String[0]);
    }
}
