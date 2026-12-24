package ai.huggingface.safetensors.acceleration;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Minimal UTF-8 JSON parser for safetensors headers (no external dependency). */
public final class Json {
    private final String s;
    private int p;
    public Json(String s) { this.s = s; }
    public Object parse() { Object v = value(); skip(); return v; }
    private void skip() { while (p < s.length() && Character.isWhitespace(s.charAt(p))) p++; }
    private Object value() {
        skip();
        if (p >= s.length()) throw new IllegalArgumentException("EOF");
        char c = s.charAt(p);
        if (c == '{') return object();
        if (c == '[') return array();
        if (c == '"') return string();
        if (c == 't') { p += 4; return Boolean.TRUE; }
        if (c == 'f') { p += 5; return Boolean.FALSE; }
        if (c == 'n') { p += 4; return null; }
        return number();
    }
    private Map<String, Object> object() {
        p++; Map<String, Object> m = new LinkedHashMap<>(); skip();
        if (p < s.length() && s.charAt(p) == '}') { p++; return m; }
        while (true) {
            skip(); String k = string(); skip();
            if (s.charAt(p) != ':') throw new IllegalArgumentException("expected : at " + p);
            p++; m.put(k, value()); skip();
            if (p < s.length() && s.charAt(p) == ',') { p++; continue; }
            if (p < s.length() && s.charAt(p) == '}') { p++; return m; }
            throw new IllegalArgumentException("expected } at " + p);
        }
    }
    private List<Object> array() {
        p++; List<Object> a = new ArrayList<>(); skip();
        if (p < s.length() && s.charAt(p) == ']') { p++; return a; }
        while (true) {
            a.add(value()); skip();
            if (p < s.length() && s.charAt(p) == ',') { p++; continue; }
            if (p < s.length() && s.charAt(p) == ']') { p++; return a; }
            throw new IllegalArgumentException("expected ] at " + p);
        }
    }
    private String string() {
        if (s.charAt(p) != '"') throw new IllegalArgumentException("expected string at " + p);
        p++; StringBuilder b = new StringBuilder();
        while (p < s.length()) {
            char c = s.charAt(p++);
            if (c == '"') return b.toString();
            if (c == '\\') {
                char e = s.charAt(p++);
                switch (e) {
                    case '"' -> b.append('"'); case '\\' -> b.append('\\'); case '/' -> b.append('/');
                    case 'n' -> b.append('\n'); case 'r' -> b.append('\r'); case 't' -> b.append('\t');
                    case 'b' -> b.append('\b'); case 'f' -> b.append('\f');
                    case 'u' -> { b.append((char) Integer.parseInt(s.substring(p, p + 4), 16)); p += 4; }
                    default -> b.append(e);
                }
            } else b.append(c);
        }
        throw new IllegalArgumentException("unterminated string");
    }
    private Number number() {
        int st = p;
        while (p < s.length() && "+-0123456789.eE".indexOf(s.charAt(p)) >= 0) p++;
        String n = s.substring(st, p);
        if (n.indexOf('.') >= 0 || n.indexOf('e') >= 0 || n.indexOf('E') >= 0) return Double.parseDouble(n);
        return Long.parseLong(n);
    }
}
