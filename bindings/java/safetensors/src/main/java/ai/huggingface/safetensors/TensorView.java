// Generated binding augmented with typed View/IndexOp execution (see View.java/IndexOp.java).
package ai.huggingface.safetensors;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
/** Generated Java binding for native class NbTensorView; implements Rust traits {@code View} and {@code IndexOp}. */
public final class TensorView implements AutoCloseable, View, IndexOp {
    private long address;
    private final java.util.List<Object> pins = new ArrayList<>();
    public TensorView(long address){ if(address==0L) throw new NullPointerException("address"); this.address=address; }
    public long address(){return address;}
    public static TensorView wrap(long a){return a==0L?null:new TensorView(a);}
    /** Wrap a raw native address without owning/freeing it (BytePointer(long) allocates, so set address reflectively like FastSafeLoader). */
    static BytePointer wrapAddress(long addr){
        BytePointer bp=new BytePointer(0L);
        try{
            java.lang.reflect.Field f=org.bytedeco.javacpp.Pointer.class.getDeclaredField("address"); f.setAccessible(true); f.setLong(bp,addr);
            java.lang.reflect.Field d=org.bytedeco.javacpp.Pointer.class.getDeclaredField("deallocator"); d.setAccessible(true); d.set(bp,null);
        }catch(ReflectiveOperationException e){ throw new IllegalStateException(e); }
        return bp;
    }
    private void check(){ if(address==0L) throw new IllegalStateException("TensorView closed"); }
    @Override public Dtype dtype(){ check(); return Dtype.wrap(NativeSafetensorsJNI.nbTensorviewDtype(address)); }
    public int dtypeOrdinal(){ check(); return NativeSafetensorsJNI.nbTensorviewDtypeordinal(address); }
    @Override public List<Long> shape(){ return parseLongs(shapeJson()); }
    @Override public String shapeJson(){ check(); return NativeSafetensorsJNI.nbTensorviewShape(address); }
    /** @deprecated generated JSON-string shape; use {@link #shape()} typed or {@link #shapeJson()}. */
    @Deprecated public String shapeJsonLegacy(){ return shapeJson(); }
    @Override public byte[] data(){ check(); long n=dataLen(); byte[] out=new byte[(int)n]; if(n>0){ long p=dataPtr(0,0); wrapAddress(p).get(out,0,out.length);} return out; }
    @Override public long dataLen(){ check(); return NativeSafetensorsJNI.nbTensorviewDatalen(address); }
    public long dataPtr(long offset,long length){ check(); return NativeSafetensorsJNI.nbTensorviewDataptr(address,offset,length); }
    @Override public String slicedData(String indexers_json){ check(); return NativeSafetensorsJNI.nbTensorviewSliceddata(address,indexers_json); }
    public String sliceRanges(String indexers_json){ check(); return NativeSafetensorsJNI.nbTensorviewSliceRanges(address,indexers_json); }
    @Override public String toString(){ check(); return NativeSafetensorsJNI.nbTensorviewTostring(address); }
    static List<Long> parseLongs(String json){ List<Long> r=new ArrayList<>(); if(json==null) return r; String t=json.trim(); if(t.startsWith("[")&&t.endsWith("]")) t=t.substring(1,t.length()-1); if(t.isBlank()) return r; for(String p:t.split(",")) if(!p.trim().isEmpty()) r.add(Long.parseLong(p.trim())); return r; }
    @Override public Tensor toTorchTensor(){
        long n=dataLen(); long[] dims=shape().stream().mapToLong(Long::longValue).toArray();
        TensorOptions opts=new TensorOptions(dtype().toTorchScalarType());
        if(n==0){ ByteBuffer bb=ByteBuffer.allocateDirect(1).order(ByteOrder.LITTLE_ENDIAN); BytePointer bp=new BytePointer(bb); pins.add(bp); Tensor t=torch.from_blob(bp,dims,opts); t.retainReference(); return t; }
        long ptr=dataPtr(0,0); if(ptr==0L) throw new IllegalStateException("empty TensorView data");
        BytePointer bp=wrapAddress(ptr); pins.add(bp); Tensor t=torch.from_blob(bp,dims,opts); t.retainReference(); return t;
    }
    // ---- IndexOp ----
    private static String toJson(List<SliceIndexer> idx){
        StringBuilder sb=new StringBuilder("[");
        for(int i=0;i<idx.size();i++){ if(i>0)sb.append(','); long[] a=idx.get(i).toNativeArray(); sb.append('['); for(int j=0;j<a.length;j++){ if(j>0)sb.append(','); sb.append(a[j]); } sb.append(']'); }
        return sb.append(']').toString();
    }
    private static String errOf(String json){ if(json==null) return "null slice result"; int i=json.indexOf("\"error\""); if(i<0) return null; return json.substring(i); }
    private static List<Long> extractLongs(String json,String key){
        int i=json.indexOf("\""+key+"\""); if(i<0) return List.of(); int s=json.indexOf('[',i); int depth=0,end=s; for(int p=s;p<json.length();p++){ char c=json.charAt(p); if(c=='[')depth++; else if(c==']'){depth--; if(depth==0){end=p;break;}}} return parseLongs(json.substring(s,end+1));
    }
    private static List<long[]> extractRanges(String json){
        List<long[]> out=new ArrayList<>(); int i=json.indexOf("\"ranges\""); if(i<0) return out; int s=json.indexOf('[',i); int depth=0,end=s; for(int p=s;p<json.length();p++){ char c=json.charAt(p); if(c=='[')depth++; else if(c==']'){depth--; if(depth==0){end=p;break;}}}
        String inner=json.substring(s+1,end).trim(); if(inner.isEmpty()) return out;
        for(String part: inner.split("\\],\\[|\\[|\\]")){ part=part.trim(); if(part.isEmpty())continue; String[] xy=part.split(","); if(xy.length>=2) out.add(new long[]{Long.parseLong(xy[0].trim()),Long.parseLong(xy[1].trim())}); }
        return out;
    }
    @Override public SliceInfo sliceInfo(List<SliceIndexer> indices){
        check(); String json=NativeSafetensorsJNI.nbTensorviewSliceRanges(address,toJson(indices));
        String e=errOf(json); if(e!=null) throw new IllegalArgumentException("InvalidSlice: "+e+" json="+json);
        long rem=0; int i=json.indexOf("\"remainingByteLen\""); if(i>=0){ String t=json.substring(i).replaceAll("[^0-9-].*",""); try{ int c=json.indexOf(':',i); int st=c+1; while(st<json.length()&&Character.isWhitespace(json.charAt(st)))st++; int en=st; while(en<json.length()&&(Character.isDigit(json.charAt(en))||json.charAt(en)=='-'))en++; rem=Long.parseLong(json.substring(st,en)); }catch(Exception ignored){} }
        return new SliceInfo(extractLongs(json,"newshape"), extractRanges(json), rem);
    }
    @Override public SliceInfo sliceInfo(SliceIndexer... indices){ return sliceInfo(Arrays.asList(indices)); }
    public SliceIterator sliceIterator(SliceIndexer... indices){ return SliceIterator.of(this, sliceInfo(indices)); }
    public SliceIterator sliceIterator(List<SliceIndexer> indices){ return SliceIterator.of(this, sliceInfo(indices)); }
    @Override public Tensor slice(List<SliceIndexer> indices){
        SliceInfo info=sliceInfo(indices);
        long total=0; for(long[] r:info.ranges()) total+=r[1]-r[0];
        byte[] gathered=new byte[(int)total]; long base=dataPtr(0,0); int off=0;
        for(long[] r:info.ranges()){ int len=(int)(r[1]-r[0]); if(len>0){ wrapAddress(base+r[0]).get(gathered,off,len); off+=len; } }
        ByteBuffer bb=ByteBuffer.allocateDirect((int)Math.max(1,total)).order(ByteOrder.LITTLE_ENDIAN); bb.put(gathered); bb.flip();
        BytePointer bp=new BytePointer(bb); pins.add(bp);
        TensorOptions opts=new TensorOptions(dtype().toTorchScalarType());
        Tensor t=torch.from_blob(bp, info.newshapeArray(), opts); t.retainReference(); return t;
    }
    @Override public Tensor slice(SliceIndexer i){ return slice(List.of(i)); }
    @Override public Tensor slice(SliceIndexer a,SliceIndexer b){ return slice(List.of(a,b)); }
    @Override public Tensor slice(SliceIndexer a,SliceIndexer b,SliceIndexer c){ return slice(List.of(a,b,c)); }
    /** Convenience slice by TensorIndexer values. */
    public Tensor slice(TensorIndexer... idx){ List<SliceIndexer> l=new ArrayList<>(); for(TensorIndexer t:idx) l.add(t.toSliceIndexer()); return slice(l); }
    @Override public void close(){ if(address!=0L){ NativeSafetensorsJNI.nb_tensor_view_delete(address); address=0L; } pins.clear(); }
}
