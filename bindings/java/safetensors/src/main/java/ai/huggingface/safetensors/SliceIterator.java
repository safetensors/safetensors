package ai.huggingface.safetensors;
import java.util.List;
/** Java binding for native {@code safetensors::slice::SliceIterator}, also usable as a JSON-backed gather iterator. */
public final class SliceIterator implements AutoCloseable, java.util.Iterator<byte[]> {
    private long address;
    private final List<long[]> ranges;
    private final List<Long> newshape;
    private int pos;
    private final TensorView owner;
    private final long basePtr;
    public SliceIterator(long address){ if(address==0L) throw new NullPointerException("address"); this.address=address; this.ranges=null; this.newshape=null; this.owner=null; this.basePtr=0; }
    SliceIterator(TensorView owner, SliceInfo info, long basePtr){ this.address=0; this.owner=owner; this.ranges=info.ranges(); this.newshape=info.newshape(); this.basePtr=basePtr; }
    public static SliceIterator of(TensorView owner, SliceInfo info){ return new SliceIterator(owner, info, owner.dataPtr(0,0)); }
    public long address(){return address;}
    public static SliceIterator wrap(long a){return a==0L?null:new SliceIterator(a);}
    public List<Long> newshape(){ if(newshape!=null) return newshape; String j=newshapeJson(); java.util.List<Long> o=new java.util.ArrayList<>(); if(j!=null) for(String p:j.replaceAll("[\\[\\] ]","").split(",")) if(!p.isEmpty()) o.add(Long.parseLong(p)); return o; }
    public String newshapeJson(){ if(address!=0L) return NativeSafetensorsJNI.nbSliceiteratorNewshape(address); if(newshape!=null){ StringBuilder sb=new StringBuilder("["); for(int i=0;i<newshape.size();i++){ if(i>0)sb.append(','); sb.append(newshape.get(i)); } return sb.append(']').toString(); } return "[]"; }
    public long remainingByteLen(){ if(address!=0L) return NativeSafetensorsJNI.nbSliceiteratorRemainingbytelen(address); if(ranges!=null){long s=0; for(int i=pos;i<ranges.size();i++)s+=ranges.get(i)[1]-ranges.get(i)[0]; return s;} return 0; }
    public List<long[]> ranges(){return ranges==null?List.of():ranges;}
    @Override public boolean hasNext(){return ranges!=null && pos<ranges.size();}
    @Override public byte[] next(){ if(!hasNext()) throw new java.util.NoSuchElementException(); long[] r=ranges.get(pos++); org.bytedeco.javacpp.BytePointer bp=TensorView.wrapAddress(basePtr + r[0]); byte[] out=new byte[(int)(r[1]-r[0])]; bp.get(out,0,out.length); return out; }
    @Override public void close(){ if(address!=0L){ NativeSafetensorsJNI.nb_slice_iterator_delete(address); address=0L; } }
}
