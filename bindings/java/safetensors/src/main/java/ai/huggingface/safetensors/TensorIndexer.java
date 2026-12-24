package ai.huggingface.safetensors;

/**
 * Java binding/value for Rust enum {@code safetensors::slice::TensorIndexer}:
 * {@code Select(usize)} or {@code Narrow(Bound, Bound, NonZeroUsize)}.
 * The native handle is optional; pure-Java instances created via
 * {@link #select(long)} / {@link #narrow(long,long,long)} carry no handle and
 * convert to {@link SliceIndexer}. {@link #bounds(long,long)} is retained
 * from the generated binding for compatibility.
 */
public final class TensorIndexer implements AutoCloseable {
    private long address;
    private final SliceIndexer value;

    public TensorIndexer(long address) {
        if (address == 0L) throw new NullPointerException("address");
        this.address = address; this.value = null;
    }
    private TensorIndexer(SliceIndexer v){ this.address=0; this.value=v; }
    public static TensorIndexer of(SliceIndexer v){ return new TensorIndexer(java.util.Objects.requireNonNull(v)); }
    public static TensorIndexer select(long i){ return of(new SliceIndexer.Select(i)); }
    public static TensorIndexer narrow(long s,long e){ return of(new SliceIndexer.Narrow(s,e,1)); }
    public static TensorIndexer narrow(long s,long e,long step){ return of(new SliceIndexer.Narrow(s,e,step)); }
    public static TensorIndexer fullRange(){ return of(new SliceIndexer.Narrow(-1,-1,1)); }
    public SliceIndexer toSliceIndexer(){
        if (value!=null) return value;
        throw new IllegalStateException("native TensorIndexer handle has no Java value; use select/narrow factories");
    }
    public long[] toNativeArray(){ return toSliceIndexer().toNativeArray(); }
    public long address() { return address; }
    public static TensorIndexer wrap(long address) { return address == 0L ? null : new TensorIndexer(address); }
    @Override public String toString() {
        if (address!=0L) return NativeSafetensorsJNI.nbTensorIndexerTostring(address);
        if (value instanceof SliceIndexer.Select s) return Long.toString(s.index());
        SliceIndexer.Narrow n=(SliceIndexer.Narrow)value;
        String a=n.startInclusive()<0?"":Long.toString(n.startInclusive());
        String b=n.endExclusive()<0?"":Long.toString(n.endExclusive());
        return n.step()==1 ? a+":"+b : a+":"+b+":"+n.step();
    }
    public static String bounds(long start, long end) { return NativeSafetensorsJNI.nbTensorindexerBounds(start, end); }
    @Override public void close() { if (address != 0L) { NativeSafetensorsJNI.nb_tensor_indexer_delete(address); address = 0L; } }
}
