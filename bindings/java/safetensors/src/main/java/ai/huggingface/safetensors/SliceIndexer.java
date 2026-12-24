package ai.huggingface.safetensors;

/** Java value representation of one dimension of a Rust {@code TensorIndexer}. */
public sealed interface SliceIndexer permits SliceIndexer.Select, SliceIndexer.Narrow {
    long[] toNativeArray();
    record Select(long index) implements SliceIndexer {
        public long[] toNativeArray() { return new long[]{index}; }
        public static Select of(long i){return new Select(i);}
    }
    record Narrow(long startInclusive, long endExclusive, long step) implements SliceIndexer {
        public Narrow {
            if (step <= 0) throw new IllegalArgumentException("step must be >= 1");
        }
        public Narrow(long startInclusive, long endExclusive) { this(startInclusive, endExclusive, 1); }
        public long[] toNativeArray() { return new long[]{startInclusive, endExclusive, step}; }
        public static Narrow range(long start, long end){return new Narrow(start,end,1);}
        public static Narrow range(long start, long end, long step){return new Narrow(start,end,step);}
        public static Narrow from(long start){return new Narrow(start,-1,1);}
        public static Narrow to(long endExclusive){return new Narrow(-1,endExclusive,1);}
        public static Narrow all(){return new Narrow(-1,-1,1);}
    }
    static SliceIndexer select(long i){return new Select(i);}
    static SliceIndexer narrow(long s,long e){return new Narrow(s,e,1);}
    static SliceIndexer narrow(long s,long e,long step){return new Narrow(s,e,step);}
    static SliceIndexer range(long s,long e){return new Narrow(s,e,1);}
    static SliceIndexer fullRange(){return new Narrow(-1,-1,1);}
}
