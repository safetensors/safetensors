package ai.huggingface.safetensors;

import java.util.List;

/** Typed result of Rust {@code slice_byte_ranges}: post-slice shape + source byte ranges. */
public record SliceInfo(List<Long> newshape, List<long[]> ranges, long remainingByteLen) {
    public SliceInfo {
        newshape = newshape==null?List.of():List.copyOf(newshape);
        ranges = ranges==null?List.of():List.copyOf(ranges);
    }
    public long[] newshapeArray(){ long[] r=new long[newshape.size()]; for(int i=0;i<r.length;i++)r[i]=newshape.get(i); return r; }
}
