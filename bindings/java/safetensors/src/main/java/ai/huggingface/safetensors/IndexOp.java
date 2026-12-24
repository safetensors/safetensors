package ai.huggingface.safetensors;

import java.util.List;

/**
 * Java mapping of Rust trait {@code safetensors::slice::IndexOp<'data, T>}:
 * <pre>
 * fn slice(&'data self, index: T) -> Result<SliceIterator<'data>, InvalidSlice>
 * </pre>
 * Rust implements this generically for {@code TensorView} with 1-3 indexers
 * ({@code A}, {@code (A,)}, {@code (A,B)}, {@code (A,B,C)} where each
 * {@code A: Into<TensorIndexer>}). Here each overload accepts the typed
 * {@link SliceIndexer} value (Select / Narrow) and returns a typed
 * {@link Tensor} with the sliced shape, materialised by gathering the exact
 * byte ranges computed by the upstream Rust {@code slice_byte_ranges}.
 */
public interface IndexOp {
    org.bytedeco.pytorch.Tensor slice(SliceIndexer index);
    org.bytedeco.pytorch.Tensor slice(SliceIndexer i1, SliceIndexer i2);
    org.bytedeco.pytorch.Tensor slice(SliceIndexer i1, SliceIndexer i2, SliceIndexer i3);

    /** Slice with an arbitrary number of leading dimensions (trailing dims kept whole). */
    org.bytedeco.pytorch.Tensor slice(List<SliceIndexer> indices);

    /** Raw slice_byte_ranges JSON from Rust: {@code {"newshape":[...],"ranges":[[s,e],...],"remainingByteLen":N}}. */
    String slicedData(String indexers_json);

    /** Typed ranges + newshape for the given indexers (does not gather data). */
    SliceInfo sliceInfo(SliceIndexer... indices);
    SliceInfo sliceInfo(java.util.List<SliceIndexer> indices);
}
