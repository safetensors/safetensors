package ai.huggingface.safetensors;

import java.util.List;

/**
 * Java mapping of Rust trait {@code safetensors::tensor::View}:
 * <pre>
 * fn dtype(&self) -> Dtype
 * fn shape(&self) -> &[usize]
 * fn data(&self) -> Cow&lt;[u8]&gt;
 * fn data_len(&self) -> usize
 * </pre>
 * Note on Java naming: the Rust trait is exposed here in its original
 * form ({@code View}) to mirror generated bindings, but all methods
 * use idiomatic typed Java signatures. {@link #shape()} returns
 * {@code List<Long>} (parsed from the native JSON), {@link #shapeJson()}
 * returns the raw native JSON, and {@link #data()} returns a copy of the
 * borrowed bytes as {@code byte[]}.
 */
public interface View {
    Dtype dtype();
    List<Long> shape();
    byte[] data();
    long dataLen();
    default long data_len() { return dataLen(); }

    /** Raw native JSON shape, e.g. {@code [2,4]}. */
    String shapeJson();

    /** Zero-copy PyTorch view over the borrowed bytes. */
    org.bytedeco.pytorch.Tensor toTorchTensor();
}
