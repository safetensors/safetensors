#![cfg(all(unix, feature = "byte-mover"))]

use std::{
    io::{ErrorKind, Write},
    os::unix::fs::FileExt,
};

use safetensors::{
    Dtype,
    LoadRequest::{Rows, Tensor},
    SafeTensorError, SafeTensorFile, serialize, serialize_to_file,
    tensor::TensorView,
};
use tempfile::NamedTempFile;

fn model() -> NamedTempFile {
    let tensors = [
        ("bias", TensorView::new(Dtype::U8, vec![], b"!").unwrap()),
        (
            "matrix",
            TensorView::new(Dtype::U8, vec![4, 3], b"abcdefghijkl").unwrap(),
        ),
        (
            "empty",
            TensorView::new(Dtype::U8, vec![2, 0], b"").unwrap(),
        ),
        (
            "packed",
            TensorView::new(Dtype::F4, vec![4, 3], b"123456").unwrap(),
        ),
    ];
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(&serialize(tensors, None).unwrap()).unwrap();
    file
}

#[test]
fn mixed_requests_preserve_destinations_and_the_open_file() {
    let model = model();
    let file = SafeTensorFile::open(model.path()).unwrap();
    assert_eq!(file.metadata().info("matrix").unwrap().shape, [4, 3]);
    // A second open by path would see an unrelated file.
    let replacement = NamedTempFile::new_in(model.path().parent().unwrap()).unwrap();
    replacement.persist(model.path()).unwrap();

    let mut last = [0; 6];
    let mut first = [0; 3];
    let mut bias = [0];
    let mut packed = [0; 3];
    file.load_into([
        Rows("matrix", 2..4, &mut last),
        Tensor("bias", &mut bias),
        Rows("packed", 2..4, &mut packed),
        Rows("matrix", 0..1, &mut first),
    ])
    .unwrap();
    assert_eq!(&last, b"ghijkl");
    assert_eq!(&first, b"abc");
    assert_eq!(&bias, b"!");
    assert_eq!(&packed, b"456");

    let mut all = [0; 12];
    file.load_into([Tensor("matrix", &mut all)]).unwrap();
    assert_eq!(&all, b"abcdefghijkl");
}

#[test]
fn whole_tensors_and_rows_crossing_a_chunk_boundary_match_the_original_bytes() {
    const ROW_BYTES: usize = 4096;
    const ROWS: usize = 4099;
    let mut data = vec![0; ROW_BYTES * ROWS];
    for (i, row) in data.chunks_mut(ROW_BYTES).enumerate() {
        row[..4].copy_from_slice(&(i as f32).to_le_bytes());
    }
    let matrix = TensorView::new(Dtype::F32, vec![ROWS, ROW_BYTES / 4], &data).unwrap();
    let tail = TensorView::new(Dtype::U8, vec![3], b"end").unwrap();
    let model = NamedTempFile::new().unwrap();
    serialize_to_file([("matrix", matrix), ("tail", tail)], None, model.path()).unwrap();
    let file = SafeTensorFile::open(model.path()).unwrap();

    // Request the entire file in reverse order on the threaded path.
    let mut last = [0; 3];
    let mut dst = vec![0xaa; data.len()];
    file.load_into([Tensor("tail", &mut last), Tensor("matrix", &mut dst)])
        .unwrap();
    assert_eq!(&last, b"end");
    assert_eq!(dst, data);

    dst.truncate((ROWS - 2) * ROW_BYTES);
    dst.fill(0xaa);
    file.load_into([Rows("matrix", 1..ROWS - 1, &mut dst)])
        .unwrap();
    assert_eq!(dst, &data[ROW_BYTES..(ROWS - 1) * ROW_BYTES]);
}

#[test]
fn empty_selections_need_no_reads() {
    let model = model();
    let file = SafeTensorFile::open(model.path()).unwrap();
    model.as_file().set_len(0).unwrap();
    file.load_into([]).unwrap();
    file.load_into([
        Tensor("empty", &mut []),
        Rows("empty", 0..1, &mut []),
        Rows("matrix", 4..4, &mut []),
    ])
    .unwrap();
    assert!(file.load_into([Tensor("empty", &mut [0])]).is_err());
    assert!(file.load_into([Rows("empty", 0..3, &mut [])]).is_err());
    assert!(matches!(
        file.load_into([Rows("packed", 1..1, &mut [])]),
        Err(SafeTensorError::MisalignedSlice)
    ));
}

#[test]
fn invalid_request_leaves_the_entire_batch_untouched() {
    let model = model();
    let file = SafeTensorFile::open(model.path()).unwrap();
    let mut first = [0xaa; 6];
    let mut other = [0xbb; 3];
    let reversed = std::ops::Range { start: 3, end: 1 };
    for bad in [
        Tensor("missing", &mut []),
        Tensor("matrix", &mut [0; 11]),
        Rows("matrix", 2..3, &mut [0; 4]),
        Rows("matrix", 1..2, &mut other),
        Rows("matrix", reversed, &mut []),
        Rows("matrix", 4..usize::MAX, &mut []),
        Rows("bias", 0..1, &mut [0]),
    ] {
        file.load_into([Rows("matrix", 0..2, &mut first), bad])
            .unwrap_err();
        assert_eq!(first, [0xaa; 6]);
    }
    assert_eq!(other, [0xbb; 3]);
    assert!(matches!(
        file.load_into([Rows("packed", 1..3, &mut other)]),
        Err(SafeTensorError::MisalignedSlice)
    ));
    assert!(matches!(
        file.load_into([Tensor("unknown", &mut [])]),
        Err(SafeTensorError::TensorNotFound(name)) if name == "unknown"
    ));
}

#[test]
fn row_destinations_can_be_reused_after_a_short_read() {
    let view = TensorView::new(Dtype::U8, vec![6], b"abcdef").unwrap();
    let bytes = serialize([("x", view)], None).unwrap();
    let mut model = NamedTempFile::new().unwrap();
    model.write_all(&bytes).unwrap();
    let file = SafeTensorFile::open(model.path()).unwrap();
    model.as_file().set_len(bytes.len() as u64 - 1).unwrap();

    let mut first = [0; 3];
    let mut last = [0];
    let result = file.load_into([Rows("x", 0..3, &mut first), Rows("x", 5..6, &mut last)]);
    assert!(
        matches!(result, Err(SafeTensorError::IoError(e)) if e.kind() == ErrorKind::UnexpectedEof)
    );
    first.fill(0);
    file.load_into([Rows("x", 0..3, &mut first), Rows("x", 4..5, &mut last)])
        .unwrap();
    assert_eq!(&first, b"abc");
    assert_eq!(&last, b"e");
}

#[test]
fn full_reads_recover_from_eof_on_both_sides_of_the_threshold() {
    const LIMIT: usize = 2 * 1024 * 1024;
    for n in [LIMIT, LIMIT + 1] {
        let mut data = vec![1; n];
        data[n - 1] = 2;
        let view = TensorView::new(Dtype::U8, vec![n], &data).unwrap();
        let bytes = serialize([("x", view)], None).unwrap();
        let mut model = NamedTempFile::new().unwrap();
        model.write_all(&bytes).unwrap();
        let file = SafeTensorFile::open(model.path()).unwrap();
        let cut = bytes.len() - 1;
        model.as_file().set_len(cut as u64).unwrap();

        let mut dst = vec![0; n];
        let result = file.load_into([Tensor("x", &mut dst)]);
        assert!(
            matches!(result, Err(SafeTensorError::IoError(e)) if e.kind() == ErrorKind::UnexpectedEof)
        );
        model
            .as_file()
            .write_all_at(&bytes[cut..], cut as u64)
            .unwrap();
        dst.fill(0);
        file.load_into([Tensor("x", &mut dst)]).unwrap();
        assert_eq!(dst, data);
    }
}
