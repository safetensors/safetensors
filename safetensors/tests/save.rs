#![cfg(all(target_os = "linux", feature = "byte-mover"))]

use std::{borrow::Cow, cell::Cell, collections::HashMap, fs, rc::Rc};

use safetensors::{
    Dtype,
    LoadRequest::Tensor,
    SafeTensorError, SafeTensorFile, View, save_file, serialize,
    tensor::{TensorView, file_layout},
};
use tempfile::tempdir;

#[test]
fn layout_and_bytes_match_serialize() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    let scalar = 7f32.to_le_bytes();
    let views = vec![
        ("b", TensorView::new(Dtype::U8, vec![3], b"abc").unwrap()),
        ("", TensorView::new(Dtype::U8, vec![1], b"x").unwrap()),
        ("z", TensorView::new(Dtype::F32, vec![], &scalar).unwrap()),
        ("a", TensorView::new(Dtype::U8, vec![0, 3], &[]).unwrap()),
        (
            "packed",
            TensorView::new(Dtype::F4, vec![2], &[0x45]).unwrap(),
        ),
    ];
    let metadata = Some(HashMap::from([("key".to_owned(), "value".to_owned())]));
    for views in [vec![], views] {
        let layout = save_file(views.clone(), metadata.clone(), &path).unwrap();
        assert_eq!(
            layout,
            file_layout(views.clone(), metadata.clone()).unwrap()
        );
        assert_eq!(
            fs::read(&path).unwrap(),
            serialize(views.clone(), metadata.clone()).unwrap()
        );
        let file = SafeTensorFile::open(&path).unwrap();
        assert_eq!(file.metadata().metadata(), &metadata);
        for (name, view) in views {
            let mut dst = vec![0; view.data().len()];
            file.load_into([Tensor(name, &mut dst)]).unwrap();
            assert_eq!(dst, view.data());
        }
    }
}

struct Owned {
    len: usize,
    bytes: Rc<Cell<Option<Vec<u8>>>>,
}

impl Owned {
    fn new(len: usize, bytes: Vec<u8>) -> Self {
        Self {
            len,
            bytes: Rc::new(Cell::new(Some(bytes))),
        }
    }
}

impl View for Owned {
    fn dtype(&self) -> Dtype {
        Dtype::U8
    }
    fn shape(&self) -> &[usize] {
        std::slice::from_ref(&self.len)
    }
    fn data_len(&self) -> usize {
        self.len
    }
    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Owned(self.bytes.take().unwrap())
    }
}

#[test]
fn owned_buffer_spans_multiple_chunks() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    let mut bytes = vec![0u8; (32 << 20) + 127];
    for (i, row) in bytes.chunks_mut(4096).enumerate() {
        row[..4].copy_from_slice(&(i as u32).to_le_bytes());
    }
    let expected = TensorView::new(Dtype::U8, vec![bytes.len()], &bytes).unwrap();
    let saved = save_file(
        [("large", Owned::new(bytes.len(), bytes.clone()))],
        None,
        &path,
    )
    .unwrap();
    assert_eq!(saved.data_len, bytes.len());
    assert_eq!(
        fs::read(&path).unwrap(),
        serialize([("large", expected)], None).unwrap()
    );
    let file = SafeTensorFile::open(&path).unwrap();
    let mut dst = vec![0; bytes.len()];
    file.load_into([Tensor("large", &mut dst)]).unwrap();
    assert_eq!(dst, bytes);
}

#[test]
fn invalid_inputs_fail_before_file_io() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    fs::write(&path, b"keep").unwrap();
    for bytes in [vec![], vec![1, 2]] {
        for path in [&path, &dir.path().join("missing/model")] {
            let err = save_file(
                [
                    ("a", Owned::new(1, vec![1])),
                    ("b", Owned::new(1, bytes.clone())),
                ],
                None,
                path,
            )
            .unwrap_err();
            assert!(matches!(err, SafeTensorError::InvalidTensorView(_, _, n) if n == bytes.len()));
        }
    }
    let byte = TensorView::new(Dtype::U8, vec![1], b"x").unwrap();
    for invalid in [
        vec![("a", &byte), ("a", &byte)],
        vec![("__metadata__", &byte)],
    ] {
        assert!(matches!(
            save_file(invalid, None, &path),
            Err(SafeTensorError::TensorInvalidInfo)
        ));
    }
    assert_eq!(fs::read(&path).unwrap(), b"keep");
}

#[test]
fn header_and_data_length_overflow_before_reading_buffers() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("weights");
    for count in [8, 9] {
        let views = (0..count).map(|i| (i.to_string(), Owned::new(usize::MAX / 8, vec![])));
        assert!(matches!(
            save_file(views, None, &path),
            Err(SafeTensorError::ValidationOverflow)
        ));
    }
    assert!(!path.exists());
}

#[test]
fn output_error_preserves_the_destination() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("destination");
    fs::create_dir(&path).unwrap();
    let result = save_file(Vec::<(&str, TensorView)>::new(), None, &path);
    assert!(matches!(result, Err(SafeTensorError::IoError(_))));
    assert!(path.is_dir());
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
}
