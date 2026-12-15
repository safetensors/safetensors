use std::fmt::Display;
use std::fs::File;
use std::marker::PhantomData;
use std::sync::Arc;

#[cfg(windows)]
use super::Span;

#[cfg(not(windows))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

pub struct TensorIter<D>(PhantomData<D>);

impl<D> Iterator for TensorIter<D> {
    type Item = Result<(usize, D), LoaderError>;
    fn next(&mut self) -> Option<Self::Item> {
        None
    }
}

#[derive(Debug)]
pub struct LoaderError;

impl Display for LoaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "prefetch loading is not supported on this platform")
    }
}

impl LoaderError {
    pub fn is_failure(&self) -> bool {
        false
    }
}

pub fn available() -> bool {
    false
}

pub struct Loader<D>(PhantomData<D>);

pub struct Feed<D>(PhantomData<D>);

impl<D> Feed<D> {
    #[allow(clippy::type_complexity)]
    pub fn provide(
        &self,
        dsts: Vec<(u64, D)>,
        _stream: u64,
    ) -> Result<(), (LoaderError, Vec<(u64, D)>)> {
        Err((LoaderError, dsts))
    }

    pub fn provided(&self) -> usize {
        0
    }

    pub fn scheduled(&self) -> usize {
        0
    }

    pub fn stopped(&self) -> bool {
        true
    }

    pub fn fail(&self, _reason: String) {}

    pub fn wait_scheduled(&self, _scheduled: usize) {}

    pub fn stop(&self) {}

    pub fn halt(&self) {}

    pub fn close(&self) -> Vec<D> {
        Vec::new()
    }
}

impl<D> Loader<D> {
    pub fn load(
        _file: Arc<File>,
        _direct: Option<bool>,
        _in_file_offset: usize,
        _device: i32,
        _threads: usize,
        _spans: Vec<Span>,
        _strided_copies: Vec<Option<Vec<safetensors::slice::StridedCopy>>>,
    ) -> Result<Self, LoaderError> {
        Err(LoaderError)
    }

    pub fn load_host(
        _file: Arc<File>,
        _direct: Option<bool>,
        _in_file_offset: usize,
        _threads: usize,
        _spans: Vec<Span>,
        _strided_copies: Vec<Option<Vec<safetensors::slice::StridedCopy>>>,
    ) -> Result<Self, LoaderError> {
        Err(LoaderError)
    }

    pub fn feed(&self) -> Feed<D> {
        Feed(PhantomData)
    }

    pub fn take_tensor(&self, _idx: usize) -> Result<D, LoaderError> {
        Err(LoaderError)
    }

    pub fn close(&self) -> Vec<D> {
        Vec::new()
    }

    pub fn iter(&self) -> TensorIter<D> {
        TensorIter(PhantomData)
    }
}
