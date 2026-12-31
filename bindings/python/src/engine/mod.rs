#[cfg(unix)]
mod cuda;
#[cfg(unix)]
mod cuda_memory;
#[cfg(unix)]
mod layout;
#[cfg(unix)]
mod loader;
#[cfg(target_os = "linux")]
mod save;

#[cfg(unix)]
use byte_mover::transfer::{self, memory, pool};

#[cfg(all(unix, target_endian = "little"))]
pub use byte_mover::transfer::read;
#[cfg(target_os = "linux")]
pub use save::{Location, save};
#[cfg(unix)]
pub(crate) use {
    cuda_memory::{available, reader_device},
    loader::{Feed, Loader, LoaderError, TensorIter, load, queued},
    memory::Span,
};

#[cfg(not(unix))]
mod windows;
#[cfg(not(unix))]
pub use windows::*;
