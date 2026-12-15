#[cfg(unix)]
mod cuda;
#[cfg(unix)]
mod cuda_memory;
#[cfg(any(unix, windows))]
mod file;
#[cfg(unix)]
mod loader;
#[cfg(any(unix, windows))]
mod memory;
#[cfg(any(unix, windows))]
mod pool;
#[cfg(all(unix, target_endian = "little"))]
mod read;
#[cfg(any(unix, windows))]
mod reader;
#[cfg(target_os = "linux")]
mod save;
#[cfg(any(unix, windows))]
mod transfer;
#[cfg(all(unix, target_endian = "little"))]
pub use read::read;
#[cfg(target_os = "linux")]
pub use save::{Location, save};
#[cfg(any(unix, windows))]
pub use {
    memory::Span,
    reader::{Reader, Request, Target},
};
#[cfg(unix)]
pub use {
    cuda_memory::available,
    loader::{Feed, Loader, LoaderError, TensorIter},
};

// What the engine can't offer on this platform yet: stubs that fail cleanly.
// On Windows, `Span`, `Reader`, `Request` and `Target` are the real ones.
#[cfg(not(unix))]
mod windows;
#[cfg(not(any(unix, windows)))]
pub use windows::*;
#[cfg(windows)]
pub use windows::{Feed, Loader, LoaderError, TensorIter, available};
