//! Build the prefetch plan and translate the allocating stream into a fence.
//! The workers and ownership of outstanding destinations live in byte-mover.

use std::{fs::File, sync::Arc};

use safetensors::slice::StridedCopy;

use super::{
    cuda::{CudaApi, api},
    cuda_memory::{CudaDevice, CudaEvent, MAX_DEVICES, pinned_pool},
    layout::load_plan,
    memory::Span,
    transfer::{CHUNK_SIZE, Error, Fence},
};
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use super::{
    memory::Host,
    pool::{SLAB_SIZE, SlabPool},
};
use crate::Place;

pub use byte_mover::transfer::loader::{Feed, Iter as TensorIter, Loader, LoaderError};

fn runtime() -> Result<&'static CudaApi, Error> {
    api().ok_or_else(|| {
        Error::Other(
            "no CUDA runtime is loaded in this process; import a CUDA-enabled \
             framework (torch) before calling prefetch()"
                .into(),
        )
    })
}

pub(crate) fn load<D: Send + 'static>(
    file: Arc<File>,
    direct: Option<bool>,
    in_file_offset: usize,
    place: Place,
    threads: usize,
    spans: Vec<Span>,
    strided_copies: Vec<Option<Vec<StridedCopy>>>,
) -> Result<Loader<D>, Error> {
    let plan = load_plan(spans, strided_copies, in_file_offset, CHUNK_SIZE);
    match place {
        Place::Cuda(device) => {
            let api = runtime()?;
            if !(0..MAX_DEVICES as i32).contains(&device) {
                return Err(Error::Other(
                    format!("device index {device} is out of range (0..{MAX_DEVICES})").into(),
                ));
            }
            let space = CudaDevice::new(api, device)?;
            let pool = api.with_device(device, |_| pinned_pool(api))?;
            Loader::start(file, direct, threads, plan, space, pool, move || {
                Ok(api.set_device(device)?)
            })
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        Place::Mps => {
            let slabs = threads.clamp(1, plan.chunk_count().max(1));
            let pool = SlabPool::host(slabs, SLAB_SIZE);
            Loader::start(file, direct, threads, plan, Host, pool, || Ok(()))
        }
    }
}

/// Newly allocated storage may still be in use on the allocating stream.
pub(crate) fn queued(place: Place, stream: u64) -> Result<Option<Arc<dyn Fence>>, Error> {
    match place {
        Place::Cuda(device) => Ok(Some(Arc::new(CudaEvent::record(
            runtime()?,
            device,
            stream as _,
        )?))),
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        Place::Mps => Ok(None),
    }
}
