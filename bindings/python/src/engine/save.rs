use std::{
    collections::{BTreeMap, btree_map::Entry},
    path::Path,
};

use super::{
    cuda::api,
    cuda_memory::{CudaCopy, CudaDevice, MAX_DEVICES, pinned_pool},
    transfer::{Error, Region, write_with_devices},
};
use crate::{Data, host_bytes};

pub(crate) fn save<'a>(
    path: &Path,
    header: &[u8],
    tensors: impl Iterator<Item = &'a Data>,
    direct: Option<bool>,
) -> Result<(), Error> {
    let mut devices = BTreeMap::new();
    let mut pool = None;
    let mut parts = vec![Region::Host(header)];
    for tensor in tensors {
        let part = match tensor {
            Data::Host(buffer) => Region::Host(host_bytes(buffer)),
            Data::Cuda {
                ptr,
                len,
                device,
                owner,
            } => {
                if !(0..MAX_DEVICES as i32).contains(device) {
                    return Err(Error::Other(format!("invalid CUDA device {device}").into()));
                }
                if *len == 0 {
                    continue;
                }
                if *ptr == 0 || ptr.checked_add(*len as u64).is_none() {
                    return Err(Error::Other("invalid CUDA address".into()));
                }
                if let Entry::Vacant(entry) = devices.entry(*device) {
                    let cuda =
                        api().ok_or_else(|| Error::Other("no CUDA runtime is loaded".into()))?;
                    entry.insert(CudaDevice::new(cuda, *device)?);
                    if pool.is_none() {
                        pool = Some(cuda.with_device(*device, |_| pinned_pool(cuda))?);
                    }
                }
                Region::Device {
                    input: (*device, *ptr, owner),
                    len: *len,
                }
            }
        };
        parts.push(part);
    }
    write_with_devices(path, parts, direct, pool, |mut slab, copies| {
        for (id, device) in &devices {
            let batch: Vec<_> = copies
                .iter()
                .filter_map(|copy| {
                    let (device, ptr, owner) = *copy.input;
                    (device == *id).then(|| CudaCopy {
                        src: ptr + copy.offset as u64,
                        owner,
                        dst: copy.dst.clone(),
                    })
                })
                .collect();
            if !batch.is_empty() {
                // SAFETY: TensorSpec::cuda keeps each device range readable
                // through its owner. The writer clips copies to disjoint ranges
                // of this slab and to the length of each input.
                slab = unsafe { device.gather(slab, &batch)? };
            }
        }
        Ok(slab)
    })
}
