# byte-mover

An internal Rust crate for moving bytes between files and memory on Unix.

## Planned transfers

The Python bindings use `transfer` for loading, prefetching and saving.
The caller splits the work into file ranges and supplies a `Source` and a
`Sink`. Workers claim ranges from the `Plan`. A sink can read directly into
its destination or use a staging buffer from a shared `SlabPool`.
When a copy runs asynchronously, the pool waits for its `Fence` before
reusing the buffer.

## Queued reads

Queue reads on a long-lived `Mover` and collect each result by ID as it
finishes. Any thread can submit reads or collect results. The caller handles
file formats, caches and devices.

For example, a model can load a few rows of expert weights into existing
cache slots as it needs them. Keep the file open and the destination valid
and exclusively available to the read until you collect its result or drop
the mover.

```rust
use byte_mover::{Mover, Read};
use std::os::fd::AsRawFd;

let file = std::fs::File::open("model.safetensors")?;
let mut record = vec![0u8; 4096];
let mover = Mover::threads(8)?;
let read = Read {
    id: 7,
    fd: file.as_raw_fd(),
    offset: 1 << 20,
    dst: record.as_mut_ptr(),
    len: record.len(),
};
// SAFETY: `record` and `file` outlive the read, which is reaped below
unsafe { mover.submit(read) };
let done = mover.wait_done().expect("one read is pending");
assert_eq!(done.id, 7);
done.result?;
```

### Backends

- `Mover::threads(n)` runs `pread` on `n` worker threads.
- `Mover::rings(n, depth)` runs one io_uring per worker, each with up to
  `depth` reads in flight. This backend is available on Linux with the default
  `io-uring` feature. If the kernel refuses to create a ring, callers can
  fall back to `Mover::threads`. Registering a buffer lets the kernel reuse
  its pinned pages across reads.

## Status

This crate can be built and tested independently of Python and the
safetensors format. It is unpublished and its API may change without notice.
