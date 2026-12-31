# byte-mover

An internal Rust crate for moving bytes between files and memory on Unix.

## Planned transfers

For a parallel read into host memory, `transfer::read` takes a file, an
offset, sorted pairs of byte ranges and destination addresses, and a
thread count. Ranges are relative to the offset. The caller must keep the
destinations writable and exclusive until the function returns. A failed
read can leave them partially written.

The Python bindings use the same transfer loop for loading, prefetching
and saving. A `LoadPlan` groups adjacent spans into chunks of up to 16 MiB
without reading across gaps. Strided copies describe rows in bytes, so
the caller handles shapes, dtypes and slicing.

The caller splits the work into file ranges and supplies a `Source` and a
`Sink`. Workers claim ranges from the `Plan`. A sink can read directly into
its destination or use a staging buffer from a shared `SlabPool`.
When a copy runs asynchronously, the pool waits for its `Fence` before
reusing the buffer. If completion can never be established, `Slab::retire`
keeps that buffer out of circulation. A pool with no usable slabs left
returns an error to all waiters.

For prefetching, `transfer::loader::Loader` starts workers for a `LoadPlan`.
Its `Feed` accepts batches of destination addresses and owners in plan order.
Workers wait for each batch's optional readiness fence before writing.
`take` and iteration return each owner once, after its copies complete.
For synchronous transfers the last worker releases the loader's reference
to the staging pool, even when some destinations have yet to be taken.
Closing stops the workers, waits for copies in flight and returns the owners
still held. A worker can request a stop with `halt` or defer `close` to the
last worker. Neither call joins the worker itself. If completion cannot be
confirmed, the loader keeps the staging pool and outstanding owners alive
indefinitely.

`FileSource` reads from a file. On Linux, `transfer::write_file` saves a
complete file and replaces an existing destination only on success. Its
`Source` must fill every byte of each requested range, including on retry.
`transfer::write` accepts host buffers in file order. The Python bindings
use the same writer via `transfer::write_with_devices` to mix host
and device inputs. The device callback owns the slab until the copies
finish. If it cannot confirm completion, it retains the affected inputs
and retires the slab.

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
