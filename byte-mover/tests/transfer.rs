#![cfg(unix)]

use std::{
    fs::File,
    io::{self, Write},
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use byte_mover::transfer::{
    CHUNK_SIZE, Error, Fence, FileSource, Plan, ReadAt, Sink, Source, Staged,
    pool::{Slab, SlabPool},
    read, transfer,
};

fn file(name: &str, bytes: &[u8]) -> Arc<File> {
    let path = std::env::temp_dir().join(format!("byte_mover_{name}_{}", std::process::id()));
    let mut file = File::options()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    std::fs::remove_file(path).unwrap();
    file.write_all(bytes).unwrap();
    Arc::new(file)
}

#[test]
fn empty_reads_need_no_destination() {
    let source = file("empty", &[]);
    // SAFETY: there are no bytes to write, even at the largest file offset.
    unsafe {
        read(source.clone(), 0, &[], 0).unwrap();
        read(source, usize::MAX, &[(0..0, 0)], 1).unwrap();
    }
}

#[test]
fn read_ranges_across_chunks() {
    let offset = 4099;
    let len = CHUNK_SIZE.get() + 13;
    let data: Vec<u8> = (0..offset + len).map(|i| (i % 251) as u8).collect();
    let source = file("chunks", &data);
    let mut output = Vec::<u8>::with_capacity(len);
    let base = output.as_mut_ptr() as u64;
    let ranges = [(0..3, base), (3..3, 0), (3..len, base + 3)];
    // SAFETY: the two nonempty ranges partition the reserved storage. A
    // successful read initializes both before returning.
    unsafe {
        read(source.clone(), offset, &ranges, 4).unwrap();
        output.set_len(len);
    }
    assert_eq!(output, &data[offset..]);

    let mut rows = [0xAA; 12];
    let base = rows.as_mut_ptr() as u64;
    let ranges = [(5..9, base), (len - 4..len, base + 8)];
    // SAFETY: disjoint, exclusive destinations in the first and last four bytes.
    unsafe { read(source, offset, &ranges, 2) }.unwrap();
    assert_eq!(&rows[..4], &output[5..9]);
    assert_eq!(&rows[4..8], &[0xAA; 4]);
    assert_eq!(&rows[8..], &output[len - 4..]);
}

#[test]
fn eof_stops_before_the_next_range() {
    let source = file("short", b"abcde");
    let mut output = [0xAA; 6];
    let base = output.as_mut_ptr() as u64;
    let ranges = [(0..2, base), (4..6, base + 2), (8..10, base + 4)];
    // SAFETY: each two-byte destination is a distinct part of output.
    let result = unsafe { read(source, 0, &ranges, 1) };
    assert!(matches!(result, Err(Error::Io(e)) if e.kind() == io::ErrorKind::UnexpectedEof));
    assert_eq!(&output[..2], b"ab");
    assert_eq!(&output[4..], &[0xAA; 2]);
}

#[test]
fn buffered_reads_fill_uninitialized_memory_at_large_offsets() {
    use std::os::unix::fs::FileExt;

    let file = file("sparse", &[]);
    let offset = (1_u64 << 31) + 3;
    file.write_all_at(b"data", offset).unwrap();
    let source = FileSource::new(file, Some(false), false);
    let reader = source.unstaged().unwrap();
    let mut dst = [std::mem::MaybeUninit::uninit(); 4];
    reader.read_at_uninit(offset, &mut dst).unwrap();
    // SAFETY: the buffered file read initialized all four bytes.
    assert_eq!(dst.map(|b| unsafe { b.assume_init() }), *b"data");
    assert_eq!(
        reader
            .read_at_uninit(offset + 1, &mut dst)
            .unwrap_err()
            .kind(),
        io::ErrorKind::UnexpectedEof
    );
    // SAFETY: the earlier successful read initialized these bytes, and the
    // short read cannot leave any of them uninitialized.
    assert_eq!(dst.map(|b| unsafe { b.assume_init() }), *b"ataa");
}

#[test]
fn unaligned_reads_fit_in_an_exact_size_slab() {
    let file = file("exact_slab", &[7; 4097]);
    let pool = SlabPool::host(1, 4096);
    let source = FileSource::new(file, Some(true), pool.aligned());
    let empty = source.fill(8193..8193, pool.acquire().unwrap()).unwrap();
    assert!(empty.bytes().is_empty());
    drop(empty);
    let too_large = source.fill(0..4097, pool.acquire().unwrap());
    assert!(matches!(too_large, Err(Error::Io(e)) if e.kind() == io::ErrorKind::InvalidInput));
    let staged = source.fill(1..4097, pool.acquire().unwrap()).unwrap();
    assert_eq!(staged.bytes(), &[7; 4096]);
}

struct Bytes(&'static [u8]);

// SAFETY: uses the default read_at_uninit.
unsafe impl ReadAt for Bytes {
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let start = offset as usize;
        dst.copy_from_slice(&self.0[start..start + dst.len()]);
        Ok(())
    }
}

impl Source for Bytes {
    fn unstaged(&self) -> Option<&dyn ReadAt> {
        Some(self)
    }

    fn fill(&self, file: Range<u64>, mut slab: Slab) -> Result<Staged, Error> {
        let len = (file.end - file.start) as usize;
        self.read_at(file.start, &mut slab[1..1 + len])?;
        Ok(Staged::new(slab, 1, file))
    }
}

#[derive(Default)]
struct Output {
    bytes: Mutex<[u8; 8]>,
    stopped: AtomicBool,
}

impl Sink for Output {
    fn pull(&self, file: &Range<u64>, from: &dyn ReadAt) -> Result<bool, Error> {
        // Only the first chunk can be read directly.
        if file.start != 0 {
            return Ok(false);
        }
        from.read_at(0, &mut self.bytes.lock().unwrap()[..file.end as usize])?;
        Ok(true)
    }

    fn drain(&self, staged: Staged) -> Result<(), Error> {
        let file = staged.file();
        self.bytes.lock().unwrap()[file.start as usize..file.end as usize]
            .copy_from_slice(staged.bytes());
        Ok(())
    }

    fn stop(&self) {
        self.stopped.store(true, Ordering::Relaxed);
    }
}

#[test]
fn direct_and_staged_chunks_leave_gaps_untouched() {
    let plan = Plan::new(Box::new([0..2, 3..5, 6..8]));
    let pool = SlabPool::host(1, 3);
    let out = Output::default();
    transfer(plan, &Bytes(b"abcdefgh"), &out, &pool, 3).unwrap();
    assert_eq!(*out.bytes.lock().unwrap(), *b"ab\0de\0gh");
    assert!(!out.stopped.load(Ordering::Relaxed));
}

#[test]
fn a_stopped_plan_does_not_complete() {
    let plan = Plan::new(Box::new([0..1, 1..2]));
    plan.stop();
    let out = Output::default();
    let result = transfer(plan, &Bytes(b"ab"), &out, &SlabPool::host(1, 3), 1);
    assert!(matches!(result, Err(Error::Stopped)));
    assert_eq!(*out.bytes.lock().unwrap(), [0; 8]);
}

#[test]
fn cancellation_stops_workers_without_hiding_a_failure() {
    struct Cancel;
    impl Source for Cancel {
        fn fill(&self, _: Range<u64>, _: Slab) -> Result<Staged, Error> {
            Err(Error::Stopped)
        }
    }

    let plan = Plan::new(Box::new([0..1, 1..2]));
    let out = Output::default();
    let pool = SlabPool::host(1, 2);
    byte_mover::transfer::work(&plan, &Cancel, &out, &pool);
    assert!(plan.stopped());
    assert!(out.stopped.load(Ordering::Relaxed));
    assert!(plan.error().is_none());
    // Another worker can still report a failure after cancellation.
    plan.fail(Error::Io(io::ErrorKind::UnexpectedEof.into()));
    let result = transfer(plan, &Cancel, &out, &pool, 1);
    assert!(matches!(result, Err(Error::Io(e)) if e.kind() == io::ErrorKind::UnexpectedEof));
}

#[cfg(target_os = "linux")]
#[test]
fn buffered_host_writes_preserve_order_across_many_slices() {
    use byte_mover::transfer::write;
    use std::os::unix::fs::PermissionsExt;

    let path = std::env::temp_dir().join(format!("byte_mover_host_{}", std::process::id()));
    File::create_new(&path).unwrap();
    let bytes: Vec<_> = (0..2 * libc::UIO_MAXIOV + 3).map(|i| i as u8).collect();
    let parts = bytes.chunks(1).flat_map(|part| [part, &[]]);
    write(&path, parts, None).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), bytes);

    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
    write(&path, [b"".as_slice()], Some(false)).unwrap();
    let saved = std::fs::metadata(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(saved.len(), 0);
    assert_eq!(saved.permissions().mode() & 0o777, 0o640);
}

#[cfg(target_os = "linux")]
#[test]
fn direct_host_writes_handle_empty_and_unaligned_files() {
    use byte_mover::{DIRECT_ALIGN, transfer::write};

    let path = std::env::temp_dir().join(format!("byte_mover_direct_host_{}", std::process::id()));
    File::create_new(&path).unwrap();
    let bytes = [7; DIRECT_ALIGN + 1];
    for len in [bytes.len(), 1, 0] {
        write(&path, [&bytes[..len]], Some(true)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), &bytes[..len]);
    }
    std::fs::remove_file(path).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn host_and_device_parts_share_chunks() {
    use byte_mover::transfer::{Region, write_with_devices};

    let path = std::env::temp_dir().join(format!("byte_mover_mixed_{}", std::process::id()));
    File::create_new(&path).unwrap();
    let mut device = vec![0; CHUNK_SIZE.get()];
    device[..3].copy_from_slice(b"abc");
    device[CHUNK_SIZE.get() - 3..].copy_from_slice(b"xyz");
    let regions = [
        Region::Host(b"hdr"),
        Region::Host(b""),
        Region::Device {
            input: device.as_slice(),
            len: device.len(),
        },
        Region::Host(b"host"),
        Region::Device {
            input: b"!",
            len: 1,
        },
    ];
    write_with_devices(&path, regions, Some(false), None, |mut slab, copies| {
        for copy in copies {
            let src = &copy.input[copy.offset..][..copy.dst.len()];
            slab[copy.dst.clone()].copy_from_slice(src);
        }
        Ok(slab)
    })
    .unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(&bytes[..3], b"hdr");
    assert_eq!(bytes[3..][..device.len()], device);
    assert_eq!(&bytes[3 + device.len()..], b"host!");
}

#[cfg(target_os = "linux")]
#[test]
fn failed_sources_leave_the_destination_intact() {
    use byte_mover::transfer::write_file;

    struct FailFirst(Mutex<Option<Error>>);

    impl Source for FailFirst {
        fn fill(&self, file: Range<u64>, slab: Slab) -> Result<Staged, Error> {
            if let Some(error) = self.0.lock().unwrap().take() {
                return Err(error);
            }
            Bytes(b"new").fill(file, slab)
        }
    }

    let path = std::env::temp_dir().join(format!("byte_mover_save_{}", std::process::id()));
    let pool = SlabPool::host(1, 4);
    for errno in [None, Some(libc::EINVAL), Some(libc::EPERM)] {
        File::create_new(&path).unwrap().write_all(b"old").unwrap();
        let error = errno.map_or(Error::Stopped, |n| io::Error::from_raw_os_error(n).into());
        let from = FailFirst(Mutex::new(Some(error)));
        let result = write_file(&path, 3, &from, &pool, 1, Some(false));
        let saved = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(saved, b"old", "{errno:?} returned {result:?}");
        match errno {
            None => assert!(matches!(result, Err(Error::Stopped))),
            Some(n) => assert!(matches!(result, Err(Error::Io(e)) if e.raw_os_error() == Some(n))),
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn file_writes_replace_the_destination_without_padding() {
    use byte_mover::transfer::write_file;

    let path = std::env::temp_dir().join(format!("byte_mover_replace_{}", std::process::id()));
    let bytes = [7; 4096];
    let from = FileSource::new(file("write_input", &bytes), Some(false), false);
    let pool = SlabPool::host(1, bytes.len());
    for direct in [Some(true), Some(false), None] {
        for len in [3, bytes.len()] {
            File::create_new(&path).unwrap().write_all(b"old").unwrap();
            let result = write_file(&path, len as u64, &from, &pool, 1, direct);
            let saved = std::fs::read(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            result.unwrap();
            assert_eq!(saved, &bytes[..len], "{direct:?}, {len} bytes");
        }
    }
}

struct FailOnce(AtomicUsize);

impl Fence for FailOnce {
    fn wait(&self) -> Result<(), Error> {
        if self.0.fetch_add(1, Ordering::Relaxed) == 0 {
            return Err(io::Error::other("copy failed").into());
        }
        Ok(())
    }
}

#[test]
fn a_failed_fence_stops_the_first_staged_chunk() {
    let pool = SlabPool::host(1, 3);
    let fence = Arc::new(FailOnce(AtomicUsize::new(0)));
    pool.acquire().unwrap().release_after(fence.clone());
    let plan = Plan::new(Box::new([0..2, 3..5, 6..8]));
    let out = Output::default();
    let result = transfer(plan, &Bytes(b"abcdefgh"), &out, &pool, 1);
    assert!(matches!(result, Err(Error::Io(e)) if e.to_string() == "copy failed"));
    assert_eq!(*out.bytes.lock().unwrap(), *b"ab\0\0\0\0\0\0");
    assert!(out.stopped.load(Ordering::Relaxed));

    // The failed wait must leave the fence on the slab for the next user.
    assert_eq!(fence.0.load(Ordering::Relaxed), 1);
    drop(pool.acquire().unwrap());
    drop(pool.acquire().unwrap());
    assert_eq!(fence.0.load(Ordering::Relaxed), 2);
}
