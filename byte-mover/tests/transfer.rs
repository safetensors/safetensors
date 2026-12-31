#![cfg(unix)]

use std::{
    io,
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use byte_mover::transfer::{
    Error, Fence, Plan, ReadAt, Sink, Source, Staged,
    pool::{Slab, SlabPool},
    transfer,
};

struct Bytes(&'static [u8]);

impl ReadAt for Bytes {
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
