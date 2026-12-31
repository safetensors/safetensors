use super::*;
use crate::transfer::Staged;
use std::{sync::mpsc, thread, time::Duration};

const TIMEOUT: Duration = Duration::from_secs(5);

struct Gate(mpsc::Sender<()>, Mutex<mpsc::Receiver<()>>);

impl Fence for Gate {
    fn wait(&self) -> Result<(), Error> {
        self.0.send(()).unwrap();
        self.1.lock().unwrap().recv_timeout(TIMEOUT).unwrap();
        Ok(())
    }
}

fn gate() -> (Arc<Gate>, mpsc::Receiver<()>, mpsc::Sender<()>) {
    let (entered, blocked) = mpsc::channel();
    let (release, resume) = mpsc::channel();
    (
        Arc::new(Gate(entered, Mutex::new(resume))),
        blocked,
        release,
    )
}

struct Ready;

impl Fence for Ready {
    fn wait(&self) -> Result<(), Error> {
        Ok(())
    }
}

struct Copy(Arc<dyn Fence>);

impl Scatter for Copy {
    unsafe fn scatter(
        &self,
        staged: Staged,
        _: &[StridedCopy],
    ) -> Result<Option<Arc<dyn Fence>>, Error> {
        staged.into_slab().release_after(self.0.clone());
        Ok(Some(self.0.clone()))
    }
}

fn device(ready: Arc<dyn Fence>, copy: Arc<dyn Fence>) -> Device {
    Device {
        id: 0,
        pool: SlabPool::host(1, 64),
        space: Arc::new(Copy(copy)),
        ready,
    }
}

fn slot(addr: usize, device: Option<Device>) -> Read<Arc<()>> {
    Read {
        file: 0,
        offset: 0,
        addr,
        len: 4,
        owner: Arc::new(()),
        device,
    }
}

fn reader(direct: bool) -> Reader {
    Reader::new(vec![File::open("Cargo.toml").unwrap()], 1, direct).unwrap()
}

#[test]
fn independent_reads_progress_and_concurrent_closers_wait() {
    for direct in [false, true] {
        let mut host = [0u8; 4];
        let reader = reader(direct);
        let (ready, blocked, release) = gate();
        let gpu = device(ready, Arc::new(Ready));
        let first = reader.reserve(vec![slot(42, Some(gpu.clone()))]).unwrap();
        // SAFETY: Copy only simulates a device address and never dereferences it.
        let first = unsafe { first.submit() };
        blocked.recv_timeout(TIMEOUT).unwrap();
        assert!(!first.done());
        assert!(reader.reserve(vec![slot(41, Some(gpu.clone()))]).is_err());
        assert!(reader.reserve(vec![slot(46, Some(gpu))]).is_ok());
        let second = reader
            .reserve(vec![slot(host.as_mut_ptr() as usize, None)])
            .unwrap();
        // SAFETY: host stays exclusively writable until wait, and outlives the reader.
        let second = unsafe { second.submit() };
        second.wait().unwrap();
        assert_eq!(&host, &include_bytes!("../../../Cargo.toml")[..4]);
        thread::scope(|s| {
            let (closed, shutdown) = mpsc::channel();
            for _ in 0..2 {
                let closed = closed.clone();
                let r = &reader;
                s.spawn(move || {
                    r.close().unwrap();
                    closed.send(()).unwrap();
                });
            }
            assert!(shutdown.recv_timeout(Duration::from_millis(50)).is_err());
            release.send(()).unwrap();
            for _ in 0..2 {
                shutdown.recv_timeout(TIMEOUT).unwrap();
            }
        });
        assert!(first.done());
        first.wait().unwrap();
        assert!(reader.reserve(Vec::<Read<()>>::new()).is_err());
    }
}

struct Partial(AtomicBool);

impl Fence for Partial {
    fn check_submission(&self) -> Result<(), Error> {
        Err(Error::Other("partial copy".into()))
    }
    fn wait(&self) -> Result<(), Error> {
        self.0.store(true, Ordering::Relaxed);
        Ok(())
    }
}

struct Panics;

impl Fence for Panics {
    fn wait(&self) -> Result<(), Error> {
        panic!("injected wait failure")
    }
}

#[test]
fn failed_batch_drains_later_copies_and_keeps_only_unconfirmed_ranges() {
    let reader = reader(false);
    let (pending, blocked, release) = gate();
    let partial = Arc::new(Partial(AtomicBool::new(false)));
    let device_slot = |addr, copy| slot(addr, Some(device(Arc::new(Ready), copy)));
    let first = device_slot(4, partial.clone());
    let confirmed = Arc::downgrade(&first.owner);
    let second = device_slot(8, Arc::new(Panics));
    let uncertain = Arc::downgrade(&second.owner);
    let pool = Arc::downgrade(&second.device.as_ref().unwrap().pool);
    let batch = reader
        .reserve(vec![first, second, device_slot(12, pending)])
        .unwrap();
    // SAFETY: Copy never dereferences its simulated device addresses.
    let request = unsafe { batch.submit() };
    blocked.recv_timeout(TIMEOUT).unwrap();
    assert!(partial.0.load(Ordering::Relaxed));
    assert!(confirmed.upgrade().is_some());
    assert!(!request.done());
    thread::scope(|s| {
        let (done, result) = mpsc::channel();
        let request = request.clone();
        s.spawn(move || done.send(request.wait()).unwrap());
        assert!(result.recv_timeout(Duration::from_millis(50)).is_err());
        release.send(()).unwrap();
        assert_eq!(
            result
                .recv_timeout(TIMEOUT)
                .unwrap()
                .unwrap_err()
                .to_string(),
            "partial copy"
        );
    });
    assert!(request.done());
    assert!(confirmed.upgrade().is_none());
    assert!(
        reader
            .reserve(vec![device_slot(4, Arc::new(Ready))])
            .is_ok()
    );
    assert!(
        reader
            .reserve(vec![device_slot(8, Arc::new(Ready))])
            .is_err()
    );
    reader.close().unwrap();
    assert_eq!(request.wait().unwrap_err().to_string(), "partial copy");
    assert!(uncertain.upgrade().is_some());
    assert!(pool.upgrade().is_some());
}

#[test]
fn interrupted_dispatch_keeps_accepted_outputs_alive() {
    let reader = reader(false);
    let (ready, blocked, release) = gate();
    let device = device(ready, Arc::new(Ready));
    let first = slot(4, Some(device.clone()));
    let owner = Arc::downgrade(&first.owner);
    let mut batch = reader.reserve(vec![first, slot(8, Some(device))]).unwrap();
    Arc::get_mut(&mut batch.pending).unwrap().slots[1].read.file = usize::MAX;
    // SAFETY: the injected failure never submits a bad job. Copy simulates the destination.
    let request = unsafe { batch.submit() };
    blocked.recv_timeout(TIMEOUT).unwrap();
    assert!(!request.done());
    assert!(owner.upgrade().is_some());
    release.send(()).unwrap();
    drop(reader);
    assert!(request.done());
    assert!(request.wait().is_err());
    assert!(owner.upgrade().is_none());
}

#[test]
fn a_panicking_dependency_does_not_stop_the_worker() {
    let reader = reader(false);
    for (addr, ready, expect_error) in [
        (4, Arc::new(Panics) as Arc<dyn Fence>, true),
        (8, Arc::new(Ready), false),
    ] {
        let batch = reader
            .reserve(vec![slot(addr, Some(device(ready, Arc::new(Ready))))])
            .unwrap();
        // SAFETY: Copy never touches the simulated device address.
        let request = unsafe { batch.submit() };
        assert_eq!(request.wait().is_err(), expect_error);
    }
    let again = |addr| slot(addr, Some(device(Arc::new(Ready), Arc::new(Ready))));
    assert!(reader.reserve(vec![again(4)]).is_err());
    assert!(reader.reserve(vec![again(8)]).is_ok());
}

#[test]
fn a_failed_read_does_not_finish_a_batch_with_a_pending_copy() {
    let reader = reader(false);
    let (copy, blocked, release) = gate();
    let mut short = device(Arc::new(Ready), Arc::new(Ready));
    short.pool = SlabPool::host(1, 2);
    let batch = reader
        .reserve(vec![
            slot(4, Some(short)),
            slot(8, Some(device(Arc::new(Ready), copy))),
        ])
        .unwrap();
    // SAFETY: neither simulated device dereferences a target address.
    let request = unsafe { batch.submit() };
    blocked.recv_timeout(TIMEOUT).unwrap();
    assert!(!request.done());
    release.send(()).unwrap();
    assert!(request.wait().is_err());
}

#[test]
fn close_waits_through_reservation_and_dispatch_or_cancellation() {
    for submit in [false, true] {
        let mut out = [0; 4];
        let reader = reader(false);
        let batch = reader
            .reserve(vec![slot(out.as_mut_ptr() as usize, None)])
            .unwrap();
        assert!(reader.close().is_err());
        thread::scope(|s| {
            let closer = s.spawn(|| reader.close());
            let until = std::time::Instant::now() + TIMEOUT;
            while reader.reserve(Vec::<Read<()>>::new()).is_ok() {
                assert!(std::time::Instant::now() < until);
                thread::yield_now();
            }
            assert!(!closer.is_finished());
            if submit {
                // SAFETY: out is exclusive through close, which drains this batch.
                let request = unsafe { batch.submit() };
                closer.join().unwrap().unwrap();
                assert!(request.done());
                request.wait().unwrap();
                assert_eq!(&out, &include_bytes!("../../../Cargo.toml")[..4]);
            } else {
                drop(batch);
                closer.join().unwrap().unwrap();
                assert_eq!(out, [0; 4]);
            }
        });
    }
}

#[test]
fn a_worker_cannot_join_itself_or_block_an_external_closer() {
    struct Close {
        reader: Arc<Reader>,
        gate: Arc<Gate>,
    }

    impl Fence for Close {
        fn wait(&self) -> Result<(), Error> {
            self.gate.wait()?;
            self.reader.close().unwrap_err();
            Ok(())
        }
    }

    for concurrent in [false, true] {
        let reader = Arc::new(reader(false));
        let (gate, entered, release) = gate();
        let ready = Arc::new(Close {
            reader: reader.clone(),
            gate,
        });
        let read = slot(4, Some(device(ready, Arc::new(Ready))));
        // SAFETY: the mock device never dereferences the destination.
        let request = unsafe { reader.reserve(vec![read]).unwrap().submit() };
        entered.recv_timeout(TIMEOUT).unwrap();
        thread::scope(|s| {
            let closer = concurrent.then(|| s.spawn(|| reader.close()));
            if concurrent {
                let until = std::time::Instant::now() + TIMEOUT;
                while reader.reserve(Vec::<Read<()>>::new()).is_ok() {
                    assert!(std::time::Instant::now() < until);
                    thread::yield_now();
                }
            }
            release.send(()).unwrap();
            request.wait().unwrap();
            if let Some(closer) = closer {
                closer.join().unwrap().unwrap();
            }
        });
        reader.close().unwrap();
    }
}

#[test]
fn the_last_reader_reference_can_belong_to_a_worker() {
    let reader = Arc::new(reader(false));
    let weak = Arc::downgrade(&reader);
    let (ready, entered, release) = gate();
    let read = Read {
        file: 0,
        offset: 0,
        addr: 4,
        len: 4,
        device: Some(device(ready, Arc::new(Ready))),
        owner: reader.clone(),
    };
    // SAFETY: the simulated device does not dereference the address.
    let request = unsafe { reader.reserve(vec![read]).unwrap().submit() };
    entered.recv_timeout(TIMEOUT).unwrap();
    drop(reader);
    release.send(()).unwrap();
    request.wait().unwrap();
    assert!(weak.upgrade().is_none());
}

#[test]
fn an_unconfirmed_copy_retains_its_buffers_and_only_its_destination() {
    struct Failure;
    impl Fence for Failure {
        fn wait(&self) -> Result<(), Error> {
            Err(Error::Stopped)
        }
    }

    let reader = reader(false);
    let destination = |addr, fence| slot(addr, Some(device(Arc::new(Ready), fence)));
    let read = destination(4, Arc::new(Failure));
    let owner = Arc::downgrade(&read.owner);
    let pool = Arc::downgrade(&read.device.as_ref().unwrap().pool);
    // SAFETY: the simulated device does not dereference the address.
    let request = unsafe { reader.reserve(vec![read]).unwrap().submit() };
    assert!(request.wait().is_err());
    assert!(
        reader
            .reserve(vec![destination(7, Arc::new(Ready))])
            .is_err()
    );
    assert!(
        reader
            .reserve(vec![destination(8, Arc::new(Ready))])
            .is_ok()
    );
    reader.close().unwrap();
    assert!(owner.upgrade().is_some() && pool.upgrade().is_some());
}
