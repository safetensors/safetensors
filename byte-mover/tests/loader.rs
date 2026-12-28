#![cfg(unix)]

use std::{
    fs::File,
    io::Write,
    num::NonZeroUsize,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};

use byte_mover::transfer::{
    Error, Fence, Staged,
    loader::{Feed, Loader, LoaderError},
    memory::{Host, LoadPlan, Scatter, Span, StridedCopy},
    pool::SlabPool,
};

fn file(name: &str, bytes: &[u8]) -> Arc<File> {
    let path =
        std::env::temp_dir().join(format!("byte_mover_loader_{name}_{}", std::process::id()));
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

fn plan(lengths: &[usize]) -> LoadPlan {
    let mut end = 0;
    let spans = lengths
        .iter()
        .map(|&len| {
            let start = end;
            end += len;
            Span { start, end }
        })
        .collect();
    LoadPlan::new(
        spans,
        vec![None; lengths.len()],
        0,
        NonZeroUsize::new(4).unwrap(),
    )
}

fn dst(len: usize) -> (u64, Vec<u8>) {
    let mut bytes = vec![0xa5; len];
    (bytes.as_mut_ptr() as u64, bytes)
}

fn host(name: &str, bytes: &[u8], lengths: &[usize], threads: usize) -> Loader<Vec<u8>> {
    Loader::start(
        file(name, bytes),
        Some(false),
        threads,
        plan(lengths),
        Host,
        SlabPool::host(1, 4),
        || Ok(()),
    )
    .unwrap()
}

#[test]
fn batches_can_be_retried_and_each_span_is_delivered_once() {
    let loader = host("batches", b"abcdefghi", &[2, 0, 5, 2], 2);
    let feed = loader.feed();
    // SAFETY: each address belongs to its own Vec of the planned length.
    unsafe { feed.provide(vec![dst(2), dst(0)], None) }.unwrap();
    // The empty span is ready even though the next batch shares the first chunk.
    assert!(loader.take(1).unwrap().is_empty());
    assert!(matches!(loader.take(4), Err(LoaderError::OutOfRange)));

    // SAFETY: the remaining spans have disjoint, owned destinations. The
    // extra entry must cause rejection before any address is published.
    let (err, mut retry) = unsafe { feed.provide(vec![dst(5), dst(2), dst(1)], None) }.unwrap_err();
    assert!(matches!(err, LoaderError::OutOfRange));
    assert_eq!(feed.provided(), 2);
    assert_eq!(retry.pop().unwrap().1, [0xa5]);
    // SAFETY: these are the original, still exclusively owned Vec allocations.
    unsafe { feed.provide(retry, None) }.unwrap();
    assert_eq!(feed.provided(), 4);
    assert_eq!(loader.take(2).unwrap(), b"cdefg");
    assert!(matches!(loader.take(2), Err(LoaderError::AlreadyDelivered)));
    let mut rest = loader.iter().collect::<Result<Vec<_>, _>>().unwrap();
    rest.sort_by_key(|(i, _)| *i);
    assert_eq!(rest, [(0, b"ab".to_vec()), (3, b"hi".to_vec())]);
    assert!(loader.iter().next().is_none());
    assert!(loader.close().is_empty());
}

#[test]
fn close_and_drop_stop_workers_waiting_for_the_rest_of_a_chunk() {
    for close in [true, false] {
        let loader = host("close", b"abcd", &[2, 2], 1);
        let feed = loader.feed();
        let mut iter = loader.iter();
        // SAFETY: the owned Vec covers the entire first span.
        unsafe { feed.provide(vec![dst(2)], None) }.unwrap();
        feed.wait_scheduled(0);
        assert_eq!(feed.scheduled(), 2);
        if close {
            assert_eq!(loader.close(), [vec![0xa5; 2]]);
        } else {
            drop(loader);
        }
        assert!(feed.stopped());
        assert!(matches!(iter.next(), Some(Err(LoaderError::Closed))));
        assert!(iter.next().is_none());
        assert!(feed.close().is_empty());
    }
}

#[test]
fn producer_failure_stops_the_schedule_and_preserves_the_first_error() {
    let loader = host("schedule", b"abcdefgh", &[4, 4], 1);
    let feed = loader.feed();
    feed.wait_scheduled(0);
    assert_eq!(feed.scheduled(), 1);
    // SAFETY: the owned Vec covers the entire first span.
    unsafe { feed.provide(vec![dst(4)], None) }.unwrap();
    feed.wait_scheduled(1);
    assert_eq!(feed.scheduled(), 2);
    assert_eq!(loader.take(0).unwrap(), b"abcd");
    feed.fail("allocation failed".into());
    feed.fail("later failure".into());
    feed.wait_scheduled(2);
    // The allocator closes on failure. A fresh iterator must still report
    // that failure even when it reaches a previously delivered span first.
    assert!(feed.close().is_empty());
    assert!(matches!(
        loader.iter().next(),
        Some(Err(LoaderError::WorkerFailed(reason))) if reason == "allocation failed"
    ));
    assert!(feed.stopped());
    assert!(matches!(
        loader.take(1),
        Err(LoaderError::WorkerFailed(reason)) if reason == "allocation failed"
    ));
}

#[test]
fn unexpected_eof_returns_the_owner_only_on_close() {
    let loader = host("eof", b"abcd", &[4, 4, 4], 1);
    let feed = loader.feed();
    // SAFETY: both Vecs cover their spans, including the missing bytes.
    unsafe { feed.provide(vec![dst(4), dst(4)], None) }.unwrap();
    assert!(matches!(loader.take(1), Err(LoaderError::WorkerFailed(_))));
    // A producer finishing the next batch must not mask the read error or
    // force the release of destinations that landed before the failure.
    // SAFETY: the last Vec owns the four bytes of its span.
    unsafe { feed.provide(vec![dst(4)], None) }.unwrap();
    assert_eq!(loader.take(0).unwrap(), b"abcd");
    feed.halt();
    assert_eq!(feed.close().len(), 2);
    assert!(loader.close().is_empty());
}

#[test]
fn worker_init_error_or_panic_stops_an_unstarted_schedule() {
    for panic in [false, true] {
        let loader = Loader::<Vec<u8>>::start(
            file("init", b"x"),
            Some(false),
            1,
            plan(&[1]),
            Host,
            SlabPool::host(1, 4),
            move || {
                assert!(!panic, "init panicked");
                Err(Error::Other("init failed".into()))
            },
        )
        .unwrap();
        let feed = loader.feed();
        feed.wait_scheduled(0);
        assert!(feed.stopped());
        assert_eq!(feed.scheduled(), 0);
        let expected = if panic {
            "prefetch worker panicked"
        } else {
            "init failed"
        };
        assert!(matches!(
            loader.take(0),
            Err(LoaderError::WorkerFailed(reason)) if reason == expected
        ));
    }
}

struct Check<F>(F);

impl<F: Fn() -> Result<(), Error> + Send + Sync> Fence for Check<F> {
    fn wait(&self) -> Result<(), Error> {
        self.0()
    }
}

const TIMEOUT: Duration = Duration::from_secs(5);

#[test]
fn a_worker_can_halt_without_detaching_its_peers() {
    let (call, calls) = mpsc::channel::<Feed<Vec<u8>>>();
    let calls = Arc::new(Mutex::new(Some(calls)));
    let (halted, stopped) = mpsc::channel();
    let loader = Loader::start(
        file("worker-halt", b"abcdefgh"),
        Some(false),
        2,
        plan(&[4, 4]),
        Host,
        SlabPool::host(2, 4),
        move || {
            let first = calls.lock().unwrap().take();
            if let Some(first) = first {
                let feed = first.recv_timeout(TIMEOUT).unwrap();
                feed.halt();
                halted.send(()).unwrap();
            }
            Ok(())
        },
    )
    .unwrap();
    let (entered, waiting) = mpsc::channel();
    let (wake, resume) = mpsc::channel();
    let resume = Mutex::new(resume);
    let ready = Check(move || {
        entered.send(()).unwrap();
        resume.lock().unwrap().recv_timeout(TIMEOUT).unwrap();
        Err(Error::Stopped)
    });
    // SAFETY: the private Vec covers the first span. No write is needed.
    unsafe { loader.feed().provide(vec![dst(4)], Some(Arc::new(ready))) }.unwrap();
    waiting.recv_timeout(TIMEOUT).unwrap();
    call.send(loader.feed()).unwrap();
    stopped.recv_timeout(TIMEOUT).unwrap();
    assert!(loader.feed().stopped());
    let (released, owners) = mpsc::channel();
    let closer = std::thread::spawn(move || released.send(loader.close()).unwrap());
    assert!(matches!(
        owners.recv_timeout(Duration::from_millis(50)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    wake.send(()).unwrap();
    assert_eq!(owners.recv_timeout(TIMEOUT).unwrap(), [vec![0xa5; 4]]);
    closer.join().unwrap();
}

#[test]
fn a_worker_can_stop_during_an_external_close() {
    let loader = host("worker-race", b"abcdefgh", &[4, 4], 1);
    let feed = Mutex::new(Some(loader.feed()));
    let (entered, waiting) = mpsc::channel();
    let (checked, rejected) = mpsc::channel();
    let ready = Check(move || {
        let feed = feed.lock().unwrap().take().unwrap();
        entered.send(()).unwrap();
        feed.wait_scheduled(1);
        assert!(feed.stopped());
        feed.halt();
        assert!(feed.close().is_empty());
        // SAFETY: the late batch still owns its entire second span.
        let result = unsafe { feed.provide(vec![dst(4)], None) };
        checked.send(result).unwrap();
        Err(Error::Stopped)
    });
    // SAFETY: the Vec stays private until the worker exits.
    unsafe { loader.feed().provide(vec![dst(4)], Some(Arc::new(ready))) }.unwrap();
    waiting.recv_timeout(TIMEOUT).unwrap();
    let (finished, done) = mpsc::channel();
    let closer = std::thread::spawn(move || {
        loader.close();
        finished.send(()).unwrap();
    });
    assert!(matches!(
        rejected.recv_timeout(TIMEOUT).unwrap(),
        Err((LoaderError::Closed, _))
    ));
    done.recv_timeout(TIMEOUT).unwrap();
    closer.join().unwrap();
}

#[test]
fn a_failed_ready_fence_prevents_writes() {
    let loader = host("ready", b"abcd", &[4], 1);
    let ready = Check(|| Err(Error::Other("not ready".into())));
    // SAFETY: the owner keeps its four bytes private even if the wait fails.
    unsafe { loader.feed().provide(vec![dst(4)], Some(Arc::new(ready))) }.unwrap();
    assert!(matches!(
        loader.take(0),
        Err(LoaderError::WorkerFailed(reason)) if reason == "not ready"
    ));
    assert_eq!(loader.close(), [vec![0xa5; 4]]);
}

struct Deferred {
    ready: Arc<AtomicBool>,
    issued: mpsc::Sender<()>,
    done: [Arc<dyn Fence>; 2],
}

impl Scatter for Deferred {
    unsafe fn scatter(
        &self,
        staged: Staged,
        _copies: &[StridedCopy],
    ) -> Result<Option<Arc<dyn Fence>>, Error> {
        assert!(self.ready.load(Ordering::Acquire));
        let done = self.done[staged.file().start as usize / 4].clone();
        staged.into_slab().release_after(done.clone());
        self.issued.send(()).unwrap();
        Ok(Some(done))
    }
}

fn deferred<D: Send + 'static>(
    name: &str,
    lengths: &[usize],
    pool: Arc<SlabPool>,
    done: [Arc<dyn Fence>; 2],
) -> (Loader<D>, mpsc::Receiver<()>) {
    let (issued, rx) = mpsc::channel();
    let space = Deferred {
        ready: Arc::new(AtomicBool::new(true)),
        issued,
        done,
    };
    let loader = Loader::start(
        file(name, b"abcdefgh"),
        Some(false),
        1,
        plan(lengths),
        space,
        pool,
        || Ok(()),
    )
    .unwrap();
    (loader, rx)
}

#[test]
fn a_partial_submission_is_not_delivered_even_when_its_copy_completes() {
    struct Partial(Arc<AtomicBool>);
    impl Fence for Partial {
        fn check_submission(&self) -> Result<(), Error> {
            Err(Error::Other("partial submission".into()))
        }
        fn wait(&self) -> Result<(), Error> {
            self.0.store(true, Ordering::Release);
            Ok(())
        }
    }
    let waited = Arc::new(AtomicBool::new(false));
    let pool = SlabPool::host(1, 4);
    let backing = Arc::downgrade(&pool);
    let (loader, _rx) = deferred(
        "partial",
        &[4],
        pool,
        [
            Arc::new(Partial(waited.clone())),
            Arc::new(Check(|| Ok(()))),
        ],
    );
    // SAFETY: the Vec owns the entire destination until shutdown.
    unsafe { loader.feed().provide(vec![dst(4)], None) }.unwrap();
    assert!(
        matches!(loader.take(0), Err(LoaderError::WorkerFailed(msg)) if msg == "partial submission")
    );
    loader.feed().halt();
    assert!(backing.upgrade().is_some());
    assert!(!waited.load(Ordering::Acquire));
    assert_eq!(loader.close().len(), 1);
    assert!(waited.load(Ordering::Acquire));
    assert!(backing.upgrade().is_none());
}

#[test]
fn dropping_the_loader_in_a_worker_still_waits_for_prior_copies() {
    for fail in [false, true] {
        let pool = SlabPool::host(2, 4);
        let backing = Arc::downgrade(&pool);
        let token = Arc::new(());
        let live = Arc::downgrade(&token);
        let (waited, done) = mpsc::channel();
        let owner = live.clone();
        let (loader, rx) = deferred(
            "drop-in-worker",
            &[4, 4],
            pool,
            [
                Arc::new(Check(move || {
                    waited.send(owner.upgrade().is_some()).unwrap();
                    if fail {
                        Err(Error::Other("unconfirmed".into()))
                    } else {
                        Ok(())
                    }
                })),
                Arc::new(Check(|| Ok(()))),
            ],
        );
        let feed = loader.feed();
        let (addr, bytes) = dst(4);
        // SAFETY: the owner holds the private Vec covering the entire span.
        unsafe { feed.provide(vec![(addr, (bytes, token))], None) }.unwrap();
        rx.recv_timeout(TIMEOUT).unwrap();
        let loader = Mutex::new(Some(loader));
        let drop_loader = Check(move || {
            drop(loader.lock().unwrap().take());
            Err(Error::Stopped)
        });
        let (addr, bytes) = dst(4);
        // SAFETY: the second Vec is disjoint and also covers its entire span.
        unsafe {
            feed.provide(
                vec![(addr, (bytes, Arc::new(())))],
                Some(Arc::new(drop_loader)),
            )
        }
        .unwrap();
        assert!(done.recv_timeout(TIMEOUT).unwrap());
        feed.halt();
        assert!(feed.close().is_empty());
        assert_eq!(live.upgrade().is_some(), fail);
        assert_eq!(backing.upgrade().is_some(), fail);
    }
}

#[test]
fn a_completion_fence_can_reenter_shutdown() {
    let target = Arc::new(Mutex::new(None::<Feed<Vec<u8>>>));
    let callback = target.clone();
    let (entered, waiting) = mpsc::channel();
    let (wake, resume) = mpsc::channel();
    let resume = Mutex::new(resume);
    let (loader, rx) = deferred(
        "recursive-close",
        &[4],
        SlabPool::host(1, 4),
        [
            Arc::new(Check(move || {
                let feed = callback.lock().unwrap().take().unwrap();
                feed.halt();
                assert!(feed.close().is_empty());
                entered.send(()).unwrap();
                resume.lock().unwrap().recv_timeout(TIMEOUT).unwrap();
                Ok(())
            })),
            Arc::new(Check(|| Ok(()))),
        ],
    );
    *target.lock().unwrap() = Some(loader.feed());
    // SAFETY: the owner exclusively holds the four-byte destination.
    unsafe { loader.feed().provide(vec![dst(4)], None) }.unwrap();
    rx.recv_timeout(TIMEOUT).unwrap();
    let feed = loader.feed();
    let (finished, done) = mpsc::channel();
    let closer = std::thread::spawn(move || finished.send(loader.close()).unwrap());
    waiting.recv_timeout(TIMEOUT).unwrap();
    // A close on another thread must wait for this same fence.
    let (sent, other) = mpsc::channel();
    let concurrent = std::thread::spawn(move || sent.send(feed.close()).unwrap());
    assert!(matches!(
        other.recv_timeout(Duration::from_millis(50)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    wake.send(()).unwrap();
    assert_eq!(done.recv_timeout(TIMEOUT).unwrap().len(), 1);
    assert!(other.recv_timeout(TIMEOUT).unwrap().is_empty());
    closer.join().unwrap();
    concurrent.join().unwrap();
}

#[test]
fn a_panicking_completion_fence_does_not_skip_later_waits() {
    let waited = Arc::new(AtomicBool::new(false));
    let second = waited.clone();
    let pool = SlabPool::host(2, 4);
    let backing = Arc::downgrade(&pool);
    let (loader, rx) = deferred(
        "wait-panic",
        &[8],
        pool,
        [
            Arc::new(Check(|| panic!("completion panicked"))),
            Arc::new(Check(move || {
                second.store(true, Ordering::Release);
                Ok(())
            })),
        ],
    );
    let token = Arc::new(());
    let live = Arc::downgrade(&token);
    let (addr, bytes) = dst(8);
    // SAFETY: the private allocation stays live through both copies.
    unsafe { loader.feed().provide(vec![(addr, (bytes, token))], None) }.unwrap();
    for _ in 0..2 {
        rx.recv_timeout(TIMEOUT).unwrap();
    }
    assert!(matches!(loader.take(0), Err(LoaderError::Transfer(_))));
    drop(loader);
    assert!(waited.load(Ordering::Acquire));
    assert!(live.upgrade().is_some() && backing.upgrade().is_some());
}

#[test]
fn close_keeps_both_buffers_until_every_copy_is_confirmed() {
    for fail in [false, true] {
        let pool = SlabPool::host(2, 4);
        let backing = Arc::downgrade(&pool);
        let owner = Arc::new(());
        let live = Arc::downgrade(&owner);
        let waits = Arc::new(AtomicUsize::new(0));
        let ready = Arc::new(AtomicBool::new(false));
        let (issued, rx) = mpsc::channel();
        let space = Deferred {
            ready: ready.clone(),
            issued,
            done: [0, 1].map(|index| {
                let backing = backing.clone();
                let live = live.clone();
                let waits = waits.clone();
                Arc::new(Check(move || {
                    assert!(backing.upgrade().is_some());
                    assert!(live.upgrade().is_some());
                    waits.fetch_add(1, Ordering::Relaxed);
                    if fail && index == 0 {
                        return Err(Error::Other("unconfirmed copy".into()));
                    }
                    Ok(())
                })) as Arc<dyn Fence>
            }),
        };
        let loader = Loader::start(
            file("copies", b"abcdefgh"),
            Some(false),
            1,
            plan(&[8]),
            space,
            pool,
            || Ok(()),
        )
        .unwrap();
        let (addr, bytes) = dst(8);
        let start = Arc::new(Check(move || {
            ready.store(true, Ordering::Release);
            Ok(())
        }));
        // SAFETY: the eight-byte Vec moves with the owner, retaining its allocation.
        unsafe {
            loader
                .feed()
                .provide(vec![(addr, (bytes, owner))], Some(start))
        }
        .unwrap();
        for _ in 0..2 {
            rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        }
        loader.feed().halt();
        assert!(backing.upgrade().is_some());
        assert_eq!(waits.load(Ordering::Relaxed), 0);
        if fail {
            assert!(matches!(loader.take(0), Err(LoaderError::Transfer(_))));
        }
        let remaining = loader.close();
        assert_eq!(remaining.len(), usize::from(!fail));
        drop(remaining);
        drop(loader);
        assert_eq!(waits.load(Ordering::Relaxed), 2 + usize::from(fail));
        assert_eq!(live.upgrade().is_some(), fail);
        assert_eq!(backing.upgrade().is_some(), fail);
    }
}

#[test]
fn a_panic_before_publishing_a_copy_fence_keeps_the_owners() {
    let (issued, rx) = mpsc::channel();
    drop(rx); // force a panic after release_after, before the fence is returned
    let space = Deferred {
        ready: Arc::new(AtomicBool::new(true)),
        issued,
        done: [0, 1].map(|_| Arc::new(Check(|| Ok(()))) as Arc<dyn Fence>),
    };
    let pool = SlabPool::host(1, 4);
    let backing = Arc::downgrade(&pool);
    let loader = Loader::start(
        file("panic", b"abcd"),
        Some(false),
        1,
        plan(&[4]),
        space,
        pool,
        || Ok(()),
    )
    .unwrap();
    let (addr, bytes) = dst(4);
    let owner = Arc::new(());
    let live = Arc::downgrade(&owner);
    // SAFETY: the owner keeps the private four-byte allocation alive.
    unsafe { loader.feed().provide(vec![(addr, (bytes, owner))], None) }.unwrap();
    assert!(matches!(loader.take(0), Err(LoaderError::WorkerFailed(_))));
    assert!(loader.close().is_empty());
    drop(loader);
    assert!(live.upgrade().is_some() && backing.upgrade().is_some());
}

#[test]
fn synchronous_workers_release_the_pool_before_close() {
    let pool = SlabPool::host(2, 4);
    let backing = Arc::downgrade(&pool);
    let loader = Loader::start(
        file("host-pool", b"abcdefgh"),
        Some(false),
        2,
        plan(&[2, 4, 2]),
        Host,
        pool,
        || Ok(()),
    )
    .unwrap();
    let feed = loader.feed();
    // SAFETY: each span has an exclusively owned Vec of the planned length.
    unsafe { feed.provide(vec![dst(2), dst(4), dst(2)], None) }.unwrap();
    // Taking the middle span waits for both chunks. Join to observe cleanup.
    assert_eq!(loader.take(1).unwrap(), b"cdef");
    feed.halt();
    assert!(backing.upgrade().is_none());
    assert_eq!(loader.take(0).unwrap(), b"ab");
    assert_eq!(loader.close(), [b"gh".to_vec()]);
}
