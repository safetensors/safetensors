//! Translate a validated slice layout to byte offsets and pitches.

use std::num::NonZeroUsize;

use byte_mover::transfer::memory::{LoadPlan, Span, StridedCopy};
use safetensors::slice;

fn byte_copy(c: slice::StridedCopy) -> StridedCopy {
    StridedCopy {
        src: c.src,
        dst: c.dst,
        width: c.width,
        height: c.height,
        src_pitch: c.src_pitch,
        dst_pitch: c.dst_pitch,
    }
}

pub(super) fn load_plan(
    spans: Vec<Span>,
    copies: Vec<Option<Vec<slice::StridedCopy>>>,
    offset: usize,
    chunk_size: NonZeroUsize,
) -> LoadPlan {
    let copies = copies
        .into_iter()
        .map(|span| span.map(|rows| rows.into_iter().map(byte_copy).collect()))
        .collect();
    LoadPlan::new(spans, copies, offset, chunk_size)
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)] // one range per dimension
mod tests {
    use std::{num::NonZeroUsize, ops::Range};

    use super::load_plan;
    use byte_mover::transfer::{
        Error, Plan, Source, Staged,
        memory::{Host, LoadPlan, Memory, Span},
        pool::{Slab, SlabPool},
        work,
    };
    use safetensors::Dtype;
    use safetensors::slice::{TensorIndexer, slice_layout};

    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) % n as u64) as usize
        }
    }

    fn sp(start: usize, end: usize) -> Span {
        Span { start, end }
    }

    struct Bytes<'a>(&'a [u8]);

    impl Source for Bytes<'_> {
        fn fill(&self, file: Range<u64>, mut slab: Slab) -> Result<Staged, Error> {
            let src = &self.0[file.start as usize..file.end as usize];
            slab[..src.len()].copy_from_slice(src);
            Ok(Staged::new(slab, 0, file))
        }
    }

    fn land(
        plan: LoadPlan,
        source: &impl Source,
        slab_size: usize,
        dsts: &[usize],
        len: usize,
    ) -> Vec<u8> {
        let mut output = vec![0xAA; len];
        let base = output.as_mut_ptr() as u64;
        let memory = Memory::new(plan, Host);
        // SAFETY: the destinations are disjoint slices of `output`, sized for
        // the packed results, and the worker finishes before we inspect them.
        unsafe { memory.provide(dsts.iter().map(|&at| base + at as u64), None) };
        let transfer = Plan::new(memory.chunks());
        work(&transfer, source, &memory, &SlabPool::host(1, slab_size));
        assert!(transfer.error().is_none(), "{:?}", transfer.error());
        output
    }

    /// The slice's bytes by brute force over element indices, from a tensor starting at byte 0 of `bytes`.
    fn slice_bytes(
        bytes: &[u8],
        shape: &[usize],
        elem: usize,
        intervals: &[Vec<Range<usize>>],
    ) -> Vec<u8> {
        fn rec(
            d: usize,
            at: usize,
            strides: &[usize],
            ivs: &[Vec<Range<usize>>],
            elem: usize,
            b: &[u8],
            out: &mut Vec<u8>,
        ) {
            if d == strides.len() {
                out.extend_from_slice(&b[at..at + elem]);
                return;
            }
            for r in &ivs[d] {
                for i in r.clone() {
                    rec(d + 1, at + i * strides[d], strides, ivs, elem, b, out);
                }
            }
        }
        let mut strides = vec![elem; shape.len()];
        for d in (0..shape.len().saturating_sub(1)).rev() {
            strides[d] = strides[d + 1] * shape[d + 1];
        }
        let mut out = Vec::new();
        rec(0, 0, &strides, intervals, elem, bytes, &mut out);
        out
    }

    #[test]
    fn test_random_slices_land_exactly() {
        let mut rng = Rng(7);
        for trial in 0..2000 {
            // a few tensors laid out back to back, as in a safetensors data section
            let n_tensors = 1 + rng.below(4);
            let mut layout = Vec::new(); // (start, shape, elem)
            let mut cursor = 0;
            for _ in 0..n_tensors {
                let shape: Vec<usize> = (0..1 + rng.below(4)).map(|_| 1 + rng.below(6)).collect();
                let elem = [1, 2, 4][rng.below(3)];
                layout.push((cursor, shape.clone(), elem));
                cursor += shape.iter().product::<usize>() * elem;
            }
            let file: Vec<u8> = (0..cursor).map(|_| rng.below(0xAA) as u8).collect();

            let (mut spans, mut strided_copies, mut dsts) = (Vec::new(), Vec::new(), Vec::new());
            // destinations back to back or a few bytes apart
            let mut expected = Vec::new();
            for (start, shape, elem) in &layout {
                if rng.below(4) == 0 {
                    continue; // left out of the plan
                }
                let intervals: Vec<Vec<Range<usize>>> = shape
                    .iter()
                    .map(|&n| match rng.below(3) {
                        0 => vec![0..n],
                        _ => {
                            let mut cuts: Vec<usize> = (0..2 * (1 + rng.below(2)))
                                .map(|_| rng.below(n + 1))
                                .collect();
                            cuts.sort_unstable();
                            cuts.dedup();
                            cuts.chunks(2)
                                .filter(|c| c.len() == 2)
                                .map(|c| c[0]..c[1])
                                .collect()
                        }
                    })
                    .collect();
                let dtype = [Dtype::U8, Dtype::U16, Dtype::U32]
                    [[1, 2, 4].iter().position(|e| e == elem).unwrap()];
                let indexers: Vec<Vec<TensorIndexer>> = intervals
                    .iter()
                    .map(|d| d.iter().map(|r| TensorIndexer::from(r.clone())).collect())
                    .collect();
                let r = slice_layout(dtype, shape, &indexers).unwrap();
                let nbytes = shape.iter().product::<usize>() * elem;
                let bytes = slice_bytes(&file[*start..*start + nbytes], shape, *elem, &intervals);
                expected.resize(expected.len() + [0, 3][rng.below(2)], 0xAA);
                dsts.push(expected.len());
                expected.extend(bytes);
                spans.push(sp(start + r.read.start, start + r.read.end));
                strided_copies.push((r.len() != r.read.len()).then_some(r.copies));
            }
            let chunk = 1 + rng.below(48);
            let plan = load_plan(spans, strided_copies, 0, NonZeroUsize::new(chunk).unwrap());
            assert_eq!(
                land(plan, &Bytes(&file), chunk, &dsts, expected.len()),
                expected,
                "trial {trial}, chunk {chunk}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_sliced_plan_reads_cold_as_cached() {
        // rows and columns of a 64 x 300 U16 tensor, then a whole tensor, in a data
        // section at an odd offset, read in chunks that start mid-block
        let (offset, tensor) = (4099, 64 * 600);
        use byte_mover::transfer::{FileSource, pool::SLAB_SIZE};
        use std::{fs::File, io::Write, os::fd::AsRawFd, sync::Arc};
        let path = std::env::temp_dir().join(format!("st_sliced_{}", std::process::id()));
        let mut file = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        std::fs::remove_file(path).unwrap();
        let mut rng = Rng(1);
        let data: Vec<u8> = (0..offset + tensor + 777)
            .map(|_| rng.below(256) as u8)
            .collect();
        file.write_all(&data).unwrap();
        file.sync_all().unwrap();
        let file = Arc::new(file);
        let intervals = [vec![3..60], vec![10..50, 200..260]];
        let indexers: Vec<Vec<TensorIndexer>> = intervals
            .iter()
            .map(|d| d.iter().map(|r| TensorIndexer::from(r.clone())).collect())
            .collect();
        let r = slice_layout(Dtype::U16, &[64, 300], &indexers).unwrap();
        let packed = r.len();
        let plan = || {
            load_plan(
                vec![sp(r.read.start, r.read.end), sp(tensor, tensor + 777)],
                vec![Some(r.copies.clone()), None],
                offset,
                NonZeroUsize::new(5000).unwrap(),
            )
        };
        let (dsts, len) = ([0, packed], packed + 777);
        let mut expected = slice_bytes(&data[offset..], &[64, 300], 2, &intervals);
        expected.extend_from_slice(&data[offset + tensor..]);
        for (direct, cold) in [(Some(true), true), (Some(false), false)] {
            let source = FileSource::new(file.clone(), direct, true);
            if cold {
                // SAFETY: `file` holds an open descriptor for the call.
                unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
            }
            let got = land(plan(), &source, SLAB_SIZE, &dsts, len);
            assert_eq!(got, expected, "{direct:?}");
        }
    }
}
