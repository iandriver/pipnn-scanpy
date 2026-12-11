//! Owned view over an `(n, d)` row-major `f32` matrix plus precomputed row norms.
//!
//! For `L2` the caller's buffer is borrowed without copying. For `Cosine` we
//! must store an L2-normalized copy, so the matrix is owned in that case. The
//! `Cow` keeps the common (L2) path zero-copy.

use std::borrow::Cow;

use crate::metric::{normalize_in_place, Metric};

pub type Id = u32;

pub struct Dataset<'a> {
    data: Cow<'a, [f32]>,
    pub n: usize,
    pub d: usize,
    pub metric: Metric,
    /// Squared L2 norm of each row, ‖x_i‖². Used for the GEMM distance identity
    /// `‖x−y‖² = ‖x‖² + ‖y‖² − 2·x·y`.
    pub sq_norms: Vec<f32>,
}

impl<'a> Dataset<'a> {
    /// Build a dataset from a borrowed row-major slice of length `n*d`.
    pub fn new(data: &'a [f32], n: usize, d: usize, metric: Metric) -> Self {
        assert_eq!(data.len(), n * d, "data length must equal n*d");
        let cow: Cow<'a, [f32]> = if metric.needs_normalize() {
            let mut owned = data.to_vec();
            for row in owned.chunks_mut(d.max(1)) {
                normalize_in_place(row);
            }
            Cow::Owned(owned)
        } else {
            Cow::Borrowed(data)
        };

        let sq_norms = cow
            .chunks(d.max(1))
            .map(|row| row.iter().map(|&x| x * x).sum::<f32>())
            .collect();

        Dataset {
            data: cow,
            n,
            d,
            metric,
            sq_norms,
        }
    }

    /// Wrap rows that are already in search form (normalized for cosine) without
    /// copying or computing row norms. For graph search only: `sq_norms` is
    /// empty, so the GEMM build paths must not be given this dataset.
    pub fn prepared(data: &'a [f32], n: usize, d: usize, metric: Metric) -> Self {
        assert_eq!(data.len(), n * d, "data length must equal n*d");
        Dataset {
            data: Cow::Borrowed(data),
            n,
            d,
            metric,
            sq_norms: Vec::new(),
        }
    }

    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        let start = i * self.d;
        &self.data[start..start + self.d]
    }

    #[inline]
    pub fn flat(&self) -> &[f32] {
        &self.data
    }

    /// Prefetch row `i`'s vector into L1 (hides the latency of the scattered
    /// graph-neighbor loads in BeamSearch). No-op on unsupported targets.
    #[inline(always)]
    pub fn prefetch_row(&self, i: usize) {
        Self::prefetch_ptr(unsafe { self.data.as_ptr().add(i * self.d) } as *const u8);
    }

    /// Prefetch every cache line of row `i` (up to 1 KB; the hardware
    /// prefetcher streams the rest of longer rows). Used when a batch of rows
    /// is about to be scored, so their loads overlap.
    #[inline(always)]
    pub fn prefetch_row_full(&self, i: usize) {
        let bytes = self.d * std::mem::size_of::<f32>();
        if bytes == 0 {
            return;
        }
        let base = unsafe { (self.data.as_ptr() as *const u8).add(i * bytes) };
        let span = bytes.min(1024);
        let mut off = 0;
        while off < span {
            Self::prefetch_ptr(unsafe { base.add(off) });
            off += 64;
        }
        // A row that isn't line-aligned can spill into one more line.
        Self::prefetch_ptr(unsafe { base.add(span - 1) });
    }

    /// Prefetch the cache line holding `ptr` into L1 (no-op on other targets).
    #[inline(always)]
    pub fn prefetch_ptr(ptr: *const u8) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(
                ptr as *const i8,
            );
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) ptr, options(nostack, preserves_flags));
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = ptr;
    }

    /// Squared-L2 distance between two stored rows (the ranking quantity).
    #[inline]
    pub fn sq_dist(&self, i: usize, j: usize) -> f32 {
        crate::metric::sq_l2(self.row(i), self.row(j))
    }

    /// Squared-L2 distance between a stored row and an arbitrary query vector.
    #[inline]
    pub fn sq_dist_to(&self, i: usize, q: &[f32]) -> f32 {
        crate::metric::sq_l2(self.row(i), q)
    }
}
