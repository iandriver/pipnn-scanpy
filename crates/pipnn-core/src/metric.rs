//! Distance metrics.
//!
//! Both supported metrics reduce to *squared Euclidean* ranking on a suitably
//! prepared vector, which is what lets us use a single GEMM kernel everywhere:
//!
//! * `L2`     – rank by squared L2; emitted distance is `sqrt(d2)`.
//! * `Cosine` – vectors are L2-normalized at ingest, so for unit vectors
//!              `‖x−y‖² = 2 − 2·cos(x,y)`; we rank by squared L2 and emit the
//!              cosine distance `1 − cos = d2 / 2`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    L2,
    Cosine,
}

impl Metric {
    pub fn parse(s: &str) -> Option<Metric> {
        match s.to_ascii_lowercase().as_str() {
            "l2" | "euclidean" | "euclidian" => Some(Metric::L2),
            "cosine" | "angular" => Some(Metric::Cosine),
            _ => None,
        }
    }

    /// Whether rows must be L2-normalized at ingest for this metric.
    pub fn needs_normalize(self) -> bool {
        matches!(self, Metric::Cosine)
    }

    /// Convert a (non-negative) squared-L2 ranking value into the user-facing
    /// distance that scanpy / sklearn expect to see in the output graph.
    #[inline]
    pub fn emit(self, d2: f32) -> f32 {
        let d2 = d2.max(0.0);
        match self {
            Metric::L2 => d2.sqrt(),
            // unit vectors: d2 = 2 - 2cos  =>  cosine_distance = 1 - cos = d2/2
            Metric::Cosine => 0.5 * d2,
        }
    }
}

/// Squared Euclidean distance between two equal-length slices.
///
/// Explicit portable SIMD (`wide::f32x8` → NEON on arm64, AVX on x86). Two
/// independent accumulators break the dependency chain so the FMA units stay
/// busy. This is the hottest kernel in the build (BeamSearch, RobustPrune, ball
/// carving, halo all bottom out here).
#[inline]
pub fn sq_l2(a: &[f32], b: &[f32]) -> f32 {
    use wide::f32x8;
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let chunks = n / 8;
    let mut acc0 = f32x8::ZERO;
    let mut acc1 = f32x8::ZERO;
    let mut i = 0;
    // Process 16 lanes per iteration with two accumulators.
    while i + 16 <= chunks * 8 {
        let da = f32x8::new(a[i..i + 8].try_into().unwrap())
            - f32x8::new(b[i..i + 8].try_into().unwrap());
        let db = f32x8::new(a[i + 8..i + 16].try_into().unwrap())
            - f32x8::new(b[i + 8..i + 16].try_into().unwrap());
        acc0 += da * da;
        acc1 += db * db;
        i += 16;
    }
    while i + 8 <= n {
        let d = f32x8::new(a[i..i + 8].try_into().unwrap())
            - f32x8::new(b[i..i + 8].try_into().unwrap());
        acc0 += d * d;
        i += 8;
    }
    let mut acc = (acc0 + acc1).reduce_add();
    // Scalar tail (d not a multiple of 8).
    while i < n {
        let diff = a[i] - b[i];
        acc += diff * diff;
        i += 1;
    }
    acc
}

/// [`sq_l2`] with 256-bit AVX registers, for x86-64 builds that don't enable
/// AVX at compile time (the portable wheels). There `wide::f32x8` is two SSE
/// halves; this does the same per-lane `sub`, `mul`, `add` (no FMA) with the
/// same two accumulators, and reduces in the same order (each half summed left
/// to right, then the halves added), so the result is bit-identical to
/// [`sq_l2`] — only faster.
///
/// # Safety
/// The CPU must support AVX.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx")))]
#[target_feature(enable = "avx")]
#[inline]
pub unsafe fn sq_l2_avx(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    debug_assert_eq!(a.len(), b.len());
    let n = a.len().min(b.len());
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let da = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
        let db = _mm256_sub_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
        );
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(da, da));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(db, db));
        i += 16;
    }
    while i + 8 <= n {
        let d = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(d, d));
        i += 8;
    }
    let mut l = [0.0f32; 8];
    _mm256_storeu_ps(l.as_mut_ptr(), _mm256_add_ps(acc0, acc1));
    let mut acc = (((l[0] + l[1]) + l[2]) + l[3]) + (((l[4] + l[5]) + l[6]) + l[7]);
    while i < n {
        let diff = *pa.add(i) - *pb.add(i);
        acc += diff * diff;
        i += 1;
    }
    acc
}

/// L2-normalize a vector in place (no-op for the zero vector).
pub fn normalize_in_place(v: &mut [f32]) {
    let mut norm = 0.0f32;
    for &x in v.iter() {
        norm += x * x;
    }
    norm = norm.sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[cfg(all(test, target_arch = "x86_64", not(target_feature = "avx")))]
mod tests {
    use super::*;

    #[test]
    fn avx_kernel_is_bit_identical() {
        if !std::arch::is_x86_feature_detected!("avx") {
            return;
        }
        let mut s = 12345u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 300.0
        };
        for d in 0..300 {
            for _ in 0..20 {
                let a: Vec<f32> = (0..d).map(|_| next()).collect();
                let b: Vec<f32> = (0..d).map(|_| next()).collect();
                let want = sq_l2(&a, &b);
                let got = unsafe { sq_l2_avx(&a, &b) };
                assert_eq!(got.to_bits(), want.to_bits(), "d={d}");
            }
        }
    }
}
