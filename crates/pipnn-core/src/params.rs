//! Build- and search-time parameters with paper-recommended defaults.

use crate::metric::Metric;

#[derive(Clone, Copy, Debug)]
pub struct BuildParams {
    pub metric: Metric,
    /// Number of LSH hyperplanes `m` for HashPrune residual codes (8–16; 12 default).
    pub m: usize,
    /// Per-point reservoir capacity `ℓ_max` (64–192). 64 default — the reservoir
    /// is pre-allocated (8·ℓ_max·n bytes), so this directly sets that share of
    /// peak RSS; 64 keeps recall while trimming it vs the paper's looser 96.
    pub l_max: usize,
    /// Max out-degree `R` of the final graph after RobustPrune (64 default).
    /// Sets the size of every graph buffer (out-edges, symmetrize scratch, final
    /// CSR) and the per-query expansion cost, so it's the main recall ↔
    /// memory/speed dial: lowering it (e.g. 48/32) shrinks the graph and speeds
    /// build/query but drops recall, increasingly so at scale (5M recall ~0.967
    /// at 64 → ~0.93 at 32). 64 keeps recall competitive with tuned HNSW.
    pub r: usize,
    /// RobustPrune slack `α` (≈1.2).
    pub alpha: f32,
    /// Ball-carving overlap: each point joins its `fanout` nearest leaders
    /// (the replication degree per recursion level; ≈2 → ~2× total overlap).
    pub fanout: usize,
    /// Minimum leaf size; nodes at/below this stop recursing.
    pub c_min: usize,
    /// Maximum leaf size; nodes above this keep recursing.
    pub c_max: usize,
    /// Number of independent Randomized-Ball-Carving passes whose per-leaf
    /// candidates are unioned into each point's reservoir (paper's "runs" knob;
    /// 1 = single pass). More runs → higher recall at a near-linear time cost,
    /// since each pass is an independent random partition that finds different
    /// true neighbors near leaf boundaries. HashPrune is history-independent, so
    /// merging passes is order-free and the build stays deterministic.
    pub runs: usize,
    /// RNG seed (determinism / history-independence checks).
    pub seed: u64,
    /// Opt-in: after adding reverse edges, RobustPrune every node's merged
    /// (out + reverse) list again with `alpha` instead of only keeping its `r`
    /// closest when it overflows. Drops redundant same-direction edges (mean
    /// degree SIFT-1M 49.7 → 45.0, 277k cells 31.5 → 24.9) for a 20–30% slower
    /// build. With the seen-set beam search this measured within noise of the
    /// default at equal recall, so it stays off; existing graphs (and
    /// `seed`-reproducible results) are unchanged.
    pub reprune: bool,
}

impl Default for BuildParams {
    fn default() -> Self {
        BuildParams {
            metric: Metric::L2,
            m: 12,
            l_max: 64,
            r: 64,
            alpha: 1.2,
            fanout: 2,
            c_min: 256,
            c_max: 2048,
            runs: 1,
            seed: 0,
            reprune: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SearchParams {
    /// Beam width `L` for greedy BeamSearch (≥ k; 64 default).
    pub beam_l: usize,
}

impl Default for SearchParams {
    fn default() -> Self {
        SearchParams { beam_l: 64 }
    }
}
