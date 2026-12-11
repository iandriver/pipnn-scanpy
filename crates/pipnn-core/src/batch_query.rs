//! Batched self-kNN over the built graph via BeamSearch (the transformer path).
//!
//! Queries the index with every point's own vector and returns `k + 1` results
//! per row (self edge first), in the layout the Python transformer reshapes into
//! a scipy CSR.

use rayon::prelude::*;

use crate::bruteforce::SelfKnn;
use crate::dataset::{Dataset, Id};
use crate::graph::Graph;
use crate::metric::normalize_in_place;
use crate::params::SearchParams;
use crate::search::{beam_search, Scratch};

/// Self-kNN for all points by graph search.
///
/// `seeds` optionally provides each point's reservoir candidates (warm start);
/// when present the beam is seeded with them plus the point itself, so the
/// search starts at the answer and converges with far less exploration. Falls
/// back to seeding from the point alone otherwise. Uses a per-thread reusable
/// [`Scratch`] to avoid `O(n)` allocation per query.
pub fn knn_self_graph(
    data: &Dataset,
    graph: &Graph,
    seeds: Option<&[Vec<(Id, f32)>]>,
    k: usize,
    s: &SearchParams,
) -> SelfKnn {
    let n = data.n;
    let stride = (k + 1).min(n.max(1));
    let beam_l = s.beam_l.max(stride);

    let mut indices = vec![0 as Id; n * stride];
    let mut distances = vec![0.0f32; n * stride];

    indices
        .par_chunks_mut(stride)
        .zip(distances.par_chunks_mut(stride))
        .enumerate()
        .map_init(
            || (Scratch::new(n), Vec::<Id>::with_capacity(64)),
            |(scratch, seed_buf), (i, (idx_row, dist_row))| {
                seed_buf.clear();
                seed_buf.push(i as Id);
                if let Some(cands) = seeds {
                    for &(id, _) in &cands[i] {
                        seed_buf.push(id);
                    }
                }
                let mut res = beam_search(data, graph, seed_buf, data.row(i), beam_l, scratch);

                // Guarantee the self edge is present and first.
                if !res.iter().any(|&(id, _)| id as usize == i) {
                    res.insert(0, (i as Id, 0.0));
                }
                if let Some(pos) = res.iter().position(|&(id, _)| id as usize == i) {
                    let self_entry = res.remove(pos);
                    res.insert(0, self_entry);
                }
                res.truncate(stride);
                while res.len() < stride {
                    res.push((i as Id, 0.0));
                }
                for (slot, &(id, d2)) in res.iter().enumerate() {
                    idx_row[slot] = id;
                    dist_row[slot] = data.metric.emit(d2);
                }
            },
        )
        .for_each(|_| {});

    SelfKnn {
        indices,
        distances,
        stride,
    }
}

/// Self-kNN directly from each point's saved reservoir candidates (the nearest
/// points found during build), optionally refined with a 1-hop graph expansion.
///
/// For *self*-kNN this is both faster and more accurate than BeamSearch: the
/// reservoir already holds each point's nearest in-build candidates, whereas the
/// graph has been RobustPruned (close-but-redundant edges dropped for navigability).
/// With `refine`, we also pull in the graph neighbors of the point and of its few
/// nearest candidates — recovering true neighbors a point missed but its neighbors
/// found — for a small extra cost.
pub fn knn_self_reservoir(
    data: &Dataset,
    graph: &Graph,
    self_cands: &[Vec<(Id, f32)>],
    k: usize,
    refine: bool,
) -> SelfKnn {
    let n = data.n;
    let stride = (k + 1).min(n.max(1));
    let mut indices = vec![0 as Id; n * stride];
    let mut distances = vec![0.0f32; n * stride];

    indices
        .par_chunks_mut(stride)
        .zip(distances.par_chunks_mut(stride))
        .enumerate()
        .for_each(|(i, (idx_row, dist_row))| {
            let mut cand: Vec<Id> = Vec::with_capacity(64);
            for &(id, _) in &self_cands[i] {
                cand.push(id);
            }
            if refine {
                for &nb in graph.neighbors(i) {
                    cand.push(nb);
                }
                // 1-hop from the few nearest candidates.
                let seeds = self_cands[i].len().min(6);
                for c in 0..seeds {
                    let cid = self_cands[i][c].0 as usize;
                    for &nb in graph.neighbors(cid) {
                        cand.push(nb);
                    }
                }
            }
            cand.sort_unstable();
            cand.dedup();

            // Exact distances, excluding self.
            let mut scored: Vec<(f32, Id)> = cand
                .iter()
                .filter(|&&id| id as usize != i)
                .map(|&id| (data.sq_dist(i, id as usize), id))
                .collect();
            if scored.len() > k {
                scored.select_nth_unstable_by(k, |a, b| a.0.partial_cmp(&b.0).unwrap());
                scored.truncate(k);
            }
            scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

            idx_row[0] = i as Id;
            dist_row[0] = 0.0;
            let mut slot = 1;
            for &(d2, id) in &scored {
                if slot >= stride {
                    break;
                }
                idx_row[slot] = id;
                dist_row[slot] = data.metric.emit(d2);
                slot += 1;
            }
            while slot < stride {
                idx_row[slot] = i as Id;
                dist_row[slot] = 0.0;
                slot += 1;
            }
        });

    SelfKnn {
        indices,
        distances,
        stride,
    }
}

/// Queries routed per GEMM block (see [`knn_query`]).
const QUERY_BLOCK: usize = 64;
/// Pivots kept from the GEMM routing scores and re-scored exactly.
const ROUTE_RERANK: usize = 32;

/// k-NN for an *external* query set against a built index (the ANN-benchmark
/// path: held-out queries, not self-kNN).
///
/// `queries` is a flat `n_q × d` row-major matrix (same `d` as `data`). A
/// held-out query is not a base point, so it has no reservoir warm-start and a
/// single far entry medoid navigates the (locally-built) graph poorly. Instead
/// we route each query coarsely — IVF-style — to a small set of **pivots** (a
/// deterministic stride sample of base points): the query's nearest pivots seed
/// the beam near its neighborhood, then [`beam_search`] refines. `beam_l`
/// trades search time for recall (alongside the build-side `runs`).
///
/// Routing is batched: each block of [`QUERY_BLOCK`] queries is scored against
/// all pivots with one GEMM (`‖p‖² − 2·q·p`, the query norm being constant per
/// row), the best [`ROUTE_RERANK`] are re-scored with the exact kernel, and the
/// nearest 16 of those seed the beam. This picks the same seeds as an exact scan
/// of every pivot (rounding in the GEMM form only matters for pivots far past
/// the 16th), at a fraction of the cost: per query, a pivot scan of ~2000
/// distances otherwise costs more than the search itself at small beams.
///
/// Returns `n_q × k` ids + emitted distances (`stride == k`, no self edge).
pub fn knn_query(
    data: &Dataset,
    graph: &Graph,
    queries: &[f32],
    n_q: usize,
    k: usize,
    s: &SearchParams,
) -> SelfKnn {
    let d = data.d;
    let n = data.n;
    let stride = k.min(n.max(1));

    // Cosine: base rows were L2-normalized at ingest, so queries must be too —
    // otherwise distances come out as ‖q−b‖ against unit b, not 1 − cos.
    let normalized: Vec<f32>;
    let queries: &[f32] = if data.metric.needs_normalize() {
        let mut v = queries[..n_q * d].to_vec();
        v.chunks_mut(d.max(1)).for_each(normalize_in_place);
        normalized = v;
        &normalized
    } else {
        queries
    };
    let beam_l = s.beam_l.max(stride);

    // Coarse-routing pivots: an evenly-strided (deterministic) sample of base
    // ids whose nearest `n_seed` to a query seed its beam — enough to land the
    // beam in the right region (beam_search refines from there), not to be
    // accurate itself. ~4·√n, capped at 2048, floored at beam_l.
    let n_pivots = ((4.0 * (n as f64).sqrt()) as usize)
        .max(beam_l)
        .min(2048)
        .min(n);
    let stridep = (n / n_pivots).max(1);
    let pivots: Vec<Id> = (0..n).step_by(stridep).map(|i| i as Id).collect();
    let np = pivots.len();
    let n_seed = 16usize.min(np);
    let n_route = ROUTE_RERANK.max(n_seed).min(np);
    // Pivot rows packed contiguously, plus their squared norms.
    let mut pmat = vec![0.0f32; np * d];
    for (j, &p) in pivots.iter().enumerate() {
        pmat[j * d..(j + 1) * d].copy_from_slice(data.row(p as usize));
    }
    let pnorm: Vec<f32> = pmat
        .chunks(d.max(1))
        .map(|r| r.iter().map(|&x| x * x).sum())
        .collect();

    let mut indices = vec![0 as Id; n_q * stride];
    let mut distances = vec![0.0f32; n_q * stride];

    indices
        .par_chunks_mut(stride * QUERY_BLOCK)
        .zip(distances.par_chunks_mut(stride * QUERY_BLOCK))
        .enumerate()
        .for_each_init(
            || {
                (
                    Scratch::new(n),
                    vec![0.0f32; QUERY_BLOCK * np],
                    Vec::<(f32, u32)>::with_capacity(np),
                    Vec::<Id>::with_capacity(n_seed),
                )
            },
            |(scratch, gram, pv, seeds), (b, (idx_blk, dist_blk))| {
                let q0 = b * QUERY_BLOCK;
                let bq = idx_blk.len() / stride.max(1);
                let qs = &queries[q0 * d..(q0 + bq) * d];
                // gram[j, p] = q_j · pivot_p   (bq × np, row-major)
                // SAFETY: qs is bq×d, pmat is np×d (read as d×np), gram holds
                // QUERY_BLOCK×np ≥ bq×np floats.
                unsafe {
                    matrixmultiply::sgemm(
                        bq,
                        d,
                        np,
                        1.0,
                        qs.as_ptr(),
                        d as isize,
                        1,
                        pmat.as_ptr(),
                        1,
                        d as isize,
                        0.0,
                        gram.as_mut_ptr(),
                        np as isize,
                        1,
                    );
                }
                for j in 0..bq {
                    let q = &qs[j * d..(j + 1) * d];
                    let g = &gram[j * np..(j + 1) * np];
                    pv.clear();
                    pv.extend(
                        g.iter()
                            .zip(&pnorm)
                            .enumerate()
                            .map(|(p, (&dot, &nn))| (nn - 2.0 * dot, p as u32)),
                    );
                    if np > n_route {
                        pv.select_nth_unstable_by(n_route, |a, b| a.0.total_cmp(&b.0));
                        pv.truncate(n_route);
                    }
                    // Exact distances for the shortlist; keep the nearest n_seed.
                    for e in pv.iter_mut() {
                        let id = pivots[e.1 as usize];
                        *e = (data.sq_dist_to(id as usize, q), id);
                    }
                    if pv.len() > n_seed {
                        pv.select_nth_unstable_by(n_seed, |a, b| a.0.partial_cmp(&b.0).unwrap());
                        pv.truncate(n_seed);
                    }
                    seeds.clear();
                    seeds.extend(pv.iter().map(|&(_, id)| id));

                    let mut res = beam_search(data, graph, seeds, q, beam_l, scratch);
                    res.truncate(stride);
                    // Pad short results (tiny graphs) by repeating the last id.
                    while res.len() < stride {
                        let pad = res.last().copied().unwrap_or((graph.entry, 0.0));
                        res.push(pad);
                    }
                    let idx_row = &mut idx_blk[j * stride..(j + 1) * stride];
                    let dist_row = &mut dist_blk[j * stride..(j + 1) * stride];
                    for (slot, &(id, d2)) in res.iter().enumerate() {
                        idx_row[slot] = id;
                        dist_row[slot] = data.metric.emit(d2);
                    }
                }
            },
        );

    SelfKnn {
        indices,
        distances,
        stride,
    }
}

#[cfg(test)]
mod cosine_query_tests {
    use super::*;
    use crate::metric::Metric;

    /// Regression: external cosine queries were not L2-normalized, so emitted
    /// distances were ‖q − b̂‖ instead of 1 − cos(q, b). Scaling a query must
    /// not change its cosine neighbours or distances.
    #[test]
    fn cosine_query_is_scale_invariant_and_in_cosine_units() {
        let (n, d) = (400usize, 8usize);
        let mut base = Vec::with_capacity(n * d);
        let mut s = 12345u64;
        for _ in 0..n * d {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            base.push(((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5);
        }
        let data = Dataset::new(&base, n, d, Metric::Cosine);
        // Exhaustive graph so search is exact and the test isolates distances.
        let adj: Vec<Vec<Id>> = (0..n)
            .map(|i| (0..n as Id).filter(|&j| j as usize != i).collect())
            .collect();
        let graph = Graph::from_adjacency(adj, 0);
        let q: Vec<f32> = base[..d].to_vec();
        let q_scaled: Vec<f32> = q.iter().map(|x| x * 7.5).collect();
        let sp = SearchParams { beam_l: 32 };
        let a = knn_query(&data, &graph, &q, 1, 5, &sp);
        let b = knn_query(&data, &graph, &q_scaled, 1, 5, &sp);
        assert_eq!(a.indices, b.indices);
        for (x, y) in a.distances.iter().zip(&b.distances) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
        // Query 0 is base row 0: nearest is itself at cosine distance ~0,
        // and every cosine distance lies in [0, 2].
        assert_eq!(a.indices[0], 0);
        assert!(a.distances[0].abs() < 1e-5);
        assert!(a.distances.iter().all(|&x| (0.0..=2.0).contains(&x)));
    }
}
