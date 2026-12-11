//! BeamSearch / greedy graph search (paper Alg 1).
//!
//! From a seed set, repeatedly expand the closest not-yet-expanded node in the
//! beam, score its neighbors, and keep the `L` closest to `q`. Returns the beam
//! (≤ `L` closest points found), each with its squared distance.
//!
//! What keeps the loop cheap (most of it follows the authors' ParlayANN
//! `filtered_beam_search`):
//! * **Score each node once.** A per-query *seen* bitset records every node whose
//!   distance has been computed. A node that was scored and rejected (or later
//!   evicted) can never re-enter the beam — the admission bound only tightens —
//!   so skipping it changes nothing but saves the distance. Without this, about
//!   half of all distance computations re-scored nodes already seen. The bitset
//!   is `n/8` bytes (125 KB at 1M points, so it stays in L2) and only the words
//!   a query touched are cleared afterwards.
//! * **Gather, prefetch, then score.** The unseen neighbors of the expanded node
//!   are collected first and every one of their vectors is prefetched, so the
//!   scattered loads overlap instead of arriving one at a time.
//! * **Prefetch the next adjacency list** (the next unexpanded beam entry's)
//!   while the current node's neighbors are scored.
//! * **Cursor to the next node to expand** instead of rescanning the beam from
//!   the front on every step. Expanded entries carry a flag bit in the id.
//! * **Wider distance kernel on x86.** Portable builds target baseline x86-64
//!   (SSE2). If the CPU has AVX, the search runs an AVX kernel that performs the
//!   same per-lane operations in the same order, so distances are bit-identical
//!   to [`crate::metric::sq_l2`] — results don't depend on which kernel ran.

use crate::dataset::{Dataset, Id};
use crate::graph::Graph;

/// Top bit of a beam entry's id marks it as expanded (ids are < 2^31).
const EXPANDED: u32 = 1 << 31;

/// Per-thread reusable search state (avoids per-query `O(n)` allocation/zeroing).
pub struct Scratch {
    /// One bit per node: distance already computed for the current query.
    seen: Vec<u64>,
    /// Indices of `seen` words made non-zero by the current query.
    touched: Vec<u32>,
    /// Unseen neighbors of the node being expanded.
    cand: Vec<Id>,
}

impl Scratch {
    pub fn new(n: usize) -> Self {
        assert!(n < EXPANDED as usize, "beam search supports < 2^31 points");
        Scratch {
            seen: vec![0u64; n.div_ceil(64)],
            touched: Vec::with_capacity(256),
            cand: Vec::with_capacity(128),
        }
    }

    /// Mark `id` seen; returns `true` if it was not seen before.
    #[inline(always)]
    fn insert(&mut self, id: Id) -> bool {
        let w = (id >> 6) as usize;
        let bit = 1u64 << (id & 63);
        // SAFETY: `id < n` for every id stored in the graph / passed as a seed,
        // and `seen` holds `ceil(n/64)` words.
        let word = unsafe { self.seen.get_unchecked_mut(w) };
        if *word & bit != 0 {
            return false;
        }
        if *word == 0 {
            self.touched.push(w as u32);
        }
        *word |= bit;
        true
    }

    /// Reset only the words touched by the last query.
    fn clear(&mut self) {
        for &w in &self.touched {
            self.seen[w as usize] = 0;
        }
        self.touched.clear();
    }
}

/// Squared-L2 kernel used by the search loop.
trait Dist {
    fn dist(a: &[f32], b: &[f32]) -> f32;
}

struct Portable;
impl Dist for Portable {
    #[inline(always)]
    fn dist(a: &[f32], b: &[f32]) -> f32 {
        crate::metric::sq_l2(a, b)
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx")))]
struct Avx;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx")))]
impl Dist for Avx {
    #[inline(always)]
    fn dist(a: &[f32], b: &[f32]) -> f32 {
        // SAFETY: only reached through `beam_search_avx`, which is called after
        // a runtime AVX check.
        unsafe { crate::metric::sq_l2_avx(a, b) }
    }
}

/// Greedy beam search from `seeds`. Returns up to `beam_l` closest points to `q`,
/// sorted ascending by squared distance (ties keep insertion order). `scratch`
/// is reused across calls.
pub fn beam_search(
    data: &Dataset,
    graph: &Graph,
    seeds: &[Id],
    q: &[f32],
    beam_l: usize,
    scratch: &mut Scratch,
) -> Vec<(Id, f32)> {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx")))]
    {
        if std::arch::is_x86_feature_detected!("avx") {
            // SAFETY: AVX support was just checked.
            return unsafe { beam_search_avx(data, graph, seeds, q, beam_l, scratch) };
        }
    }
    search_impl::<Portable>(data, graph, seeds, q, beam_l, scratch)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx")))]
#[target_feature(enable = "avx")]
unsafe fn beam_search_avx(
    data: &Dataset,
    graph: &Graph,
    seeds: &[Id],
    q: &[f32],
    beam_l: usize,
    scratch: &mut Scratch,
) -> Vec<(Id, f32)> {
    search_impl::<Avx>(data, graph, seeds, q, beam_l, scratch)
}

/// Insert `(d2, id)` after any entries with an equal distance.
#[inline(always)]
fn insert_sorted(beam: &mut Vec<(f32, Id)>, d2: f32, id: Id) -> usize {
    let pos = beam.partition_point(|e| e.0 <= d2);
    beam.insert(pos, (d2, id));
    pos
}

#[inline(always)]
fn search_impl<D: Dist>(
    data: &Dataset,
    graph: &Graph,
    seeds: &[Id],
    q: &[f32],
    beam_l: usize,
    scratch: &mut Scratch,
) -> Vec<(Id, f32)> {
    let beam_l = beam_l.max(1);
    let mut beam: Vec<(f32, Id)> = Vec::with_capacity(beam_l + 1);
    for &s in seeds {
        if scratch.insert(s) {
            beam.push((D::dist(data.row(s as usize), q), s));
        }
    }
    // Stable sort: equal distances keep seed order.
    beam.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    beam.truncate(beam_l);

    let mut cursor = 0usize;
    loop {
        // Alg 1 line 4: closest unexpanded node in the beam. Entries before
        // `cursor` are all expanded.
        while cursor < beam.len() && beam[cursor].1 & EXPANDED != 0 {
            cursor += 1;
        }
        if cursor == beam.len() {
            break;
        }
        let p = beam[cursor].1;
        beam[cursor].1 = p | EXPANDED;
        // The next expansion is most likely the following unexpanded entry:
        // start loading its adjacency list now.
        if let Some(e) = beam[cursor + 1..].iter().find(|e| e.1 & EXPANDED == 0) {
            let nb = graph.neighbors(e.1 as usize);
            if !nb.is_empty() {
                Dataset::prefetch_ptr(nb.as_ptr() as *const u8);
                Dataset::prefetch_ptr(nb[nb.len() - 1..].as_ptr() as *const u8);
            }
        }

        // Line 5: gather unseen neighbors and prefetch their vectors.
        scratch.cand.clear();
        for &nbr in graph.neighbors(p as usize) {
            if scratch.insert(nbr) {
                data.prefetch_row_full(nbr as usize);
                scratch.cand.push(nbr);
            }
        }

        // Score them in adjacency order; keep the L closest (lines 6–8).
        let mut first_new = usize::MAX;
        for &nbr in &scratch.cand {
            let d2 = D::dist(data.row(nbr as usize), q);
            if beam.len() < beam_l || d2 < beam[beam.len() - 1].0 {
                let pos = insert_sorted(&mut beam, d2, nbr);
                first_new = first_new.min(pos);
                if beam.len() > beam_l {
                    beam.pop();
                }
            }
        }
        // Entries below the lowest insertion point did not move, so they are
        // still expanded; anything at or after it may not be.
        cursor = cursor.min(first_new);
    }

    scratch.clear();
    beam.into_iter()
        .map(|(d2, id)| (id & !EXPANDED, d2))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metric::Metric;

    /// The beam search before the seen-set / cursor rewrite, kept verbatim as
    /// a reference: the new loop must return exactly the same beam.
    fn reference(
        data: &Dataset,
        graph: &Graph,
        seeds: &[Id],
        q: &[f32],
        beam_l: usize,
    ) -> Vec<(Id, f32)> {
        let n = data.n;
        let mut visited = vec![false; n];
        let mut in_beam = vec![false; n];
        let mut beam: Vec<(f32, Id)> = Vec::with_capacity(beam_l + 1);
        for &s in seeds {
            if !in_beam[s as usize] {
                beam.push((data.sq_dist_to(s as usize, q), s));
                in_beam[s as usize] = true;
            }
        }
        beam.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        if beam.len() > beam_l {
            for &(_, id) in &beam[beam_l..] {
                in_beam[id as usize] = false;
            }
            beam.truncate(beam_l);
        }
        loop {
            let Some(k) = beam.iter().position(|&(_, id)| !visited[id as usize]) else {
                break;
            };
            let p = beam[k].1;
            visited[p as usize] = true;
            for &nbr in graph.neighbors(p as usize) {
                let ni = nbr as usize;
                if in_beam[ni] {
                    continue;
                }
                let d2 = data.sq_dist_to(ni, q);
                if beam.len() < beam_l || d2 < beam[beam.len() - 1].0 {
                    let pos = beam
                        .binary_search_by(|probe| {
                            probe
                                .0
                                .partial_cmp(&d2)
                                .unwrap()
                                .then(std::cmp::Ordering::Less)
                        })
                        .unwrap_or_else(|e| e);
                    beam.insert(pos, (d2, nbr));
                    in_beam[ni] = true;
                    if beam.len() > beam_l {
                        let (_, evicted) = beam.pop().unwrap();
                        in_beam[evicted as usize] = false;
                    }
                }
            }
        }
        beam.into_iter().map(|(d2, id)| (id, d2)).collect()
    }

    fn lcg_data(n: usize, d: usize, seed: u64, levels: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n * d)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                // Few distinct levels → many exact distance ties.
                ((s >> 33) % levels) as f32
            })
            .collect()
    }

    fn random_graph(n: usize, deg: usize, seed: u64) -> Graph {
        let mut s = seed;
        let adj = (0..n)
            .map(|_| {
                (0..deg)
                    .map(|_| {
                        s = s
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        ((s >> 33) % n as u64) as Id
                    })
                    .collect()
            })
            .collect();
        Graph::from_adjacency(adj, 0)
    }

    #[test]
    fn matches_reference_beam_search() {
        for &(n, d, levels) in &[(3000usize, 13usize, 4u64), (2000, 50, 1000), (1500, 128, 3)] {
            let flat = lcg_data(n, d, 7, levels);
            let data = Dataset::new(&flat, n, d, Metric::L2);
            let graph = random_graph(n, 24, 11);
            let queries = lcg_data(40, d, 99, levels);
            let mut scratch = Scratch::new(n);
            for (qi, q) in queries.chunks(d).enumerate() {
                let seeds: Vec<Id> = (0..1 + qi % 5)
                    .map(|j| ((qi * 37 + j * 101) % n) as Id)
                    .collect();
                for &l in &[1usize, 10, 64, 300] {
                    let got = beam_search(&data, &graph, &seeds, q, l, &mut scratch);
                    let want = reference(&data, &graph, &seeds, q, l);
                    assert_eq!(got.len(), want.len());
                    for (g, w) in got.iter().zip(&want) {
                        assert_eq!(g.0, w.0, "n={n} d={d} L={l} q={qi}");
                        assert_eq!(g.1.to_bits(), w.1.to_bits());
                    }
                }
            }
        }
    }
}
