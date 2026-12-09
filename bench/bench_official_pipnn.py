"""Cross-check this Rust PiPNN against the authors' official C++ PiPNN.

The official implementation (https://github.com/ParAlg/PiPNN, built on
ParlayANN) is x86-only (AVX2 intrinsics), so this runs on an x86_64 Linux
runner via .github/workflows/official-pipnn-x86.yml. Both implementations see
the same base vectors, the same queries and the same exact ground truth, on the
same machine, using all cores.

    python bench/bench_official_pipnn.py --official /path/to/neighbors-pipnn \
        --dataset sift --n-sub 0

Datasets:
  * sift    — SIFT-1M (128-d) held-out queries, recall@10. The paper's regime.
  * synth50 — 50-d clustered PCA-like data, 10k *base points used as queries*,
              recall@15 including self. Close to the scanpy self-kNN regime.

What is compared:
  * build time — the official binary's own "Graph built in" timer (excludes
    file loading) vs. the wall time of constructing `PiPNNIndex`.
  * recall vs QPS — each implementation's own beam search, swept over its beam
    width. The official binary measures each setting once after a warm-up
    pass over the base; ours takes the best of 3 after a warm-up.
  * graph degree — average / max out-degree of each final graph.

Recall definitions match: the ground-truth file given to the official binary has
exactly k columns, so its tie-extension never triggers and it scores the same
|reported ∩ exact| / k as `recall()` below.

Output: bench/official_pipnn_<dataset>.json, .png, and the official binary's
raw log bench/official_pipnn_<dataset>.log
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


# ---------------------------------------------------------------- data

def load_sift(n_sub):
    import bench_ann_isorecall as iso

    iso.K = 10
    base, query, gt = iso.load("sift", n_sub or None)
    return base, query, gt[:, :10], 10


def load_synth50(n):
    from bench_matched_recall import make_data
    from sklearn.neighbors import NearestNeighbors

    k = 15
    base = make_data(n)
    qidx = np.random.default_rng(1).choice(n, 10_000, replace=False)
    query = np.ascontiguousarray(base[qidx])
    # Self is the true first neighbour of a base point used as a query; both
    # implementations are scored against the same self-inclusive top-k.
    _, gt = NearestNeighbors(n_neighbors=k).fit(base).kneighbors(query)
    return base, query, gt.astype(np.int64), k


def write_fbin(path, X):
    X = np.ascontiguousarray(X, dtype=np.float32)
    with open(path, "wb") as f:
        np.array(X.shape, dtype=np.uint32).tofile(f)
        X.tofile(f)


def write_gt(path, ids):
    """ParlayANN ground truth: int32 n, int32 k, uint32 ids[n*k], float32 dists[n*k].
    Distances are not read when computing recall (it recomputes them), so zeros
    are fine."""
    ids = np.ascontiguousarray(ids, dtype=np.uint32)
    with open(path, "wb") as f:
        np.array(ids.shape, dtype=np.int32).tofile(f)
        ids.tofile(f)
        np.zeros(ids.shape, dtype=np.float32).tofile(f)


def recall(approx, gt, k):
    return float(np.mean([len(set(approx[i, :k]) & set(gt[i, :k])) / k
                          for i in range(len(gt))]))


# ---------------------------------------------------------------- official

SEARCH_RE = re.compile(
    r"search: Q=(?P<Q>\d+), k=(?P<k>\d+), limit=(?P<limit>\d+), dlimit=(?P<dlimit>\d+), "
    r"recall=(?P<recall>[\d.eE+-]+), visited=[\d.eE+-]+, comparisons=[\d.eE+-]+, "
    r"QPS=(?P<qps>[\d.eE+-]+)")


def run_official(binary, workdir, k, alpha, extra, logpath):
    args = [
        str(binary),
        "-base_path", str(workdir / "base.fbin"),
        "-query_path", str(workdir / "query.fbin"),
        "-gt_path", str(workdir / "gt.bin"),
        "-k", str(k),
        # README "sane defaults" (ParAlg/PiPNN), minus -vary_degree, which only
        # adds degree-limited search settings to the sweep.
        "-presearch", "-alpha", str(alpha), "-num_clusters", "1",
        "-fanout", "30", "-fanout_scheme", "10,3", "-cluster_size", "1024",
        "-mst_deg", "2", "-multi_pivot", "-prune", "-prune_all",
        "-prune_degree", "64", "-top_level_leaders", "1000",
        "-fraction_leaders", "0.005", "-hash_bits", "12",
        "-leaf_method", "EigenKNN", "-verbose",
        *extra,
    ]
    print("  $", " ".join(args), flush=True)
    t = time.perf_counter()
    proc = subprocess.run(args, capture_output=True, text=True)
    wall = time.perf_counter() - t
    logpath.write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"official binary exited {proc.returncode}; see {logpath}")
    out = proc.stdout
    build = float(re.search(r"Graph built in ([\d.eE+-]+) seconds", out).group(1))
    deg = re.search(r"Graph has average degree ([\d.eE+-]+) and maximum degree (\d+)", out)
    pts = []
    for m in SEARCH_RE.finditer(out):
        # Keep plain beam-width settings (limit == n, full degree); the
        # "limited accuracy" and "best accuracy" extras use other knobs.
        pts.append({"beam": int(m["Q"]), "limit": int(m["limit"]),
                    "dlimit": int(m["dlimit"]), "recall": float(m["recall"]),
                    "qps": float(m["qps"])})
    print(f"  [official build {build:.2f}s, avg deg {float(deg[1]):.1f}, "
          f"max deg {deg[2]}, process wall {wall:.1f}s, {len(pts)} search points]",
          flush=True)
    return {"build_s": build, "avg_deg": float(deg[1]), "max_deg": int(deg[2]),
            "process_wall_s": wall, "points": pts}


# ---------------------------------------------------------------- ours

def run_ours(base, query, gt, k, runs, beams):
    from pipnn import PiPNNIndex

    tb = time.perf_counter()
    idx = PiPNNIndex(base, runs=runs, random_state=0)
    build = time.perf_counter() - tb
    info = {"build_s": build, "runs": runs, "points": []}
    for attr in ("avg_degree", "max_degree"):
        if hasattr(idx, attr):
            info[attr] = float(getattr(idx, attr))
    print(f"  [ours runs={runs} build {build:.2f}s]", flush=True)
    for bl in beams:
        fn = lambda bl=bl: idx.query(query, n_neighbors=k, beam_L=bl)[0]
        fn()
        best = float("inf")
        for _ in range(3):
            t = time.perf_counter()
            ids = fn()
            best = min(best, time.perf_counter() - t)
        r = recall(np.asarray(ids), gt, k)
        info["points"].append({"beam": bl, "recall": r, "qps": len(query) / best})
        print(f"  ours runs={runs} beam_L={bl:5d} | recall={r:.4f} | "
              f"{len(query) / best:9.0f} q/s", flush=True)
    return info


# ---------------------------------------------------------------- report

def pareto(points):
    pts = sorted(points, key=lambda p: (-p["recall"], -p["qps"]))
    front, best_qps = [], -1.0
    for p in pts:
        if p["qps"] > best_qps:
            front.append(p)
            best_qps = p["qps"]
    return sorted(front, key=lambda p: p["recall"])


def qps_at(points, target):
    """Best QPS among settings reaching `target` recall (None if none do)."""
    ok = [p["qps"] for p in points if p["recall"] >= target]
    return max(ok) if ok else None


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [2, 1]})
    series = [("official C++ (ParAlg/PiPNN)", res["official"], "s-", "#e76f51")]
    cols = ["#2a9d8f", "#1d7268", "#155d55"]
    for i, o in enumerate(res["ours"]):
        series.append((f"this repo (runs={o['runs']})", o, "o-", cols[i % 3]))
    for name, s, mk, col in series:
        f = pareto(s["points"])
        ax[0].plot([p["recall"] for p in f], [p["qps"] for p in f], mk, color=col, label=name)
    ax[0].set_yscale("log")
    ax[0].set_xlabel(f"recall@{res['k']} (vs exact)")
    ax[0].set_ylabel("queries / sec (log)")
    ax[0].set_title("Query throughput (Pareto front of each sweep)")
    ax[0].grid(True, which="both", alpha=0.3)
    ax[0].legend()
    names = [s[0].replace(" (", "\n(") for s in series]
    bars = ax[1].bar(names, [s[1]["build_s"] for s in series],
                     color=["#e76f51"] + cols[:len(series) - 1])
    ax[1].bar_label(bars, fmt="%.1fs", padding=3)
    ax[1].set_ylabel("index build time (s)")
    ax[1].set_title("Build time")
    ax[1].tick_params(axis="x", labelsize=8)
    fig.suptitle(f"PiPNN: official C++ vs this Rust implementation — {res['dataset']} "
                 f"({res['n']}×{res['d']}, {res['nq']} queries, {res['cpus']} CPUs)",
                 y=1.03)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")


def main():
    import os

    ap = argparse.ArgumentParser()
    ap.add_argument("--official", required=True, help="path to neighbors-pipnn binary")
    ap.add_argument("--dataset", choices=["sift", "synth50"], default="sift")
    ap.add_argument("--n-sub", type=int, default=0,
                    help="sift: subsample base (0 = full 1M); synth50: base size")
    ap.add_argument("--alpha", type=float, default=1.2)
    ap.add_argument("--official-extra", default="", help="extra args for the binary")
    args = ap.parse_args()

    if args.dataset == "sift":
        base, query, gt, k = load_sift(args.n_sub)
    else:
        base, query, gt, k = load_synth50(args.n_sub or 200_000)
    n, d = base.shape
    print(f"\n{args.dataset}: base={n}x{d} queries={len(query)} recall@{k}\n", flush=True)

    work = HERE / "data" / f"official_{args.dataset}_{n}"
    work.mkdir(parents=True, exist_ok=True)
    write_fbin(work / "base.fbin", base)
    write_fbin(work / "query.fbin", query)
    write_gt(work / "gt.bin", gt)

    res = {"dataset": args.dataset, "n": n, "d": d, "nq": len(query), "k": k,
           "cpus": os.cpu_count(), "alpha": args.alpha}
    stem = HERE / f"official_pipnn_{args.dataset}"
    print("official C++ PiPNN:", flush=True)
    res["official"] = run_official(args.official, work, k, args.alpha,
                                   args.official_extra.split(), stem.with_suffix(".log"))
    print("\nthis repo (PiPNNIndex):", flush=True)
    res["ours"] = [run_ours(base, query, gt, k, 1, [16, 32, 64, 128, 256, 512, 1024]),
                   run_ours(base, query, gt, k, 3, [64, 256, 1024, 4096])]

    print("\nsummary:")
    print(f"  build: official {res['official']['build_s']:.2f}s | "
          + " | ".join(f"ours runs={o['runs']} {o['build_s']:.2f}s" for o in res["ours"]))
    for target in (0.90, 0.95, 0.99, 0.995):
        row = [f"official {qps_at(res['official']['points'], target) or float('nan'):9.0f}"]
        row += [f"ours runs={o['runs']} {qps_at(o['points'], target) or float('nan'):9.0f}"
                for o in res["ours"]]
        print(f"  q/s @ recall≥{target}: " + " | ".join(row))
    with open(stem.with_suffix(".json"), "w") as f:
        json.dump(res, f, indent=2)
    plot(res, stem.with_suffix(".png"))
    print(f"wrote {stem.name}.{{json,png,log}}")


if __name__ == "__main__":
    main()
