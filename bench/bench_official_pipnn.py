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

Before/after: run once with an older build of this repo installed and
`--skip-official --tag before` (writes official_pipnn_<dataset>_before.json),
then normally; the normal run folds the "before" arms into its summary and plot,
so all three come from the same runner.

Output: bench/official_pipnn_<dataset>.json, .png, and the official binary's
raw log bench/official_pipnn_<dataset>.log
"""

import argparse
import json
import re
import shutil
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


def self_query(base, k=15, nq=10_000):
    """Use `nq` random base points as queries (the scanpy self-kNN regime).
    Self is the true first neighbour; both implementations are scored against
    the same self-inclusive top-k."""
    from sklearn.neighbors import NearestNeighbors

    base = np.ascontiguousarray(base, dtype=np.float32)
    qidx = np.random.default_rng(1).choice(len(base), nq, replace=False)
    query = np.ascontiguousarray(base[qidx])
    _, gt = NearestNeighbors(n_neighbors=k).fit(base).kneighbors(query)
    return base, query, gt.astype(np.int64), k


def load_synth50(n):
    from bench_matched_recall import make_data

    return self_query(make_data(n))


def load_tahoe(n):
    """Real cells: Tahoe-100M PCA(50) from bench/tahoe_prep.py --n <n>."""
    path = HERE / "tahoe_cache" / f"X_pca_{n}.npy"
    if not path.exists():
        raise SystemExit(f"{path} missing; run: python bench/tahoe_prep.py --n {n}")
    return self_query(np.load(path))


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


# The paper's / README's defaults. Multi-level fanout "10,3" puts each point in
# ~30 leaves; leaves hold <= 1024 points; leaf graphs are bi-directed 2-NN.
PAPER_FLAGS = {
    "-alpha": "1.2", "-num_clusters": "1", "-fanout": "30", "-fanout_scheme": "10,3",
    "-cluster_size": "1024", "-mst_deg": "2", "-prune_degree": "64",
    "-top_level_leaders": "1000", "-fraction_leaders": "0.005", "-hash_bits": "12",
}
# Boolean switches. -vary_degree is left out: it only adds degree-limited
# search settings to the sweep.
PAPER_SWITCHES = ["-presearch", "-multi_pivot", "-prune", "-prune_all", "-verbose"]


def parse_config(spec):
    """'name' or 'name:-flag value -flag value'. Flags override PAPER_FLAGS."""
    name, _, rest = spec.partition(":")
    toks = rest.split()
    flags = dict(zip(toks[0::2], toks[1::2]))
    return name, flags


def run_official(binary, workdir, k, alpha, config, logpath, graph_out=None, wrapper=None):
    name, override = config
    flags = {**PAPER_FLAGS, "-alpha": str(alpha), **override}
    timev = ["/usr/bin/time", "-v"] if sys.platform.startswith("linux") else []
    args = [*timev, *(wrapper or []), str(binary),
            "-base_path", str(workdir / "base.fbin"),
            "-query_path", str(workdir / "query.fbin"),
            "-gt_path", str(workdir / "gt.bin"),
            "-k", str(k)]
    if graph_out:
        args += ["-graph_outfile", str(graph_out)]
    for key, val in flags.items():
        args += [key, val]
    args += PAPER_SWITCHES
    print(f"  [{name}] $", " ".join(args), flush=True)
    t = time.perf_counter()
    proc = subprocess.run(args, capture_output=True, text=True)
    wall = time.perf_counter() - t
    logpath.write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"official binary exited {proc.returncode}; see {logpath}")
    out = proc.stdout
    build = float(re.search(r"Graph built in ([\d.eE+-]+) seconds", out).group(1))
    deg = re.search(r"Graph has average degree ([\d.eE+-]+) and maximum degree (\d+)", out)
    phases = {m[1]: float(m[2]) for m in
              re.finditer(r"Parlay time: ([a-zA-Z ]+?) time: ([\d.eE+-]+)", out)}
    mem = {}
    for key, pat in (("max_rss_gb", r"Maximum resident set size \(kbytes\): (\d+)"),
                     ("major_faults", r"Major \(requiring I/O\) page faults: (\d+)"),
                     ("cpu_percent", r"Percent of CPU this job got: (\d+)%")):
        m = re.search(pat, proc.stderr)
        if m:
            mem[key] = int(m[1]) / 1e6 if key == "max_rss_gb" else int(m[1])
    pts = [{"beam": int(m["Q"]), "limit": int(m["limit"]), "dlimit": int(m["dlimit"]),
            "recall": float(m["recall"]), "qps": float(m["qps"])}
           for m in SEARCH_RE.finditer(out)]
    print(f"  [{name}] build {build:.2f}s ({', '.join(f'{k} {v:.1f}s' for k, v in phases.items())}); "
          f"avg deg {float(deg[1]):.1f}, max deg {deg[2]}; wall {wall:.1f}s; {mem}; "
          f"{len(pts)} search points", flush=True)
    return {"name": name, "flags": flags, "build_s": build, "phases": phases,
            "avg_deg": float(deg[1]), "max_deg": int(deg[2]),
            "process_wall_s": wall, "resources": mem, "points": pts}


def graph_connectivity(path, gt):
    """Load a ParlayANN graph (uint32 n, maxdeg, sizes[n], edges) and report how
    much of it a search starting at node 0 (the binary's fixed start) can reach."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components

    raw = np.fromfile(path, dtype=np.uint32)
    n = int(raw[0])
    sizes = raw[2:2 + n].astype(np.int64)
    edges = raw[2 + n:2 + n + sizes.sum()]
    indptr = np.concatenate([[0], np.cumsum(sizes)])
    A = csr_matrix((np.ones(len(edges), np.int8), edges, indptr), shape=(n, n))
    reach = np.zeros(n, bool)
    reach[breadth_first_order(A, 0, directed=True, return_predecessors=False)] = True
    n_scc, _ = connected_components(A, directed=True, connection="strong")
    n_wcc, _ = connected_components(A, directed=True, connection="weak")
    top1 = gt[:, 0]
    res = {"n": n, "reachable_from_0": float(reach.mean()),
           "queries_top1_reachable": float(reach[top1].mean()),
           "queries_all_k_reachable": float(reach[gt].all(axis=1).mean()),
           "strong_components": int(n_scc), "weak_components": int(n_wcc),
           "zero_out_degree": int((sizes == 0).sum())}
    print("  graph connectivity:", res, flush=True)
    return res


# ---------------------------------------------------------------- ours

def run_ours(base, query, gt, k, runs, beams, reprune=False):
    from pipnn import PiPNNIndex

    kw = {"reprune": True} if reprune else {}
    label = f"runs={runs}" + (" reprune" if reprune else "")
    tb = time.perf_counter()
    idx = PiPNNIndex(base, runs=runs, random_state=0, **kw)
    build = time.perf_counter() - tb
    info = {"build_s": build, "runs": runs, "points": [], "label": label,
            "reprune": bool(reprune)}
    for attr in ("avg_degree", "max_degree"):
        if hasattr(idx, attr):
            info[attr] = float(getattr(idx, attr))
    print(f"  [ours {label} build {build:.2f}s]", flush=True)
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
        print(f"  ours {label} beam_L={bl:5d} | recall={r:.4f} | "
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
    ocols = ["#e76f51", "#f4a261", "#b5651d", "#8d3b20"]
    series = [(f"official C++\n[{o['name']}]", o, "s-", ocols[i % 4])
              for i, o in enumerate(res["official"])]
    gcols = ["#9aa5b1", "#6b7785"]
    for i, o in enumerate(res.get("ours_before", [])):
        series.append((f"this repo, before\n(runs={o['runs']})", o, "o--", gcols[i % 2]))
    cols = ["#2a9d8f", "#1d7268", "#264653", "#5e548e"]
    for i, o in enumerate(res["ours"]):
        lab = o.get("label", f"runs={o['runs']}")
        series.append((f"this repo\n({lab})", o, "o-", cols[i % 4]))
    for name, s, mk, col in series:
        f = pareto(s["points"])
        ax[0].plot([p["recall"] for p in f], [p["qps"] for p in f], mk, color=col,
                   label=name.replace("\n", " "))
    ax[0].set_yscale("log")
    ax[0].set_xlim(0.85, 1.002)  # the high-recall end is what a k-NN graph needs
    ax[0].set_xlabel(f"recall@{res['k']} (vs exact)")
    ax[0].set_ylabel("queries / sec (log)")
    ax[0].set_title("Query throughput (Pareto front of each sweep)")
    ax[0].grid(True, which="both", alpha=0.3)
    ax[0].legend()
    names = [s[0].replace("official C++", "official").replace("this repo, before", "before")
             .replace("this repo", "now" if res.get("ours_before") else "this repo")
             for s in series]
    bars = ax[1].bar(names, [s[1]["build_s"] for s in series],
                     color=[s[3] for s in series])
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
    ap.add_argument("--official", default="", help="path to neighbors-pipnn binary")
    ap.add_argument("--dataset", choices=["sift", "synth50", "tahoe"], default="sift")
    ap.add_argument("--n-sub", type=int, default=0,
                    help="sift: subsample base (0 = full 1M); synth50/tahoe: number of cells")
    ap.add_argument("--alpha", type=float, default=1.2)
    ap.add_argument("--config", action="append", default=[],
                    help="official config 'name' or 'name:-flag val ...' (repeatable); "
                         "default: the paper's settings")
    ap.add_argument("--graph-check", action="store_true",
                    help="save the first config's graph and measure reachability from node 0")
    ap.add_argument("--profile", default="",
                    help="name of a config to run under `perf record` (writes perf.data)")
    ap.add_argument("--skip-ours", action="store_true")
    ap.add_argument("--skip-official", action="store_true",
                    help="only run this repo's arms (e.g. against an older build)")
    ap.add_argument("--reprune", action="store_true",
                    help="also run this repo with reprune=True (runs=1 and 3)")
    ap.add_argument("--tag", default="",
                    help="suffix for the output files, e.g. 'before'")
    args = ap.parse_args()

    if args.dataset == "sift":
        base, query, gt, k = load_sift(args.n_sub)
    elif args.dataset == "tahoe":
        base, query, gt, k = load_tahoe(args.n_sub or 200_000)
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
    stem = HERE / (f"official_pipnn_{args.dataset}" + (f"_{args.tag}" if args.tag else ""))
    configs = [parse_config(c) for c in (args.config or ["paper"])]
    if args.skip_official:
        configs = []
    elif not args.official:
        ap.error("--official is required unless --skip-official is given")
    if args.profile and not shutil.which("perf"):
        print("  [perf not found; profiling skipped]")
        args.profile = ""
    print("official C++ PiPNN:", flush=True)
    res["official"] = []
    for i, cfg in enumerate(configs):
        graph = work / "official.graph" if (args.graph_check and i == 0) else None
        wrapper = (["perf", "record", "-F", "199", "-o", str(HERE / "perf.data"), "--"]
                   if cfg[0] == args.profile else None)
        r = run_official(args.official, work, k, args.alpha, cfg,
                         stem.parent / f"{stem.name}_{cfg[0]}.log", graph, wrapper)
        if graph:
            r["graph"] = graph_connectivity(graph, gt)
        res["official"].append(r)
    res["ours"] = []
    if not args.skip_ours:
        print("\nthis repo (PiPNNIndex):", flush=True)
        fine = [10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256,
                320, 384, 512, 768, 1024]
        coarse = [16, 32, 64, 128, 256, 512]
        res["ours"] = [run_ours(base, query, gt, k, 1, fine),
                       run_ours(base, query, gt, k, 3, coarse)]
        if args.reprune:
            res["ours"] += [run_ours(base, query, gt, k, 1, fine, reprune=True),
                            run_ours(base, query, gt, k, 3, coarse, reprune=True)]
    before = HERE / f"official_pipnn_{args.dataset}_before.json"
    if not args.tag and before.exists():
        res["ours_before"] = json.load(open(before))["ours"]

    def fmt(v):
        return "      n/a" if v is None else f"{v:9.0f}"
    arms = [(f"official[{o['name']}]", o) for o in res["official"]] + \
           [(f"before runs={o['runs']}", o) for o in res.get("ours_before", [])] + \
           [(f"ours {o.get('label', 'runs=%d' % o['runs'])}", o) for o in res["ours"]]
    print("\nsummary:")
    print("  build: " + " | ".join(f"{n} {o['build_s']:.2f}s" for n, o in arms))
    for target in (0.90, 0.95, 0.99, 0.995, 0.999):
        print(f"  q/s @ recall>={target}: "
              + " | ".join(f"{n} {fmt(qps_at(o['points'], target))}" for n, o in arms))
    with open(stem.with_suffix(".json"), "w") as f:
        json.dump(res, f, indent=2)
    if res["official"] or res["ours"]:
        plot(res, stem.with_suffix(".png"))
    print(f"wrote {stem.name}.{{json,png,log}}")
    if res["official"] or res.get("ours_before"):
        # Markdown table for the README / PR (q/s at each recall target).
        print(f"\n| {args.dataset} | build | " +
              " | ".join(f"q/s @ {t}" for t in (0.95, 0.99, 0.995, 0.999)) + " |")
        print("|---|---|" + "---|" * 4)
        for name, o in arms:
            print(f"| {name} | {o['build_s']:.1f}s | " +
                  " | ".join(fmt(qps_at(o["points"], t)).strip() for t in (0.95, 0.99, 0.995, 0.999)) + " |")


if __name__ == "__main__":
    main()
