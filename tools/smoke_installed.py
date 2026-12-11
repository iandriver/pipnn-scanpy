"""Smoke-test an *installed* pipnn (a built wheel or sdist), not the source tree.

Run from outside the repository so `import pipnn` resolves to site-packages:

    cd "$RUNNER_TEMP" && python /path/to/tools/smoke_installed.py [expected_version]

Checks that the compiled extension loads, that the scanpy transformer contract
holds, that recall against brute force is high for both metrics, and that the
external-query paths (`transform` on new data, `PiPNNIndex`, `query_knn`) work.
Needs only pipnn's own dependencies (numpy, scipy, scikit-learn).
"""

import platform
import sys
import sysconfig
from pathlib import Path

import numpy as np

import pipnn
from pipnn import PiPNNIndex, PiPNNTransformer, query_knn, self_knn_graph

K = 15


def brute(base, queries, k, metric):
    if metric == "cosine":
        b = base / np.linalg.norm(base, axis=1, keepdims=True)
        q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
        d = 1.0 - q @ b.T
    else:
        d = ((queries[:, None, :] - base[None, :, :]) ** 2).sum(-1)
    return np.argsort(d, axis=1)[:, :k]


def recall(found, exact):
    return float(np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(found, exact)]))


def main():
    expected = sys.argv[1] if len(sys.argv) > 1 else None
    ext = Path(pipnn._pipnn.__file__)
    print(f"pipnn {pipnn.__version__} from {ext}")
    print(f"python {sys.version.split()[0]} {platform.machine()} {sysconfig.get_platform()}"
          f" gil={'disabled' if not getattr(sys, '_is_gil_enabled', lambda: True)() else 'enabled'}")
    assert "site-packages" in str(ext) or "dist-packages" in str(ext), \
        f"imported pipnn from {ext}, not from an installed package"
    if expected:
        assert pipnn.__version__ == expected.lstrip("v"), \
            f"version {pipnn.__version__} != expected {expected}"

    rng = np.random.default_rng(0)
    centers = rng.normal(size=(6, 24)) * 4
    X = np.vstack([c + rng.normal(size=(500, 24)) for c in centers]).astype(np.float32)
    rng.shuffle(X)
    fit_X, new_X = X[:2600], X[2600:]
    n = len(fit_X)

    for metric in ("euclidean", "cosine"):
        # scanpy contract: (n, n) CSR, k+1 stored entries per row, self first at 0.
        g = PiPNNTransformer(n_neighbors=K, metric=metric).fit_transform(fit_X)
        assert g.shape == (n, n) and g.format == "csr", (g.shape, g.format)
        assert np.all(np.diff(g.indptr) == K + 1)
        ids = g.indices.reshape(n, K + 1)
        assert np.all(ids[:, 0] == np.arange(n)), "self edge is not first"
        assert np.all(g.data.reshape(n, K + 1)[:, 0] == 0.0)
        exact = brute(fit_X, fit_X[:400], K + 1, metric)
        r_self = recall(ids[:400], exact)

        # transform on new data: (n_new, n) graph against the fitted points.
        t = PiPNNTransformer(n_neighbors=K, metric=metric).fit(fit_X)
        gn = t.transform(new_X)
        assert gn.shape == (len(new_X), n), gn.shape
        r_new = recall(gn.indices.reshape(len(new_X), K + 1), brute(fit_X, new_X, K + 1, metric))

        print(f"  {metric:9s} self-kNN recall@{K + 1} {r_self:.3f} | new-data recall {r_new:.3f}")
        assert r_self > 0.95 and r_new > 0.95, (metric, r_self, r_new)

    # Low-level APIs.
    ids, dists = self_knn_graph(fit_X, n_neighbors=K)
    assert ids.shape == dists.shape == (n, K + 1)
    qi, qd = query_knn(fit_X, new_X, n_neighbors=K)
    assert qi.shape == (len(new_X), K)
    idx = PiPNNIndex(fit_X, runs=2)
    pi, _ = idx.query(new_X, n_neighbors=K, beam_L=128)
    assert recall(pi, brute(fit_X, new_X, K, "euclidean")) > 0.95
    print("smoke test passed")


if __name__ == "__main__":
    main()
