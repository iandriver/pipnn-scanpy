"""Contract + recall checks across every available NN backend.

PiPNN always runs; glass runs only where pyglass is importable (e.g. the Docker
x86_64 image), so this same test validates GlassTransformer there.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import issparse
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import bench_lib as bl  # noqa: E402


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(6, 32)) * 6
    X = np.vstack([c + rng.normal(size=(400, 32)) for c in centers]).astype(np.float32)
    return X


# One (name, make_transformer) per available backend.
BACKENDS = list(bl.available_backends(15).items())
IDS = [name for name, _ in BACKENDS]


@pytest.mark.parametrize("name,make", BACKENDS, ids=IDS)
def test_csr_contract(name, make, data):
    k = 15
    g = make().fit_transform(data)
    n = data.shape[0]
    # Either sparse class is fine for scanpy: pynndescent >= 0.8 returns a
    # csr_array, the other backends a csr_matrix.
    assert issparse(g) and g.format == "csr", f"{name}: expected CSR, got {type(g)}"
    assert g.shape == (n, n)
    counts = np.diff(g.indptr)
    assert np.all(counts == k + 1), f"{name}: expected k+1 entries/row"
    for i in range(0, n, 53):
        s = g.indptr[i]
        assert g.indices[s] == i, f"{name}: self edge not first in row {i}"
        # self edge must be the explicit, near-zero first entry (sklearn's exact
        # backend yields ~5e-7 from float32 sqrt rather than a hard 0.0).
        assert g.data[s] <= 1e-4, f"{name}: self edge not ~zero ({g.data[s]})"
        row = g.data[g.indptr[i]:g.indptr[i + 1]]
        assert np.all(np.diff(row) >= -1e-6), f"{name}: distances not sorted"


@pytest.mark.parametrize("name,make", BACKENDS, ids=IDS)
def test_recall_vs_exact(name, make, data):
    k = 15
    g = make().fit_transform(data)
    approx = bl.knn_from_obsp_like(g, k) if hasattr(bl, "knn_from_obsp_like") else None
    # derive neighbors directly from the returned CSR
    n = data.shape[0]
    approx = np.full((n, k), -1, dtype=np.int64)
    for i in range(n):
        s, e = g.indptr[i], g.indptr[i + 1]
        cols, vals = g.indices[s:e], g.data[s:e]
        order = np.argsort(vals)
        approx[i] = [c for c in cols[order] if c != i][:k]

    _, exact = NearestNeighbors(n_neighbors=k + 1).fit(data).kneighbors(data)
    exact = exact[:, 1:]
    recall = np.mean([len(set(approx[i]) & set(exact[i])) / k for i in range(n)])
    # IVF-PQ is a *lossy* product-quantized index — expected lower recall (its
    # value is speed/memory, not accuracy); other backends should be high.
    floor = 0.50 if "ivfpq" in name else 0.90
    assert recall >= floor, f"{name}: recall {recall:.3f} below {floor}"


def test_faiss_flat_exact(data):
    """faiss-flat (IndexFlatL2) is exact → recall ≈ 1.0; also checks the contract."""
    faiss = pytest.importorskip("faiss")
    from pipnn.contrib import FaissTransformer

    k = 15
    g = FaissTransformer(n_neighbors=k, index_type="flat").fit_transform(data)
    n = data.shape[0]
    assert g.shape == (n, n)
    assert np.all(np.diff(g.indptr) == k + 1)
    approx = np.full((n, k), -1, dtype=np.int64)
    for i in range(n):
        s, e = g.indptr[i], g.indptr[i + 1]
        order = np.argsort(g.data[s:e])
        approx[i] = [c for c in g.indices[s:e][order] if c != i][:k]
    _, exact = NearestNeighbors(n_neighbors=k + 1).fit(data).kneighbors(data)
    exact = exact[:, 1:]
    recall = np.mean([len(set(approx[i]) & set(exact[i])) / k for i in range(n)])
    assert recall >= 0.99, f"faiss-flat recall {recall:.3f} not exact"


def test_hnsw_sq8_contract_and_recall(data):
    """The SQ8-quantized HNSW path (not in the default registry) still satisfies
    the CSR contract and reaches usable recall."""
    from pipnn.contrib import HnswTransformer

    k = 15
    g = HnswTransformer(n_neighbors=k, quantize="sq8").fit_transform(data)
    n = data.shape[0]
    assert g.shape == (n, n)
    assert np.all(np.diff(g.indptr) == k + 1)
    approx = np.full((n, k), -1, dtype=np.int64)
    for i in range(n):
        s, e = g.indptr[i], g.indptr[i + 1]
        order = np.argsort(g.data[s:e])
        approx[i] = [c for c in g.indices[s:e][order] if c != i][:k]
    _, exact = NearestNeighbors(n_neighbors=k + 1).fit(data).kneighbors(data)
    exact = exact[:, 1:]
    recall = np.mean([len(set(approx[i]) & set(exact[i])) / k for i in range(n)])
    assert recall >= 0.85, f"sq8 recall {recall:.3f} too low"
