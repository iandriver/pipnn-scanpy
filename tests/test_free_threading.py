"""Concurrent calls from several Python threads.

On a free-threaded build (3.14t, 3.15t) these calls truly overlap; on a
GIL-enabled build they still overlap because the bindings release the GIL
around the Rust compute. Either way every thread must get exactly the result a
serial call gives: the build is deterministic for a fixed ``random_state``, the
input arrays are shared read-only, and ``PiPNNIndex`` is immutable after
construction, so concurrent ``query`` calls on one index must not interfere.
"""

import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import pipnn._pipnn as _ext
from pipnn import PiPNNIndex, self_knn_graph

N_THREADS = 8


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(6, 16)) * 8
    # n > 4096 so the graph path runs (smaller inputs short-circuit to brute force).
    X = np.vstack([c + rng.normal(size=(1000, 16)) for c in centers]).astype(np.float32)
    Q = X[rng.choice(len(X), 300, replace=False)] + 0.1 * rng.normal(size=(300, 16))
    return X, Q.astype(np.float32)


def _run_concurrently(fn, n=N_THREADS):
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(fn, range(n)))


def test_extension_does_not_reenable_gil():
    # PyO3 >= 0.28 declares the module free-threading safe by default. If that
    # ever regresses, importing the extension would silently turn the GIL back on.
    if not sysconfig.get_config_var("Py_GIL_DISABLED"):
        pytest.skip("GIL-enabled interpreter")
    assert _ext is not None
    assert not sys._is_gil_enabled()


def test_concurrent_self_knn_matches_serial(data):
    X, _ = data
    ref_idx, ref_dist = self_knn_graph(X, n_neighbors=10, random_state=0)

    # Alternate between the global rayon pool (n_jobs=-1) and a per-call pool.
    def work(i):
        return self_knn_graph(X, n_neighbors=10, random_state=0, n_jobs=-1 if i % 2 else 2)

    for idx, dist in _run_concurrently(work):
        np.testing.assert_array_equal(idx, ref_idx)
        np.testing.assert_array_equal(dist, ref_dist)


def test_concurrent_queries_on_shared_index(data):
    X, Q = data
    index = PiPNNIndex(X, random_state=0)
    ref_idx, ref_dist = index.query(Q, n_neighbors=10, beam_L=64)

    def work(_):
        return index.query(Q, n_neighbors=10, beam_L=64)

    for idx, dist in _run_concurrently(work):
        np.testing.assert_array_equal(idx, ref_idx)
        np.testing.assert_array_equal(dist, ref_dist)
