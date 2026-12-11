"""transform() on data other than the fitted set.

Regression: transform(X_new) used to ignore X_new and return the fitted
(n_fit, n_fit) graph. It must behave like sklearn's KNeighborsTransformer:
an (n_new, n_fit) graph with n_neighbors + 1 nearest fitted points per row.
"""

import pickle

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.neighbors import NearestNeighbors

from pipnn import PiPNNTransformer

K = 15


@pytest.fixture
def split():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(5, 16)) * 4
    X = np.vstack([c + rng.normal(size=(600, 16)) for c in centers]).astype(np.float32)
    perm = rng.permutation(len(X))
    return X[perm[:2500]], X[perm[2500:]]  # fit set, held-out set


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_new_data_graph_shape_order_and_recall(split, metric):
    fit_X, new_X = split
    t = PiPNNTransformer(n_neighbors=K, metric=metric).fit(fit_X)
    g = t.transform(new_X)

    assert g.shape == (len(new_X), len(fit_X))
    assert np.all(np.diff(g.indptr) == K + 1)
    ids = g.indices.reshape(len(new_X), K + 1)
    d = g.data.reshape(len(new_X), K + 1)
    assert np.all(np.diff(d, axis=1) >= -1e-6)  # ascending per row

    exact_d, exact_ids = (NearestNeighbors(n_neighbors=K + 1, metric=metric)
                          .fit(fit_X).kneighbors(new_X))
    recall = np.mean([len(set(a) & set(b)) / (K + 1) for a, b in zip(ids, exact_ids)])
    assert recall > 0.95
    # Distances are in sklearn's units (not squared) for the returned ids.
    nb = fit_X[ids].astype(np.float64)
    q = new_X[:, None, :].astype(np.float64)
    if metric == "euclidean":
        ref = np.linalg.norm(nb - q, axis=2)
    else:
        ref = 1 - (nb * q).sum(2) / (np.linalg.norm(nb, axis=2) * np.linalg.norm(q, axis=2))
    np.testing.assert_allclose(d, ref, rtol=1e-3, atol=1e-4)

def test_fitted_data_returns_fitted_graph(split):
    fit_X, _ = split
    t = PiPNNTransformer(n_neighbors=K)
    g_fit = t.fit_transform(fit_X)
    for same in (fit_X, fit_X.copy(), fit_X.astype(np.float64)):
        g = t.transform(same)
        assert g.shape == g_fit.shape
        assert (g != g_fit).nnz == 0
        np.testing.assert_array_equal(g.indices, g_fit.indices)  # self edge first


def test_index_is_built_once_and_reused(split):
    fit_X, new_X = split
    t = PiPNNTransformer(n_neighbors=K).fit(fit_X)
    a = t.transform(new_X)
    index = t._index
    b = t.transform(new_X[:100])
    assert t._index is index
    np.testing.assert_array_equal(a[:100].indices, b.indices)


def test_feature_mismatch_raises(split):
    fit_X, new_X = split
    t = PiPNNTransformer(n_neighbors=K).fit(fit_X)
    with pytest.raises(ValueError, match="features"):
        t.transform(new_X[:, :8])


def test_transform_before_fit_raises(split):
    with pytest.raises(NotFittedError):
        PiPNNTransformer(n_neighbors=K).transform(split[1])


def test_pickle_roundtrip_drops_index_and_still_queries(split):
    fit_X, new_X = split
    t = PiPNNTransformer(n_neighbors=K).fit(fit_X)
    before = t.transform(new_X)
    t2 = pickle.loads(pickle.dumps(t))
    assert t2._index is None
    after = t2.transform(new_X)
    np.testing.assert_array_equal(before.indices, after.indices)
