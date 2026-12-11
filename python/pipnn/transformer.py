"""scanpy-compatible k-NN transformer backed by the PiPNN Rust core.

Usage with scanpy (drop-in replacement for the default neighbor backend)::

    import scanpy as sc
    from pipnn import PiPNNTransformer

    sc.pp.neighbors(adata, n_neighbors=15, use_rep="X_pca",
                    transformer=PiPNNTransformer())

scanpy calls ``transformer.fit_transform(X)`` and then computes the fuzzy
connectivities itself, so this class only has to return the k-NN *distance*
graph in the exact CSR layout sklearn's ``KNeighborsTransformer`` produces:

* shape ``(n, n)``, ``mode='distance'``;
* ``n_neighbors + 1`` explicit entries per row, **including the self edge**
  (the point itself at distance 0.0, placed first);
* the self 0.0 is a *stored* explicit zero (we build the CSR from raw
  ``(data, indices, indptr)`` so scipy will not drop it);
* per-row entries ordered by ascending distance (self first).

``transform`` on the data passed to ``fit`` returns that graph. On new data it
returns, like sklearn's ``KNeighborsTransformer``, the ``(n_new, n_fit)`` graph
of each new row's ``n_neighbors + 1`` nearest fitted points, found by querying
a PiPNN index over the fitted data (built on first use, then reused).
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted

from . import _pipnn
from .index import PiPNNIndex

__all__ = ["PiPNNTransformer"]


class PiPNNTransformer(TransformerMixin, BaseEstimator):
    """k-NN transformer using the PiPNN graph index.

    Parameters
    ----------
    n_neighbors : int
        Number of neighbors per point (excluding the self edge), matching
        scanpy's ``n_neighbors``.
    metric : {"euclidean", "cosine"}
        Distance metric. ``"euclidean"`` (default) matches scanpy on PCA space.
    m, l_max, R, alpha, beam_L, fanout, c_min, c_max :
        PiPNN build/search hyperparameters (see the paper); defaults follow the
        paper's recommendations.
    n_jobs : int
        Thread count for the Rust build (``-1`` / ``0`` = all cores).
    random_state : int
        Seed for the RNG (ball carving + LSH hyperplanes). Builds are
        deterministic given a fixed seed.
    reprune : bool
        Opt-in: RobustPrune again after adding reverse edges. Gives a sparser
        graph for a 20-30% slower build; measured search speed at equal recall
        is about the same as the default. Default off.
    """

    def __init__(
        self,
        n_neighbors: int = 15,
        *,
        metric: str = "euclidean",
        m: int = 12,
        l_max: int = 64,
        R: int = 64,
        alpha: float = 1.2,
        beam_L: int = 64,
        fanout: int = 2,
        c_min: int = 256,
        c_max: int = 2048,
        runs: int = 1,
        n_jobs: int = -1,
        random_state: int = 0,
        reprune: bool = False,
    ):
        # sklearn contract: __init__ only stores args verbatim, no validation.
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.m = m
        self.l_max = l_max
        self.R = R
        self.alpha = alpha
        self.beam_L = beam_L
        self.fanout = fanout
        self.c_min = c_min
        self.c_max = c_max
        self.runs = runs
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.reprune = reprune

    # -- sklearn estimator API -------------------------------------------------

    def fit(self, X, y=None):
        X = check_array(X, dtype=np.float32, accept_sparse=False, order="C")
        n = X.shape[0]
        if self.n_neighbors >= n:
            raise ValueError(
                f"n_neighbors={self.n_neighbors} must be < n_samples={n}"
            )

        n_jobs = 0 if self.n_jobs in (None, -1) else int(self.n_jobs)
        indices, distances, stride = _pipnn.build_and_self_knn(
            X,
            int(self.n_neighbors),
            str(self.metric),
            int(self.m),
            int(self.l_max),
            int(self.R),
            float(self.alpha),
            int(self.beam_L),
            int(self.fanout),
            int(self.c_min),
            int(self.c_max),
            int(self.runs),
            int(n_jobs),
            int(self.random_state),
            bool(self.reprune),
        )

        self._indices = indices
        self._distances = distances
        self._stride = stride
        # Kept so transform() can tell the fitted data from new data, and to
        # build a query index over it on demand. No copy when X is already
        # C-contiguous float32 (scanpy's X_pca usually is).
        self._fit_X = X
        self._index = None
        self.n_samples_fit_ = n
        self.n_features_in_ = X.shape[1]
        self._n_features_out = n
        return self

    def transform(self, X):
        """k-NN distance graph of ``X`` against the fitted data.

        For the fitted data itself this is the self-inclusive graph built by
        ``fit``. For any other ``X`` it is an ``(n_X, n_samples_fit_)`` graph
        with ``n_neighbors + 1`` nearest fitted points per row.
        """
        check_is_fitted(self, "n_samples_fit_")
        X = check_array(X, dtype=np.float32, accept_sparse=False, order="C")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but PiPNNTransformer was fitted "
                f"with {self.n_features_in_}"
            )
        if X is self._fit_X or (
            X.shape == self._fit_X.shape and np.array_equal(X, self._fit_X)
        ):
            return self._fitted_graph()
        return self._query_graph(X)

    def fit_transform(self, X, y=None, **fit_params):
        return self.fit(X, y)._fitted_graph()

    def _fitted_graph(self):
        n = self.n_samples_fit_
        stride = self._stride
        # Uniform stride per row → indptr is a plain arange.
        indptr = np.arange(0, n * stride + 1, stride, dtype=np.int64)
        # NB: do NOT sort_indices() — that would reorder columns and break the
        # "self edge first" invariant scanpy relies on. Distance order (self
        # first) is preserved as produced by the core.
        return _csr(self._distances, self._indices, indptr, (n, n))

    def _query_graph(self, X):
        if self._index is None:
            self._index = PiPNNIndex(
                self._fit_X, metric=self.metric, m=self.m, l_max=self.l_max,
                R=self.R, alpha=self.alpha, fanout=self.fanout, c_min=self.c_min,
                c_max=self.c_max, runs=self.runs, n_jobs=self.n_jobs,
                random_state=self.random_state,
            )
        k = self.n_neighbors + 1  # sklearn: n_neighbors + 1 in distance mode
        ids, dists = self._index.query(X, n_neighbors=k, beam_L=max(self.beam_L, k))
        n_q, stride = ids.shape
        indptr = np.arange(0, n_q * stride + 1, stride, dtype=np.int64)
        return _csr(dists.ravel(), ids.ravel(), indptr, (n_q, self.n_samples_fit_))

    def __getstate__(self):
        # The Rust query index is a cache; rebuild it after unpickling.
        state = self.__dict__.copy()
        state["_index"] = None
        return state

    # sklearn tag: this transformer always requires fitting.
    def _more_tags(self):
        return {"requires_fit": True}


def _csr(data, indices, indptr, shape):
    # Build from raw arrays so the self edge's explicit 0.0 is kept. Use int32
    # indices unless the stored-entry count needs int64.
    idx_dtype = np.int32 if indptr[-1] < np.iinfo(np.int32).max else np.int64
    return csr_matrix(
        (
            np.asarray(data).astype(np.float64, copy=False),
            np.asarray(indices).astype(idx_dtype, copy=False),
            indptr.astype(idx_dtype, copy=False),
        ),
        shape=shape,
    )
