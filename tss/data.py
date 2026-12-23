"""Loaders for the attributed SNAP social networks (MUSAE / FEATHER releases)."""
import json
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

TWITCH = ("DE", "ENGB", "ES", "FR", "PTBR", "RU")
WIKI = ("chameleon", "squirrel", "crocodile")


class Graph:
    """Largest connected component of an undirected graph with sparse binary node attributes."""

    def __init__(self, name, edges, feats, labels):
        n = len(labels)
        rows = np.repeat(np.arange(n), [len(f) for f in feats])
        cols = np.concatenate([np.asarray(f, dtype=np.int64) for f in feats])
        X = sp.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(n, int(cols.max()) + 1))
        X.data[:] = 1.0  # duplicates collapse to presence
        e = edges[edges[:, 0] != edges[:, 1]]
        A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        A = ((A + A.T) > 0).astype(np.int8).tocsr()
        _, comp = connected_components(A, directed=False)
        keep = np.flatnonzero(comp == np.bincount(comp).argmax())
        A = A[keep][:, keep].tocsr()
        A.sort_indices()
        self.name, self.A = name, A
        self.n, self.m = A.shape[0], A.nnz // 2
        self.indptr, self.indices = A.indptr, A.indices
        self.degree = np.diff(A.indptr)
        B = X[keep].tocsr()
        self.B = B  # binary attributes
        norm = np.sqrt(np.asarray(B.sum(1)).ravel())
        self.X = sp.diags(1.0 / np.maximum(norm, 1.0)) @ B  # L2-normalised rows
        self.X = self.X.tocsr()
        self.labels = np.asarray(labels)[keep]

    def neighbors(self, v):
        return self.indices[self.indptr[v]:self.indptr[v + 1]]


def _features(path, n):
    with open(path) as fh:
        raw = json.load(fh)
    return [raw.get(str(i), []) for i in range(n)]


def load(name, root):
    """root holds clones of benedekrozemberczki/MUSAE and benedekrozemberczki/FEATHER."""
    musae = os.path.join(root, "MUSAE", "input")
    feather = os.path.join(root, "FEATHER", "new_node_level_dataset")
    if name in ("lastfm_asia", "deezer_gendered"):
        e = pd.read_csv(f"{feather}/edges/{name}_edges.csv").values
        t = pd.read_csv(f"{feather}/target/{name}_target.csv").sort_values("id")
        f = _features(f"{feather}/features/{name}_features.json", len(t))
        return Graph(name, e, f, t["target"].values)
    e = pd.read_csv(f"{musae}/edges/{name}_edges.csv").values
    t = pd.read_csv(f"{musae}/target/{name}_target.csv")
    if name in TWITCH:
        t = t.sort_values("new_id")
        y = t["partner"].astype(int).values
    elif name == "facebook":
        y = t.sort_values("id")["page_type"].values
    elif name == "git":
        y = t.sort_values("id")["ml_target"].values
    elif name in WIKI:
        t = t.sort_values("id")
        y = (t["target"] >= t["target"].quantile(0.9)).astype(int).values
    else:
        raise ValueError(name)
    return Graph(name, e, _features(f"{musae}/features/{name}.json", len(y)), y)


def tasks(g, min_pos=50, max_rate=0.35):
    """One task per class that is neither trivially rare nor dominant."""
    vals, cnt = np.unique(g.labels, return_counts=True)
    if set(vals.tolist()) <= {0, 1}:
        return [1]
    return [v for v, c in zip(vals.tolist(), cnt) if c >= min_pos and c <= max_rate * g.n]
