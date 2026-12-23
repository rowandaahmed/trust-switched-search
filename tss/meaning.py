"""Measurable definition of a meaningful path.

A path P = (v0, ..., vk) has step weight  m(u, v) = sqrt(r(v) * s(u, v)),
  r(v)     reference relevance, cross-fitted on all labels and never shown to a search strategy
  s(u, v)  cosine similarity of the public attributes of u and v (floored at `floor`)
and meaningfulness  M(P) = (prod m)^(1/k), a geometric mean that does not reward short paths as such.
P is meaningful when M(P) exceeds the 95th percentile of M over non-backtracking random walks of the
same length started at a uniformly random node (null "any"). The stricter null "relevant" keeps only
the walks that end in a relevant node; it is reported as a robustness check.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

LENGTHS = np.array([1, 2, 3, 4, 5, 6, 8, 10, 14, 20, 30, 50, 100])


class Meaning:
    def __init__(self, g, relevant, seed=0, walks=60000, floor=0.01, level=0.95):
        self.g, self.floor = g, floor
        y = relevant.astype(int)
        r = np.zeros(g.n)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(g.X, y):
            m = LogisticRegression(C=10.0, solver="liblinear").fit(g.X[tr], y[tr])
            r[te] = m.predict_proba(g.X[te])[:, 1]
        self.r = r
        self.delta, self.strict = self._null(relevant, np.random.default_rng(seed), walks, level)

    def step(self, u, v):
        s = np.asarray(self.g.X[u].multiply(self.g.X[v]).sum(1)).ravel()
        return 0.5 * (np.log(np.maximum(self.r[v], 1e-6)) + np.log(np.maximum(s, self.floor)))

    def _null(self, relevant, rng, walks, level):
        g = self.g
        cur = rng.integers(g.n, size=walks)
        prev = np.full(walks, -1)
        total = np.zeros(walks)
        out, strict = {}, {}
        for k in range(1, LENGTHS[-1] + 1):
            nxt = g.indices[g.indptr[cur] + (rng.random(walks) * g.degree[cur]).astype(int)]
            back = (nxt == prev) & (g.degree[cur] > 1)
            while back.any():
                c = cur[back]
                nxt[back] = g.indices[g.indptr[c] + (rng.random(len(c)) * g.degree[c]).astype(int)]
                back = (nxt == prev) & (g.degree[cur] > 1)
            total += self.step(cur, nxt)
            prev, cur = cur, nxt
            if k in LENGTHS:
                out[k] = np.quantile(total / k, level)
                strict[k] = np.quantile(total[relevant[cur]] / k, level)
        return np.array([out[k] for k in LENGTHS]), np.array([strict[k] for k in LENGTHS])

    def evaluate(self, tr):
        """Per discovered relevant node (seed excluded): log M, path length, meaningful under the
        main null, meaningful under the strict null."""
        order = np.array(tr.order[1:])
        if len(order) == 0:
            return np.array([]), np.array([]), np.array([], dtype=bool), np.array([], dtype=bool)
        w = self.step(tr.parent[order], order)
        cum = np.zeros(self.g.n)
        for v, x in zip(order.tolist(), w.tolist()):
            cum[v] = cum[tr.parent[v]] + x
        hit = order[np.array(tr.hits[1:], dtype=bool)]
        k = tr.depth[hit]
        logm = cum[hit] / k
        x, xs = np.log(k), np.log(LENGTHS)
        return logm, k, logm > np.interp(x, xs, self.delta), logm > np.interp(x, xs, self.strict)
