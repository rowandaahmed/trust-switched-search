"""D3TS (Murai et al., Selective harvesting over networks, DMKD 2018), reimplemented from the paper.

A bandit chooses, at every step, which of several scoring models picks the next frontier node:
Dynamic Thompson Sampling with cap C on MOD, Active Search, linear support vector regression,
random forest and ListNet. The first 20 visits use MOD.

Differences from the original, all forced by the setting or by cost:
* a frontier node shows its own attributes here, so these replace the original's
  fractions of neighbours having each attribute (random forest: first 50 SVD components);
* models are refitted on the geometric schedule used by every guided method in this package,
  not after each visit;
* Active Search is used without its look-ahead term. On the observed graph all neighbours of a
  frontier node are labelled, so its score is the smoothed share of relevant neighbours.
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse.linalg import svds
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import LinearSVR

from .search import Strategy

K = 11  # structural features


def listnet(F, y, l2=1e-2, iters=100, tol=1e-5):
    """Linear ListNet: cross-entropy between top-one probabilities of labels and scores."""
    q = np.exp(y - y.max()); q /= q.sum()

    def loss(w):
        s = F @ w
        m = s.max(); e = np.exp(s - m); z = e.sum()
        return -(q @ s) + m + np.log(z) + 0.5 * l2 * w @ w, F.T @ (e / z - q) + l2 * w

    return minimize(loss, np.zeros(F.shape[1]), jac=True, method="L-BFGS-B", tol=tol,
                    options={"maxiter": iters}).x


class D3TS(Strategy):
    def setup(self):
        g = self.g
        self.C = self.kw.get("C", 5.0)
        self.warm = self.kw.get("warm", 20)
        self.names = ["mod", "as", "svr", "rf", "listnet"]
        self.ab = np.ones((len(self.names), 2))
        n = g.n
        self.vis, self.rel = np.zeros(n), np.zeros(n)
        self.tri = np.zeros((n, 3))          # triangles with two visited nodes: 0, 1, 2 relevant
        self.walk, self.sur = np.zeros(n), np.zeros(n)
        self.lab = np.zeros(n)
        self.front = np.zeros(n, dtype=bool)
        self.Fv, self.y = [], []
        self.w = {}
        self.content = {}
        self.rf, self.stale = None, None
        self.rf_score = np.zeros(n)
        self.next_fit, self.pick, self.used = 25, 0, np.zeros(len(self.names), dtype=int)
        if not hasattr(g, "_svd"):
            u, s, _ = svds(g.X, k=min(50, min(g.X.shape) - 1), random_state=0)
            g._svd = u * s
        self.Z = g._svd
        self.jitter = self.rng.random(n) * 1e-6
        self.S = np.zeros((n, 2))            # cached scores of the two linear models

    def struct(self, v):
        """Structural and label features of nodes v on the observed graph."""
        v = np.atleast_1d(v)
        k = np.maximum(self.vis[v], 1.0)
        t = self.tri[v]; T = t.sum(1); Tm = np.maximum(T, 1.0)
        return np.column_stack([np.log1p(self.vis[v]), np.log1p(T), np.log1p(self.rel[v]), self.rel[v] / k,
                                np.log1p(t[:, 0]), t[:, 0] / Tm, np.log1p(t[:, 2]), t[:, 2] / Tm,
                                np.log1p(self.sur[v]), self.sur[v] / k, self.walk[v] / k])

    def linear_scores(self, v):
        F = self.struct(v)
        for j, m in enumerate(("svr", "listnet")):
            self.S[v, j] = F @ self.w[m][:K] + self.content[m][v]

    def expand(self, v, y, nb, new, refit):
        g, tr = self.g, self.tr
        if len(tr.order) > 1:                # reward of the arm that chose v
            a = self.ab[self.pick]
            a += (y, 1 - y)
            if a.sum() >= self.C + 1:
                a *= self.C / (self.C + 1)
        self.front[v] = False
        self.Fv.append((v, self.struct(v)[0])); self.y.append(float(y))
        self.lab[v] = y
        self.vis[nb] += 1
        self.rel[nb] += y
        for u in nb[tr.visited[nb]]:
            if u != v:
                w = np.intersect1d(nb, g.neighbors(u), assume_unique=True)
                self.tri[w, int(y + self.lab[u])] += 1
        rate = self.rel[v] / max(self.vis[v], 1.0)
        self.walk[nb] += self.rel[v] / g.degree[v]
        self.sur[nb] += rate > 0.5
        self.front[new] = True
        fr = nb[self.front[nb]]
        n = len(self.y); pos = sum(self.y)
        if n >= self.next_fit and min(pos, n - pos) >= self.kw.get("min_class", 5):
            self.fit()
            self.next_fit = max(n + self.kw.get("step", 10), int(n * self.kw.get("growth", 1.15)))
        elif self.w and len(fr):
            self.linear_scores(fr)
            self.stale[fr] = True

    def fit(self):
        g, tr = self.g, self.tr
        vis = np.array(tr.order)
        rate = np.zeros(g.n); rate[vis] = self.rel[vis] / g.degree[vis]
        maj = np.zeros(g.n); maj[vis] = self.rel[vis] / np.maximum(self.vis[vis], 1.0) > 0.5
        self.walk, self.sur = g.A @ rate, g.A @ maj     # refresh features that drift with time
        idx = np.array([a for a, _ in self.Fv]); F = np.array([b for _, b in self.Fv]); y = np.array(self.y)
        full = sp.hstack([sp.csr_matrix(F), g.X[idx]]).tocsr()
        svr = LinearSVR(C=1.0, epsilon=0.0, loss="squared_epsilon_insensitive", dual=False,
                        fit_intercept=False).fit(full, y - y.mean())
        self.w = {"svr": svr.coef_, "listnet": listnet(full, y)}
        for m, w in self.w.items():
            self.content[m] = g.X @ w[K:]
        self.rf = RandomForestRegressor(100, max_features="sqrt", n_jobs=1,
                                        random_state=int(self.rng.integers(2 ** 31))).fit(np.hstack([F, self.Z[idx]]), y)
        fr = np.flatnonzero(self.front)
        self.stale = np.zeros(g.n, dtype=bool); self.stale[fr] = True
        self.linear_scores(fr)

    def scores(self, m, fr):
        if m == "mod":
            return self.vis[fr]
        if m == "as":
            base = (sum(self.y) + 1.0) / (len(self.y) + 10.0)
            return (self.rel[fr] + base) / (self.vis[fr] + 1.0)
        if m == "rf":
            old = fr[self.stale[fr]]
            if len(old):
                X = np.hstack([self.struct(old), self.Z[old]]).astype(np.float32)
                # same as rf.predict, without its per-tree call overhead
                self.rf_score[old] = np.mean([t.tree_.predict(X)[:, 0] for t in self.rf.estimators_], axis=0)
                self.stale[old] = False
            return self.rf_score[fr]
        return self.S[fr, ("svr", "listnet").index(m)]

    def select(self):
        fr = np.flatnonzero(self.front)
        if not len(fr):
            return None
        if len(self.y) < self.warm:
            self.pick = 0
        else:
            theta = self.rng.beta(self.ab[:, 0], self.ab[:, 1])
            if not self.w:
                theta[[i for i, m in enumerate(self.names) if m in ("svr", "rf", "listnet")]] = -1
            self.pick = int(theta.argmax())
        self.used[self.pick] += 1
        s = self.scores(self.names[self.pick], fr) + self.jitter[fr]
        return fr[int(s.argmax())]
