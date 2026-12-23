"""Online estimate of P(node holds the wanted information | what the searcher has seen).

logit p(v) = b + w . x_v + g * h(v)
  x_v   public attributes of v, visible when v is seen in a neighbour list
  h(v)  log-odds of the smoothed relevant fraction among v's already visited neighbours
The parameters are fitted only on nodes the search has already visited. Before both outcomes
have been observed `min_fit` times the estimate falls back to the smoothed neighbour fraction.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
import scipy.sparse as sp


def _logit(p):
    return np.log(p / (1.0 - p))


class RelevanceModel:
    def __init__(self, g, prior=0.1, alpha=2.0, C=10.0, min_fit=5, first_fit=25, growth=1.15):
        self.g, self.prior, self.alpha, self.C = g, prior, alpha, C
        self.min_fit, self.growth = min_fit, growth
        self.next_fit = first_fit
        self.rel = np.zeros(g.n)      # relevant visited neighbours
        self.vis = np.zeros(g.n)      # visited neighbours
        self.nodes, self.y, self.h = [], [], []
        self.w = None
        self.content = np.zeros(g.n)
        self.gamma, self.b = 1.0, 0.0
        self.refits = 0
        self._sumy = 0

    def rate(self, v):
        base = (self._sumy + self.prior * 10.0) / (len(self.y) + 10.0)
        return (self.rel[v] + self.alpha * base) / (self.vis[v] + self.alpha)

    def prob(self, v):
        """v: int or array of node ids."""
        r = self.rate(v)
        if self.w is None:
            return r
        z = self.b + self.content[v] + self.gamma * _logit(r)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def observe(self, v, y):
        """Record the outcome of visiting v. Returns True when all scores must be recomputed."""
        self.nodes.append(v); self.y.append(int(y)); self.h.append(_logit(self.rate(v)))
        self._sumy += int(y)
        nb = self.g.neighbors(v)
        self.vis[nb] += 1
        if y:
            self.rel[nb] += 1
        n = len(self.y)
        if n >= self.next_fit and min(self._sumy, n - self._sumy) >= self.min_fit:
            self._fit()
            self.next_fit = max(n + 10, int(n * self.growth))
            return True
        return False

    def _fit(self):
        F = sp.hstack([self.g.X[self.nodes], sp.csr_matrix(np.array(self.h)[:, None])]).tocsr()
        m = LogisticRegression(C=self.C, solver="liblinear", max_iter=200).fit(F, self.y)
        c = m.coef_.ravel()
        self.w, self.gamma, self.b = c[:-1], c[-1], float(m.intercept_[0])
        self.content = self.g.X @ self.w
        self.refits += 1
