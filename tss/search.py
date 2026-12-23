"""Budgeted search strategies on a graph that is revealed by visiting.

Every strategy sees the same thing: visiting v reveals whether v is relevant and lists v's
neighbours with their public attributes. All probability-guided strategies share the same
RelevanceModel, so differences between them come from the traversal rule alone.
"""
import heapq
import time

import numpy as np

from .relevance import RelevanceModel


class Trace:
    def __init__(self, g):
        self.order, self.hits, self.p = [], [], []
        self.parent = np.full(g.n, -1, dtype=np.int64)
        self.depth = np.zeros(g.n, dtype=np.int64)
        self.seen = np.zeros(g.n, dtype=bool)      # discovered (in a frontier or visited)
        self.visited = np.zeros(g.n, dtype=bool)
        self.peak_frontier = 0
        self.seconds = 0.0
        self.refits = 0


class Strategy:
    """Base class: owns the visit loop; subclasses own the frontier."""
    guided = False

    def __init__(self, **kw):
        self.kw = kw

    def run(self, g, relevant, seed, budget, rng):
        t0 = time.perf_counter()
        self.g, self.rng = g, rng
        self.tr = tr = Trace(g)
        self.model = RelevanceModel(g) if self.guided else None
        self.size = 0
        self.setup()
        v = seed
        tr.seen[v] = True
        while True:
            y = bool(relevant[v])
            if self.model is not None:
                tr.p.append(float(self.model.prob(v)))
            tr.visited[v] = True
            tr.order.append(v); tr.hits.append(y)
            if len(tr.order) >= budget:
                break
            refit = self.model.observe(v, y) if self.model is not None else False
            nb = g.neighbors(v)
            new = nb[~tr.seen[nb]]
            tr.seen[new] = True
            tr.parent[new] = v
            tr.depth[new] = tr.depth[v] + 1
            self.size += len(new)
            tr.peak_frontier = max(tr.peak_frontier, self.size)
            self.expand(v, y, nb, new, refit)
            v = self.select()
            if v is None:
                break
            v = int(v)
            self.size -= 1
        tr.seconds = time.perf_counter() - t0
        tr.refits = self.model.refits if self.model is not None else 0
        return tr

    def setup(self): pass
    def expand(self, v, y, nb, new, refit): raise NotImplementedError
    def select(self): raise NotImplementedError


class BFS(Strategy):
    def setup(self):
        self.q, self.i = [], 0

    def expand(self, v, y, nb, new, refit):
        self.q.extend(new.tolist())

    def select(self):
        if self.i >= len(self.q):
            return None
        self.i += 1
        return self.q[self.i - 1]


class DFS(Strategy):
    """True DFS: a node is claimed when it is popped, so parents follow the deepest path."""
    def setup(self):
        self.s = []

    def expand(self, v, y, nb, new, refit):
        self.s.extend((int(u), v) for u in nb[::-1] if not self.tr.visited[u])

    def select(self):
        while self.s:
            u, par = self.s.pop()
            if not self.tr.visited[u]:
                self.tr.parent[u] = par
                self.tr.depth[u] = self.tr.depth[par] + 1
                return u
        return None


class RandomWalk(Strategy):
    """Simple random walk; only first visits consume budget. bias='p' weights steps by p."""
    def setup(self):
        self.guided_steps = self.kw.get("bias") == "p"
        self.cur = None
        self.restart = self.kw.get("restart", 0.0)

    def expand(self, v, y, nb, new, refit):
        self.cur = v
        if not self.tr.order[1:]:
            self.home = v

    def select(self):
        g, tr = self.g, self.tr
        for _ in range(200 * g.n):
            nb = g.neighbors(self.cur)
            if self.restart and self.rng.random() < self.restart:
                self.cur = self.home
                continue
            if self.guided_steps:
                p = self.model.prob(nb) + 0.01
                u = nb[np.searchsorted(np.cumsum(p), self.rng.random() * p.sum())]
            else:
                u = nb[self.rng.integers(len(nb))]
            prev, self.cur = self.cur, int(u)
            if not tr.visited[u]:
                tr.parent[u] = prev
                tr.depth[u] = tr.depth[prev] + 1
                return u
        return None


class BiasedWalk(RandomWalk):
    guided = True


class MaxObservedDegree(Strategy):
    """Expand the frontier node with most links to visited nodes (topology only)."""
    def setup(self):
        self.h, self.c, self.k = [], np.zeros(self.g.n, dtype=np.int64), 0

    def expand(self, v, y, nb, new, refit):
        for u in nb[~self.tr.visited[nb]].tolist():
            self.c[u] += 1; self.k += 1
            heapq.heappush(self.h, (-self.c[u], self.k, u))

    def select(self):
        while self.h:
            c, _, u = heapq.heappop(self.h)
            if not self.tr.visited[u] and -c == self.c[u]:
                return u
        return None


class _Heap:
    """Max-priority frontier with lazy invalidation; ties are broken first-in first-out."""
    def __init__(self, tr):
        self.h, self.stamp, self.k, self.tr, self.live = [], {}, 0, tr, set()

    def push(self, u, score):
        self.k += 1
        self.stamp[u] = self.k
        self.live.add(u)
        heapq.heappush(self.h, (-score, self.k, u))

    def rebuild(self, score):
        ids = np.fromiter(sorted(self.live, key=self.stamp.get), dtype=np.int64)
        if len(ids) == 0:
            self.h = []
            return
        s = score(ids)
        self.h = [(-a, self.stamp[u], u) for a, u in zip(s.tolist(), ids.tolist())]
        heapq.heapify(self.h)

    def discard(self, u):
        self.live.discard(u)
        self.stamp.pop(u, None)

    def pop(self):
        while self.h:
            _, k, u = heapq.heappop(self.h)
            if self.stamp.get(u) == k:
                self.discard(u)
                return u
        return None

    def __len__(self):
        return len(self.live)


class BestFirst(Strategy):
    """Greedy best-first search: always expand the most probable frontier node."""
    guided = True

    def setup(self):
        self.f = _Heap(self.tr)

    def score(self, ids):
        return self.model.prob(ids)

    def expand(self, v, y, nb, new, refit):
        fr = nb[~self.tr.visited[nb]]
        if len(fr):
            for u, s in zip(fr.tolist(), np.atleast_1d(self.score(fr)).tolist()):
                self.f.push(u, s)
        if refit:
            self.f.rebuild(self.score)

    def select(self):
        return self.f.pop()


class EpsilonGreedy(BestFirst):
    """Best-first with uniform exploration of the frontier."""
    def select(self):
        if self.rng.random() < self.kw.get("eps", 0.1) and len(self.f):
            live = sorted(self.f.live)
            u = live[self.rng.integers(len(live))]
            self.f.discard(u)
            return u
        return self.f.pop()


class AStar(BestFirst):
    """f(v) = g(v) + h(v): hops from the seed plus w * (-log p), the surprisal of relevance."""
    def score(self, ids):
        return -(self.tr.depth[ids] - self.kw.get("w", 1.0) * np.log(self.model.prob(ids) + 1e-12))


class HDBMS(Strategy):
    """The rule of the 2025 preprint, iteratively and with p as the node weight:
    neighbours within tau of the current node go to a FIFO queue, the others to a LIFO stack,
    and the queue is always served first."""
    guided = True

    def setup(self):
        self.q, self.i, self.s = [], 0, []

    def expand(self, v, y, nb, new, refit):
        if not len(new):
            return
        d = np.abs(self.model.prob(new) - self.model.prob(v))
        near = d <= self.kw.get("tau", 0.1)
        self.q.extend(new[near].tolist())
        self.s.extend(new[~near].tolist())

    def select(self):
        if self.i < len(self.q):
            self.i += 1
            return self.q[self.i - 1]
        return self.s.pop() if self.s else None


class TSS(BestFirst):
    """Hybrid Depth-Breadth Meaningful Search with self-audited switching.

    Two views of one frontier are kept:
      breadth view  a max-priority queue on the relevance probability p over the whole frontier,
                    so the search may jump to any region it has already touched;
      depth view    a stack with the most recently exposed neighbours on top, so the search
                    follows the branch it is in and does not depend on p at all.
    The switch asks whether p can currently be trusted. Over the last `window` visits
        trust = min(1, relevant nodes found / relevant nodes predicted (sum of p))
    and the next node comes from the depth view with probability max_depth * (1 - trust).
    When the probabilities deliver what they promise the search is best-first; when they
    over-promise, or nothing has been found yet, it alternates breadth with depth.
    """

    def setup(self):
        super().setup()
        self.s = []
        self.window = self.kw.get("window", 50)
        self.max_depth = self.kw.get("max_depth", 0.5)
        self.moves = []                       # 1 for a depth move, 0 for a breadth move
        self.trusts = []

    def expand(self, v, y, nb, new, refit):
        super().expand(v, y, nb, new, refit)
        if len(new):
            k = new.copy()
            self.rng.shuffle(k)
            self.s.extend(k.tolist())

    def trust(self):
        predicted = sum(self.tr.p[-self.window:])
        return min(1.0, sum(self.tr.hits[-self.window:]) / (predicted + 1e-9))

    def go_deep(self):
        t = self.trust()
        self.trusts.append(t)
        return self.rng.random() < self.max_depth * (1.0 - t)

    def _pop_depth(self):
        while self.s:
            u = self.s.pop()
            if not self.tr.visited[u]:
                self.f.discard(u)
                return u
        return None

    def select(self):
        u = self._pop_depth() if self.go_deep() else None
        self.moves.append(int(u is not None))
        return self.f.pop() if u is None else u


class TSSFixed(TSS):
    """Ablation: depth moves at a constant rate, whatever the trust."""
    def go_deep(self):
        return self.rng.random() < self.kw.get("rate", 0.25)


class TSSCoherence(TSS):
    """Ablation: the depth view holds only neighbours that break coherence with the node that
    exposed them (probability gap above the running median), as in the original threshold rule."""
    def setup(self):
        super().setup()
        self.gaps = []

    def expand(self, v, y, nb, new, refit):
        BestFirst.expand(self, v, y, nb, new, refit)
        if len(new):
            gap = self.tr.p[-1] - self.model.prob(new)
            self.gaps = (self.gaps + gap.tolist())[-500:]
            far = new[gap >= np.quantile(self.gaps, 0.5)]
            self.rng.shuffle(far)
            self.s.extend(far.tolist())


class TSSThompson(TSS):
    """The switch as a two-armed bandit: discounted Thompson sampling on the hit rates."""
    def setup(self):
        super().setup()
        self.arm = [[1.0, 1.0], [1.0, 1.0]]
        self.decay = self.kw.get("decay", 0.98)

    def go_deep(self):
        if self.moves:
            self.arm = [[1.0 + (x - 1.0) * self.decay for x in a] for a in self.arm]
            self.arm[self.moves[-1]][0 if self.tr.hits[-1] else 1] += 1.0
        return self.rng.beta(*self.arm[1]) > self.rng.beta(*self.arm[0])


class TSSQLearning(TSS):
    """The switch as a tabular Q-learning policy. State: (trust level, best frontier p); action:
    breadth or depth; reward: 1 for a relevant node. `table` carries a pretrained policy."""
    def setup(self):
        super().setup()
        self.table = self.kw.get("table")
        if self.table is None:
            self.table = {}
        self.last = None

    def state(self):
        t = 0 if self.model.w is None else 1 + min(2, int(3 * self.trust()))
        h = self.f.h
        while h and self.f.stamp.get(h[0][2]) != h[0][1]:
            heapq.heappop(h)
        p = -h[0][0] if h else 0.0
        return t, 0 if p < 0.1 else 1 if p < 0.5 else 2

    def go_deep(self):
        q = self.table
        s = self.state()
        row = q.setdefault(s, [0.05, 0.0])
        if self.last is not None:
            old = q[self.last]
            a = self.moves[-1]
            old[a] += self.kw.get("lr", 0.05) * (
                float(self.tr.hits[-1]) + self.kw.get("gamma", 0.9) * max(row) - old[a])
        self.last = s
        a = int(row[1] > row[0])
        return bool(1 - a if self.rng.random() < self.kw.get("eps", 0.05) else a)
