import numpy as np
import pandas as pd
import pytest

from tss.data import Graph
from tss.meaning import Meaning
from tss.d3ts import D3TS
from tss.search import (BFS, DFS, AStar, BestFirst, BiasedWalk, EpsilonGreedy, TSS,
                          TSSCoherence, TSSFixed, HDBMS, TSSQLearning,
                          TSSThompson, MaxObservedDegree, RandomWalk)

ALL = [BFS, DFS, RandomWalk, lambda: BiasedWalk(bias="p"), MaxObservedDegree, BestFirst,
       EpsilonGreedy, AStar, HDBMS, TSS, TSSFixed, TSSCoherence, TSSThompson,
       TSSQLearning, D3TS]


@pytest.fixture(scope="module")
def g():
    rng = np.random.default_rng(0)
    n = 300
    y = (np.arange(n) < 60).astype(int)
    e = []
    for i in range(n):
        for j in rng.choice(n, 6, replace=False):
            if y[i] == y[j] or rng.random() < 0.3:
                e.append((i, j))
    feats = [[int(rng.integers(20)), 20 + int(y[i] ^ (rng.random() < 0.2))] for i in range(n)]
    return Graph("toy", np.array(e), feats, y)


@pytest.mark.parametrize("make", ALL)
def test_full_traversal_is_a_valid_search(g, make):
    rel = g.labels == 1
    t = make().run(g, rel, 5, g.n, np.random.default_rng(1))
    assert sorted(t.order) == list(range(g.n))              # complete, each node once
    pos = {v: i for i, v in enumerate(t.order)}
    for v in t.order[1:]:
        p = t.parent[v]
        assert v in g.neighbors(p) and pos[p] < pos[v]       # real edge to an earlier node
        assert t.depth[v] == t.depth[p] + 1
    assert t.hits == rel[t.order].tolist()


@pytest.mark.parametrize("make", ALL)
def test_budget_and_determinism(g, make):
    rel = g.labels == 1
    a = make().run(g, rel, 5, 40, np.random.default_rng(3))
    b = make().run(g, rel, 5, 40, np.random.default_rng(3))
    assert len(a.order) == 40 and a.order == b.order


def test_bfs_depth_is_shortest_path(g):
    import scipy.sparse.csgraph as cg
    t = BFS().run(g, g.labels == 1, 0, g.n, np.random.default_rng(0))
    assert np.array_equal(t.depth, cg.dijkstra(g.A, indices=0, unweighted=True).astype(int))


@pytest.mark.parametrize("cls", [BestFirst, TSS, D3TS])
def test_unvisited_labels_never_leak(g, cls):
    """Flipping labels of nodes outside the visited set must not change the order."""
    rel = g.labels == 1
    a = cls().run(g, rel, 5, 60, np.random.default_rng(3))
    rel2 = ~rel
    rel2[a.order] = rel[a.order]
    b = cls().run(g, rel2, 5, 60, np.random.default_rng(3))
    assert a.order == b.order


def test_tss_without_depth_moves_is_best_first(g):
    rel = g.labels == 1
    a = TSS(max_depth=0.0).run(g, rel, 5, 100, np.random.default_rng(3))
    b = BestFirst().run(g, rel, 5, 100, np.random.default_rng(3))
    assert a.order == b.order


def test_meaning_matches_direct_computation(g):
    rel = g.labels == 1
    M = Meaning(g, rel, walks=4000)
    t = BestFirst().run(g, rel, 5, 80, np.random.default_rng(3))
    logm, k, _, _ = M.evaluate(t)
    hits = [v for v in t.order[1:] if rel[v]]
    v = hits[-1]
    path = [v]
    while t.parent[path[-1]] >= 0:
        path.append(int(t.parent[path[-1]]))
    path.reverse()
    X = g.X.toarray()
    lm = [0.5 * (np.log(M.r[b]) + np.log(max(X[a] @ X[b], 0.01))) for a, b in zip(path, path[1:])]
    assert k[-1] == len(path) - 1 and np.isclose(logm[-1], np.mean(lm))
