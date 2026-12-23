"""Stress test: what happens when the probabilities stop being informative?
The attribute rows of a random share of nodes are permuted among themselves, so the content part of
p is wrong for those nodes while topology and labels stay intact."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import csv
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tss.data import load, tasks
from tss import search as S

root, out = sys.argv[1:3]
SEEDS = 20


def job(a):
    name, share, half = a
    g = load(name, root); X0 = g.X
    rows = []
    for s in range(half, SEEDS, 2):
        rng = np.random.default_rng([13, s])
        idx = np.arange(g.n); pick = rng.permutation(g.n)[: int(share * g.n)]
        idx[pick] = rng.permutation(pick)
        g.X = X0[idx]
        for c in tasks(g):
            rel = g.labels == c; B = min(2000, g.n // 10); top = min(B, rel.sum())
            v = int(np.random.default_rng([7, s]).integers(g.n))
            for k, m in {"BFS": S.BFS(), "DFS": S.DFS(), "Best-First": S.BestFirst(), "eps-Best-First": S.EpsilonGreedy(eps=.1),
                         "A*": S.AStar(w=10.), "TSS": S.TSS(), "TSS-bandit": S.TSSThompson()}.items():
                t = m.run(g, rel, v, B, np.random.default_rng([11, s]))
                h = np.cumsum(t.hits)
                rows.append([name, c, share, s, k, h[-1] / top, h.sum() / np.minimum(np.arange(1, len(h) + 1), top).sum(),
                             np.mean(m.moves) if getattr(m, "moves", None) else 0])
    return rows


if __name__ == "__main__":
    J = [(n, f, h) for n in ("facebook", "git", "deezer_gendered", "ES", "FR", "PTBR", "RU") for f in (0.25, .5, .75, 1.) for h in (0, 1)]
    with Pool(4) as p, open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow("data,cls,share,seed,method,recall,auc,depth".split(","))
        for r in p.imap_unordered(job, J, chunksize=1):
            w.writerows(r); fh.flush()
