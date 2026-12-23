"""Run time and frontier size against the visited volume (single process, git and facebook)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import csv
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tss.data import load
from tss import search as S

root, out = sys.argv[1:3]
g = load("git", root); rel = g.labels == 1
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow("method,B,seed,edges,seconds,peak,refits".split(","))
    for B in (500, 1000, 2000, 4000, 8000, 16000, g.n):
        for name, m in {"BFS": S.BFS(), "DFS": S.DFS(), "Best-First": S.BestFirst(), "A*": S.AStar(w=10.0),
                        "TSS": S.TSS(), "HDBMS": S.HDBMS()}.items():
            for s in range(3):
                t = m.run(g, rel, int(np.random.default_rng(s).integers(g.n)), B, np.random.default_rng(s))
                w.writerow([name, B, s, int(g.degree[t.order].sum()), t.seconds, t.peak_frontier, t.refits])
