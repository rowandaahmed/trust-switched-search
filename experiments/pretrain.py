"""Pretrain the depth/breadth Q-table on the development graphs only."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tss.data import load
from tss.search import TSSQLearning

root, out = sys.argv[1:3]
table = {}
G = [load(n, root) for n in ("DE", "ENGB", "chameleon", "squirrel", "crocodile")]
for ep in range(75):
    g = G[ep % len(G)]
    rng = np.random.default_rng([5, ep])
    TSSQLearning(table=table, eps=0.3).run(g, g.labels == 1, int(rng.integers(g.n)), min(1000, g.n // 10), rng)
for k in sorted(table):
    print(k, np.round(table[k], 2))
pickle.dump(table, open(out, "wb"))
