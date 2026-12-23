"""Main experiment. Hyper-parameters were frozen on the development graphs
(Twitch DE/ENGB, Wikipedia chameleon/squirrel/crocodile) before any test graph was run."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import copy
import csv
import pickle
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tss.data import load, tasks
from tss.meaning import Meaning
from tss import search as S
from tss.d3ts import D3TS

TEST = ["lastfm_asia", "facebook", "git", "deezer_gendered", "ES", "FR", "PTBR", "RU"]
FRACS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def methods(table, only=None):
    every = {
        "BFS": S.BFS(), "DFS": S.DFS(), "RW": S.RandomWalk(), "RW-p": S.BiasedWalk(bias="p"),
        "MOD": S.MaxObservedDegree(), "Best-First": S.BestFirst(),
        "eps-Best-First": S.EpsilonGreedy(eps=0.1), "A*": S.AStar(w=10.0),
        "HDBMS": S.HDBMS(tau=0.1), "TSS": S.TSS(),
        "TSS-bandit": S.TSSThompson(),
        "TSS-QL": S.TSSQLearning(table=copy.deepcopy(table)),
        "TSS-fixed": S.TSSFixed(), "TSS-coh": S.TSSCoherence(),
        "D3TS": D3TS(),
    }
    return {k: m for k, m in every.items() if not only or k in only}


FIELDS = ("data cls n m rate B seed method recall auc first mpr meaningful mpr_strict logm plen ms peak refits "
          "depth_moves").split() + [f"c{f}" for f in FRACS] + ["brier"] \
    + [f"{q}{j}" for j in range(10) for q in "npy"]
_cache = {}


def job(a):
    name, cls, seeds, root, table, traces, only = a
    if name not in _cache:
        _cache.clear(); _cache[name] = load(name, root)
    g = _cache[name]
    rel = g.labels == cls
    B = min(2000, g.n // 10)
    top = min(B, int(rel.sum()))
    mean = Meaning(g, rel)
    rows, keep = [], {}
    for s in seeds:
        start = int(np.random.default_rng([7, s]).integers(g.n))
        for k, m in methods(table, only).items():
            t = m.run(g, rel, start, B, np.random.default_rng([11, s]))
            h = np.array(t.hits, dtype=float); c = np.cumsum(h)
            first = int(np.argmax(h)) if h.any() else B
            logm, plen, ok, strict = mean.evaluate(t)
            row = dict(data=name, cls=cls, n=g.n, m=g.m, rate=rel.mean(), B=B, seed=s, method=k,
                       recall=c[-1] / top, auc=c.sum() / np.minimum(np.arange(1, len(h) + 1), top).sum(),
                       first=first, mpr=ok.mean() if len(ok) else 0.0, meaningful=ok.sum() / top,
                       mpr_strict=strict.mean() if len(ok) else 0.0,
                       logm=logm.mean() if len(ok) else np.nan,
                       plen=np.median(plen) if len(ok) else np.nan,
                       ms=1000 * t.seconds / len(h), peak=t.peak_frontier, refits=t.refits,
                       depth_moves=np.mean(m.moves) if getattr(m, "moves", None) else 0.0)
            for f in FRACS:
                row[f"c{f}"] = c[min(len(c), max(1, int(f * B))) - 1] / top
            if t.p:
                p = np.array(t.p); b = np.minimum((p * 10).astype(int), 9)
                row["brier"] = np.mean((p - h) ** 2)
                for j in range(10):
                    i = b == j
                    row[f"n{j}"], row[f"p{j}"], row[f"y{j}"] = i.sum(), p[i].sum(), h[i].sum()
            rows.append(row)
            keep[f"{s}/{k}/order"] = np.array(t.order, dtype=np.int32)
            keep[f"{s}/{k}/parent"] = t.parent[t.order].astype(np.int32)
    if traces:
        np.savez_compressed(f"{traces}/{name}_{cls}_{seeds[0]}.npz", **keep)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--policy", required=True, help="pretrained Q-table from pretrain.py")
    ap.add_argument("--seeds", type=int, default=30); ap.add_argument("--data", nargs="*", default=TEST)
    ap.add_argument("--traces", help="optional folder for full visit orders")
    ap.add_argument("--methods", nargs="*", help="run only these; use a separate --out file")
    ap.add_argument("--chunk", type=int, default=5, help="starts per job; the path null is rebuilt for each job")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    table = pickle.load(open(a.policy, "rb"))
    done = set()                              # finished (data, class, seed) triples: runs can resume
    if os.path.exists(a.out):
        import pandas as pd
        old = pd.read_csv(a.out, on_bad_lines="skip", dtype={"cls": str})
        size = old.groupby(["data", "cls", "seed"]).size()
        done = {k for k, v in size.items() if v >= len(methods(table, a.methods))}
        old = old[[k in done for k in zip(old.data, old.cls, old.seed)]]
        old.to_csv(a.out, index=False)
    jobs = []
    for d in a.data:
        for c in tasks(load(d, a.root)):
            todo = [s for s in range(a.seeds) if (d, str(c), s) not in done]
            jobs += [(d, c, todo[i:i + a.chunk], a.root, table, a.traces, a.methods) for i in range(0, len(todo), a.chunk)]
    print(len(jobs), "jobs", flush=True)
    fields = FIELDS
    with Pool(a.procs) as p, open(a.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fields)
        if not done:
            w.writeheader()
        for i, rows in enumerate(p.imap_unordered(job, jobs, chunksize=1)):
            for r in rows:
                w.writerow(r)
            fh.flush(); print(i + 1, rows[0]["data"], rows[0]["cls"], flush=True)
