"""Is D3TS held back by our choices? Same tasks and starts, changing one choice at a time:
models fitted as soon as one node of each outcome is known, or refitted twice as often as in the main runs."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tss.d3ts import D3TS
from tss.data import load, tasks

root, out = sys.argv[1:3]
_g = {}
VAR = {"main": {}, "early": dict(min_class=1), "early+often": dict(min_class=1, growth=1.07, step=5)}


def job(a):
    name, cls, s = a
    g = _g.setdefault(name, load(name, root)); rel = g.labels == cls; B = min(2000, g.n // 10)
    start = int(np.random.default_rng([7, s]).integers(g.n))
    return [dict(data=name, cls=cls, seed=s, variant=k,
                 recall=sum(D3TS(**kw).run(g, rel, start, B, np.random.default_rng([11, s])).hits) / min(B, rel.sum()))
            for k, kw in VAR.items()]


if __name__ == "__main__":
    jobs = [(d, c, s) for d in ("lastfm_asia", "PTBR", "RU", "ES", "FR") for c in tasks(load(d, root)) for s in range(int(sys.argv[3]))]
    with Pool(4) as p:
        r = pd.DataFrame([x for y in p.imap(job, jobs) for x in y])
    r.to_csv(out, index=False)
    print(r.groupby(["data", "cls", "variant"]).recall.mean().groupby(["data", "variant"]).mean().unstack().round(3))
