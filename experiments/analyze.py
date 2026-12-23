"""Tables, significance tests and LaTeX macros from results/runs.csv."""
import itertools
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

*srcs, out = sys.argv[1:]             # one or more run files, then the output
d = pd.concat([pd.read_csv(s, dtype={"cls": str}) for s in srcs], ignore_index=True)
d["task"] = d.data + "/" + d.cls
MAIN = ["BFS", "DFS", "RW", "RW-p", "MOD", "A*", "Best-First", "eps-Best-First", "D3TS", "HDBMS", "TSS"]
ABL = ["TSS", "Best-First", "TSS-fixed", "TSS-coh", "TSS-bandit", "TSS-QL"]
R = {}


def holm(p):
    p = np.asarray(p); o = np.argsort(p); q = np.empty(len(p)); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (len(p) - i) * p[j])); q[j] = run
    return q


def bootstrap(metric, a, b, n=2000):
    """CI of the network-balanced mean difference: resample networks, then classes, then seeds."""
    rng = np.random.default_rng(0)
    w = d.pivot_table(index=["data", "cls", "seed"], columns="method", values=metric)
    diff = (w[a] - w[b])
    mats = [np.stack([x.values for _, x in g.groupby(level="cls")]) for _, g in diff.groupby(level="data")]
    res = []
    for _ in range(n):
        v = []
        for i in rng.integers(len(mats), size=len(mats)):
            m = mats[i]; c = m[rng.integers(len(m), size=len(m))]
            v.append(np.mean([r[rng.integers(len(r), size=len(r))].mean() for r in c]))
        res.append(np.mean(v))
    return float(np.mean([m.mean() for m in mats])), *np.quantile(res, [0.025, 0.975]).tolist()


for metric in ["recall", "auc", "mpr", "mpr_strict", "meaningful", "first"]:
    t = d.pivot_table(index="task", columns="method", values=metric)
    ds = d.groupby(["data", "cls", "method"])[metric].mean().groupby(["data", "method"]).mean().unstack()
    r = {"dataset": ds.round(4).to_dict(), "mean": ds.mean().round(4).to_dict()}
    sign = -1 if metric == "first" else 1
    fr = stats.friedmanchisquare(*[t[m] for m in MAIN])
    r["friedman"] = [float(fr.statistic), float(fr.pvalue)]
    r["ranks"] = (-sign * t[MAIN]).rank(axis=1).mean().round(2).to_dict()
    for grp, ms in (("main", MAIN), ("abl", ABL)):
        riv = [m for m in ms if m != "TSS"]
        ps = [stats.wilcoxon(t["TSS"], t[m]).pvalue for m in riv]
        pd_ = [stats.wilcoxon(ds["TSS"], ds[m]).pvalue for m in riv]
        # within-task tests over the 30 paired seeds, Holm over tasks and rivals together
        w = d.pivot_table(index=["task", "seed"], columns="method", values=metric)
        cells = []
        for m, task in itertools.product(riv, t.index):
            x = sign * (w.loc[task]["TSS"] - w.loc[task][m])
            cells.append((m, x.mean(), 1.0 if (x == 0).all() else stats.wilcoxon(x).pvalue))
        q = holm([c[2] for c in cells])
        tab = {}
        for m, p, h, pdv, in zip(riv, ps, holm(ps), pd_):
            dif = sign * (t["TSS"] - t[m]); rk = stats.rankdata(abs(dif))
            sub = [(c[1], qq) for c, qq in zip(cells, q) if c[0] == m]
            tab[m] = dict(p=float(p), holm=float(h), p_networks=float(pdv),
                          rbc=float((rk[dif > 0].sum() - rk[dif < 0].sum()) / rk.sum()),
                          sig_win=sum(a > 0 and b < .05 for a, b in sub),
                          sig_loss=sum(a < 0 and b < .05 for a, b in sub), n=len(sub),
                          diff=bootstrap(metric, "TSS", m) if metric in ("recall", "auc", "mpr") else None)
        r[grp] = tab
    R[metric] = r

# robustness: how often a run ends below half of what the best method averages on the task
best = d.groupby(["task", "method"]).recall.mean().unstack().max(axis=1)
d["fail"] = d.recall < 0.5 * d.task.map(best)
R["fail"] = d.groupby(["data", "cls", "method"]).fail.mean().groupby(["data", "method"]).mean().unstack().mean().round(4).to_dict()
q10 = d.groupby(["data", "cls", "method"]).recall.quantile(.1).groupby(["data", "method"]).mean().unstack()
R["q10"] = q10.mean().round(4).to_dict()
R["fail_by_data"] = d.groupby(["data", "cls", "method"]).fail.mean().groupby(["data", "method"]).mean().unstack().round(3).to_dict()
# calibration, pooled per method with networks weighted equally
cal = {}
for m in ["Best-First", "TSS", "HDBMS", "RW-p"]:
    x = d[d.method == m].groupby("data")[[f"{q}{j}" for j in range(10) for q in "npy"]].sum()
    n = x[[f"n{j}" for j in range(10)]].values; p = x[[f"p{j}" for j in range(10)]].values
    y = x[[f"y{j}" for j in range(10)]].values
    ece = np.abs(p - y).sum(1) / n.sum(1)
    cal[m] = dict(ece=float(ece.mean()), ece_by=dict(zip(x.index, ece.round(3).tolist())),
                  brier=float(d[d.method == m].groupby("data").brier.mean().mean()),
                  p=(p.sum(0) / n.sum(0)).tolist(), y=(y.sum(0) / n.sum(0)).tolist(), n=n.sum(0).tolist())
R["cal"] = cal
R["depth_moves"] = d.groupby(["data", "method"]).depth_moves.mean().unstack()[["TSS", "TSS-bandit", "TSS-QL"]].round(3).to_dict()
R["ms"] = d.groupby(["data", "method"]).ms.mean().unstack().mean().round(3).to_dict()
R["plen"] = d.groupby(["data", "method"]).plen.mean().unstack().mean().round(1).to_dict()
R["n_tasks"] = int(d.task.nunique()); R["n_runs"] = len(d)
json.dump(R, open(out, "w"), indent=1, default=float)

for k in ["recall", "auc", "mpr", "mpr_strict", "meaningful", "first"]:
    print("==", k, "Friedman chi2=%.1f p=%.1e" % tuple(R[k]["friedman"]))
    print(pd.DataFrame(R[k]["dataset"]).T.assign(MEAN=lambda x: x.mean(axis=1)).round(3).to_string())
    for g in ("main", "abl"):
        for m, v in R[k][g].items():
            print(f"  {g} vs {m:15s} p={v['p']:.1e} holm={v['holm']:.1e} net_p={v['p_networks']:.3f} rbc={v['rbc']:+.2f} W/L={v['sig_win']}/{v['sig_loss']} of {v['n']} diff={np.round(v['diff'],3) if v['diff'] else ''}")
for k in ["fail", "q10", "depth_moves", "plen", "ms"]:
    print(k, R[k])
print({m: (round(v["ece"], 3), round(v["brier"], 3)) for m, v in cal.items()})
