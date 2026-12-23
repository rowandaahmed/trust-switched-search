"""Publication figures (vector PDF, IEEE column widths)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tss.data import load
from tss import search as S

runs, stats_json, scaling, root, out = sys.argv[1:6]
R = json.load(open(stats_json))
d = pd.concat([pd.read_csv(r, dtype={"cls": str}) for r in runs.split(",")], ignore_index=True)
INK, SEC, GRID, AX = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, RED, VIOLET = "#257de0", "#f47230", "#00b894", "#ec4647", "#7b4fc9"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.edgecolor": AX, "axes.labelcolor": INK,
                     "xtick.color": SEC, "ytick.color": SEC, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .5, "axes.axisbelow": True,
                     "axes.linewidth": .6, "xtick.major.width": .5, "ytick.major.width": .5, "pdf.fonttype": 42,
                     "axes.titlesize": 8, "legend.frameon": False})
COL, FULL = 3.5, 7.16
NAMES = {"facebook": "Facebook pages", "git": "GitHub", "lastfm_asia": "LastFM Asia", "deezer_gendered": "Deezer Europe",
         "ES": "Twitch ES", "FR": "Twitch FR", "PTBR": "Twitch PT-BR", "RU": "Twitch RU"}
STY = {"TSS": (BLUE, "-", 1.8), "Best-First": (ORANGE, "-", 1.2), "D3TS": (VIOLET, (0, (6, 1.2)), 1.2), "A*": (AQUA, (0, (4, 1.5)), 1.2),
       "RW-p": (SEC, "-", 1.0), "HDBMS": (RED, (0, (1, 1)), 1.4), "BFS": (SEC, (0, (4, 1.5)), 1.0), "DFS": (SEC, (0, (1, 1)), 1.0)}
LAB = {"TSS": "TSS (this paper)", "HDBMS": "HDBMS (preprint)", "RW-p": "Biased random walk",
       "eps-Best-First": r"$\epsilon$-greedy best-first", "MOD": "Max. observed degree", "RW": "Random walk", "A*": "A*-style", "D3TS": r"D$^3$TS"}
save = lambda f, n: (f.savefig(f"{out}/{n}.pdf", dpi=600, bbox_inches="tight", pad_inches=.02), f.savefig(f"{out}/{n}.png", dpi=200, bbox_inches="tight", pad_inches=.02), plt.close(f))

# --- harvest curves -------------------------------------------------------------------------
fr = [0.05] + [i / 10 for i in range(1, 11)]
c = d.groupby(["data", "cls", "method"])[[f"c{f}" for f in fr]].mean().groupby(["data", "method"]).mean()
f, ax = plt.subplots(2, 4, figsize=(FULL, 3.4), sharex=True, sharey=True)
for a, k in zip(ax.flat, NAMES):
    for m in reversed(STY):
        col, ls, lw = STY[m]
        a.plot([0] + fr, [0] + c.loc[(k, m)].tolist(), color=col, ls=ls, lw=lw, label=LAB.get(m, m))
    a.set_title(NAMES[k], loc="left", color=INK); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xticks([0, .5, 1]); a.tick_params(length=2)
h, l = ax[0, 0].get_legend_handles_labels()
f.legend(h[::-1], l[::-1], ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.03), fontsize=8, handlelength=2.0, columnspacing=.8)
f.supxlabel("Share of the visit budget used", fontsize=8, y=.02); f.supylabel("Recall of relevant nodes", fontsize=8, x=.01)
f.tight_layout(rect=(0, 0, 1, .91), w_pad=.6, h_pad=.6); save(f, "harvest")

# --- forest plot ----------------------------------------------------------------------------
f, ax = plt.subplots(1, 2, figsize=(FULL, 2.35), sharey=True)
order = ["D3TS", "Best-First", "A*", "eps-Best-First", "RW-p", "MOD", "RW", "DFS", "BFS", "HDBMS"]
for a, met, t in zip(ax, ["recall", "auc"], ["Recall at budget", "Area under the harvest curve"]):
    for i, m in enumerate(order[::-1]):
        v = R[met]["main"][m]; mid, lo, hi = v["diff"]
        a.plot([lo, hi], [i, i], color=BLUE, lw=1.4, solid_capstyle="round"); a.plot(mid, i, "o", color=BLUE, ms=4.5, mec="white", mew=.8)
        a.text(1.02, i, f"{int(v['sig_win'])} / {int(v['sig_loss'])}", transform=a.get_yaxis_transform(), va="center", fontsize=8, color=INK)
    a.axvline(0, color=INK, lw=.7); a.set_title(f"{t}: TSS minus rival", loc="left"); a.grid(axis="y", visible=False)
    a.text(1.02, len(order) - .25, "win/loss", transform=a.get_yaxis_transform(), fontsize=8, color=SEC)
    a.set_yticks(range(len(order)), [LAB.get(m, m) for m in order[::-1]], color=INK); a.tick_params(length=0)
f.tight_layout(w_pad=1.5); save(f, "forest")

# --- calibration + one run seen from the inside ------------------------------------------------
f, ax = plt.subplots(1, 2, figsize=(FULL, 2.2), gridspec_kw={"width_ratios": [1, 2.3]})
a = ax[0]; a.plot([0, 1], [0, 1], color=AX, lw=.8)
for m in ("Best-First", "TSS"):
    k = R["cal"][m]; a.plot(k["p"], k["y"], "-o", color=STY[m][0], ms=3.5, mec="white", mew=.6, lw=1.2, label=m)
a.set_xlabel("Predicted probability at the visit"); a.set_ylabel("Observed relevant share"); a.set_title("(a) Calibration", loc="left"); a.legend(loc="upper left", fontsize=8)
a.set_xlim(0, 1); a.set_ylim(0, 1)
g = load("ES", root); rel = g.labels == 1
h, m = None, S.TSS()
sd = int(sys.argv[6]) if len(sys.argv) > 6 else 0
start = int(np.random.default_rng([7, sd]).integers(g.n))
t = m.run(g, rel, start, g.n // 10, np.random.default_rng([11, sd]))
b = S.BestFirst().run(g, rel, start, g.n // 10, np.random.default_rng([11, sd]))
a = ax[1]; x = np.arange(1, len(m.trusts) + 1)
a.plot(x, m.trusts, color=BLUE, lw=1.3)
dm = x[np.array(m.moves, bool)]
a.vlines(dm, -.09, -.02, color=RED, lw=.6)
a.text(len(x) * 1.005, -.055, "depth\nmoves", color=INK, fontsize=8, va="center"); a.text(len(x) * 1.005, m.trusts[-1], "trust", color=INK, fontsize=8, va="center")
a.set_ylim(-.1, 1.05); a.set_xlim(0, len(x)); a.set_xlabel("Visits"); a.set_title("(b) One run on Twitch ES: depth moves cluster where trust is low", loc="left")
f.tight_layout(w_pad=1.2); save(f, "inside")
print("ES run: TSS hits", sum(t.hits), "Best-First hits", sum(b.hits), "depth moves", int(np.sum(m.moves)))

# --- what each strategy visits -------------------------------------------------------------------
import networkx as nx
g = load("PTBR", root); rel = g.labels == 1
G = nx.from_scipy_sparse_array(g.A)
pos = nx.spring_layout(G, seed=3, iterations=60, k=2.2 / np.sqrt(g.n)); P = np.array([pos[i] for i in range(g.n)])
lim = np.quantile(P, [.01, .99], axis=0)
f, ax = plt.subplots(1, 4, figsize=(FULL, 2.1))
start = int(np.random.default_rng([7, 1]).integers(g.n)); B = g.n // 10
for a, (n, mm) in zip(ax, {"BFS": S.BFS(), "DFS": S.DFS(), "HDBMS (preprint)": S.HDBMS(), "TSS (this paper)": S.TSS()}.items()):
    t = mm.run(g, rel, start, B, np.random.default_rng([11, 1])); o = np.array(t.order); hit = np.array(t.hits)
    a.scatter(*P.T, s=1.2, color="#dcdcdc", lw=0, rasterized=True)
    e = [(P[t.parent[v]], P[v]) for v in o[1:]]
    a.add_collection(matplotlib.collections.LineCollection(e, colors="#9dc8f7", lw=.35, alpha=.8))
    a.scatter(*P[o[~hit]].T, s=5, color=SEC, lw=0, label="visited, not relevant"); a.scatter(*P[o[hit]].T, s=9, color=ORANGE, lw=.3, ec="white", label="visited, relevant", zorder=3)
    a.scatter(*P[start], marker="*", s=45, color=INK, zorder=4, lw=0, label="start")
    a.set_title(f"{n}\n{hit.sum()} of {rel.sum()} relevant found", loc="left"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    for sp in a.spines.values(): sp.set_visible(False)
    a.set_xlim(lim[0, 0], lim[1, 0]); a.set_ylim(lim[0, 1], lim[1, 1])
h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=3, loc="lower center", fontsize=8, bbox_to_anchor=(.5, -.03))
f.tight_layout(rect=(0, .05, 1, 1), w_pad=.5); save(f, "network")

# --- scaling ---------------------------------------------------------------------------------------
if os.path.exists(scaling):
    s = pd.read_csv(scaling).groupby(["method", "B"]).mean(numeric_only=True)
    f, a = plt.subplots(figsize=(COL, 2.3))
    for m in ("TSS", "Best-First", "DFS", "BFS"):
        x = s.loc[m]; a.loglog(x.edges, x.seconds, "-o", color=STY[m][0], ls=STY[m][1], lw=1.3, ms=3.2, mec="white", mew=.5, label=m)
    e = np.array(s.loc["TSS"].edges); y = np.array(s.loc["TSS"].seconds)
    a.loglog(e, y[-1] * e / e[-1], color=AX, lw=.8); a.text(e[0] * 1.05, y[-1] * e[0] / e[-1] * .55, "slope 1", fontsize=8, color=SEC)
    a.set_xlabel("Edges scanned"); a.set_ylabel("Run time (s)"); a.set_ylim(top=30); a.legend(fontsize=8, loc="upper left", ncol=2); f.tight_layout(); save(f, "scaling")
