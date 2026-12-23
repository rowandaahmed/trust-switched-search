"""Write the LaTeX tables and number macros used by the paper."""
import json
import sys

import pandas as pd

R = json.load(open(sys.argv[1])); st = pd.read_csv(sys.argv[2]); out = sys.argv[3]
NET = ["facebook", "git", "lastfm_asia", "deezer_gendered", "ES", "FR", "PTBR", "RU"]
HEAD = ["Facebook", "GitHub", "LastFM", "Deezer", "Tw. ES", "Tw. FR", "Tw. PT", "Tw. RU"]
LAB = {"RW": "Random walk", "RW-p": "Biased RW", "MOD": "Max.\\ observed degree", "A*": "A*-style", "eps-Best-First": "$\\epsilon$-greedy best-first",
       "Best-First": "Best-first", "D3TS": "D$^3$TS", "HDBMS": "HDBMS (preprint)", "TSS": "\\textbf{\\ts{} (this paper)}"}
MAIN = ["BFS", "DFS", "RW", "MOD", "RW-p", "A*", "eps-Best-First", "Best-First", "D3TS", "HDBMS", "TSS"]


def ptxt(p):
    if p >= .001:
        return f"{p:.3f}"
    b, e = f"{p:.0e}".split("e"); return f"${b}{{\\times}}10^{{{int(e)}}}$"


L = ["\\begin{tabular}{@{}l" + "r" * 9 + "rrr@{}}", "\\toprule",
     "Method & " + " & ".join(HEAD) + " & \\textbf{Mean} & Avg.\\ rank & $p_{\\text{Holm}}$ & W/L\\\\"]
for met, title in (("recall", "Recall at budget"), ("auc", "Area under the harvest curve")):
    D = pd.DataFrame(R[met]["dataset"]).loc[NET]
    D.loc["mean"] = D.mean()
    best = D[MAIN].round(3).max(axis=1)
    L += ["\\midrule", f"\\multicolumn{{13}}{{@{{}}l}}{{\\emph{{{title}}}}}\\\\"]
    for m in MAIN:
        c = [f"\\textbf{{{D[m][n]:.3f}}}" if round(D[m][n], 3) == best[n] else f"{D[m][n]:.3f}" for n in NET + ["mean"]]
        v = R[met]["main"].get(m)
        tail = [ptxt(v["holm"]), f"{int(v['sig_win'])}/{int(v['sig_loss'])}"] if v else ["--", "--"]
        L.append(" & ".join([LAB.get(m, m)] + c + [f"{R[met]['ranks'][m]:.1f}"] + tail) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{out}/tab_main.tex", "w").write("\n".join(L))

AB = [("TSS", "Trust rule (\\ts{})"), ("Best-First", "No depth moves (best-first)"), ("TSS-fixed", "Constant rate 0.25"),
      ("TSS-coh", "Trust rule, coherence stack"), ("TSS-bandit", "Thompson bandit"), ("TSS-QL", "Q-learning")]
L = ["\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule", "Switch & Recall & AUC & MPR & $p_{\\text{Holm}}$ & W/L\\\\", "\\midrule"]
for m, n in AB:
    v = R["recall"]["abl"].get(m)
    L.append(f"{n} & {R['recall']['mean'][m]:.3f} & {R['auc']['mean'][m]:.3f} & {R['mpr']['mean'][m]:.3f} & " +
             (f"{ptxt(v['holm'])} & {int(v['sig_win'])}/{int(v['sig_loss'])}" if v else "-- & --") + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{out}/tab_abl.tex", "w").write("\n".join(L))

L = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule", "Method & MPR & Strict MPR & Path length & $p_{\\text{Holm}}$\\\\", "\\midrule"]
for m in MAIN:
    v = R["mpr"]["main"].get(m)
    L.append(f"{LAB.get(m, m)} & {R['mpr']['mean'][m]:.3f} & {R['mpr_strict']['mean'][m]:.3f} & {R['plen'][m]:.1f} & " + (ptxt(v["holm"]) if v else "--") + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{out}/tab_mpr.tex", "w").write("\n".join(L))

s = st.groupby(["data", "cls", "share", "method"]).recall.mean().groupby(["data", "share", "method"]).mean().groupby(["share", "method"]).mean().unstack()
clean = pd.DataFrame(R["recall"]["dataset"]).drop("lastfm_asia").mean()
L = ["\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule", "& \\multicolumn{5}{c}{Share of nodes with permuted attributes}\\\\", "\\cmidrule(l){2-6}", "Method & 0 & 0.25 & 0.50 & 0.75 & 1\\\\", "\\midrule"]
for m in ["BFS", "DFS", "A*", "eps-Best-First", "Best-First", "TSS-bandit", "TSS"]:
    n = "Thompson bandit switch" if m == "TSS-bandit" else LAB.get(m, m)
    L.append(f"{n} & {clean[m]:.3f} & " + " & ".join(f"{x:.3f}" for x in s[m]) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{out}/tab_stress.tex", "w").write("\n".join(L))

a = R["recall"]["mean"]
mac = dict(nTasks=int(R["n_tasks"]), nRuns=f"{R['n_runs']:,}".replace(",", "\\,"), recHD=f"{a['TSS']:.3f}", recBFS=f"{a['BFS']:.3f}", recDFS=f"{a['DFS']:.3f}",
           recRWp=f"{a['RW-p']:.3f}", recAS=f"{a['A*']:.3f}", recBF=f"{a['Best-First']:.3f}", recOld=f"{a['HDBMS']:.3f}",
           recDT=f"{a['D3TS']:.3f}", pDT=ptxt(R["recall"]["main"]["D3TS"]["p"]), recEps=f"{a['eps-Best-First']:.3f}", pBF=f"{R['recall']['main']['Best-First']['p']:.2f}", fixW=int(R["recall"]["abl"]["TSS-fixed"]["sig_win"]),
           eceHD=f"{R['cal']['TSS']['ece']:.3f}", eceBF=f"{R['cal']['Best-First']['ece']:.3f}")
open(f"{out}/numbers.tex", "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()))
