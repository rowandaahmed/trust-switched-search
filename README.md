# Trust-Switched Search (TSS)

Code, tests and results for the manuscript "Trust-Switched Search: Deciding Between Breadth and
Depth for Information Discovery in Social Networks" by Rowanda Ahmed (Üsküdar University).

TSS searches a social network for people who hold a given piece of information when only a limited
number of profiles can be visited. It compares what its probability estimates promised with what the
search found, and uses that ratio to choose between a breadth-ordered and a depth-ordered view of
the same frontier.

TSS develops the idea of HDBMS (arXiv:2508.14092); in this code `HDBMS` always means the preprint's rule.

## Reproducing the results

    pip install -r requirements.txt
    mkdir -p data paper/figs
    git clone --depth 1 https://github.com/benedekrozemberczki/MUSAE data/MUSAE
    git clone --depth 1 https://github.com/benedekrozemberczki/FEATHER data/FEATHER

    python -m pytest -q                                                        # tests
    python experiments/pretrain.py data results/policy.pkl                     # Q-table, development graphs only
    python experiments/run.py --root data --out results/runs.csv --policy results/policy.pkl --methods BFS DFS RW RW-p MOD Best-First eps-Best-First 'A*' HDBMS TSS TSS-bandit TSS-QL TSS-fixed TSS-coh   # about 45 min, 4 cores
    python experiments/run.py --root data --out results/runs_d3ts.csv --policy results/policy.pkl --methods D3TS --chunk 30   # about 20 min
    python experiments/d3ts_check.py data results/d3ts_check.csv 5              # sensitivity of D3TS to our choices
    python experiments/stress.py data results/stress.csv                       # about 4 min
    python experiments/scaling.py data results/scaling.csv                     # about 2 min
    python experiments/analyze.py results/runs.csv results/runs_d3ts.csv results/stats.json > results/stats.txt
    python experiments/tables.py results/stats.json results/stress.csv paper
    python experiments/figures.py results/runs.csv,results/runs_d3ts.csv results/stats.json results/scaling.csv data paper/figs

`run.py` resumes from an unfinished `runs.csv`. The two repositories are the original releases, by the
data's authors, of the SNAP networks used here.

The last two commands write the paper's tables (LaTeX) and figures (PDF) to `paper/`. The raw results
are already in `results/`, so the last three commands can be run without repeating the experiments.

## Files

- `tss/relevance.py`  P(node holds the information), estimated online
- `tss/search.py`     TSS, its variants and all baselines
- `tss/d3ts.py`       D3TS (Murai et al., 2018), reimplemented from the paper; deviations listed in the file
- `tss/meaning.py`    meaningful-path definition
- `HDBMS` is a reimplementation of the 2025 rule from the notebook and the preprint.

`results/runs_d3ts.csv` holds the 810 D3TS runs, on the same tasks and starts as `runs.csv`.

## Use of AI

The code was written, and the experiments and statistical analysis were run, with generative AI
(Claude, Anthropic). The author reviewed the content and takes full responsibility for it.

## License

MIT, see `LICENSE`. The network data are not included and keep the terms of their own repositories.
