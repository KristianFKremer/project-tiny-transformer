"""Is ICL emergence a jump or a smooth rise? Fit accuracy and log p(correct answer) against log10(params).

For each task, seed and k-shot, both metrics are fitted with a straight line over a range of the
scaling ladder, at the LR chosen for each config (results/aggregate/{sweep}_lr_selection.csv).
Reported per (task, k) as mean ± std over seeds:
  - lp_slope:   log p slope in nats per 10x parameters
  - *_r2:       R² of the linear fit (close to 1 = steady rise in log params)
  - *_maxjump:  largest increase between neighbouring configs as a share of the total rise
                (close to 1 = one step carries the whole change)

Usage (from the repo root):
    python scripts/logprob_slope.py                             # scaling_lr_probe, tt-2k ... tt-808k
    python scripts/logprob_slope.py --lo tt-5k --hi tt-808k --tasks decoding
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(REPO_ROOT)

import argparse
import json

import numpy as np
import pandas as pd

from src.configs.model_configs import lr_configkey

LADDER = ['tt-2k', 'tt-5k', 'tt-9k', 'tt-14k', 'tt-26k', 'tt-92k', 'tt-141k', 'tt-808k', 'tt-3M']


def fit_line(x, y):
    """Slope, R² and largest neighbour step (share of the total rise) of y against x."""
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (intercept + slope * x)
    total = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (resid ** 2).sum() / total if total > 0 else float('nan')
    rise = y[-1] - y[0]
    maxjump = np.diff(y).max() / rise if rise > 0 else float('nan')
    return slope, r2, maxjump


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sweep', default='scaling_lr_probe', help='LR-grid sweep whose LR selection is used.')
    parser.add_argument('--tasks', nargs='+', default=['decoding', 'mapping', 'addition'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--lo', default='tt-2k', choices=LADDER, help='First config of the fit range.')
    parser.add_argument('--hi', default='tt-808k', choices=LADDER, help='Last config (tt-3M is saturated by default).')
    parser.add_argument('--results_root', default=os.path.join(REPO_ROOT, 'results'))
    parser.add_argument('--out', default=None, help='CSV path (default: results/aggregate/{sweep}_logprob_slope.csv).')
    args = parser.parse_args()

    agg = os.path.join(args.results_root, 'aggregate')
    sel = pd.read_csv(os.path.join(agg, f'{args.sweep}_lr_selection.csv'))
    sel = sel[sel.selected]
    table = pd.read_csv(os.path.join(agg, f'{args.sweep}_table.csv'))
    params = dict(zip(table.config, table.params))
    fit_configs = LADDER[LADDER.index(args.lo):LADDER.index(args.hi) + 1]

    rows = []
    for task in args.tasks:
        lrs = {r.config: r.lr for r in sel[sel.task == task].itertuples()}
        for seed in args.seeds:
            with open(os.path.join(args.results_root, f'seed{seed}', 'evaluation', f'suite_{task}.json')) as f:
                suite = json.load(f)
            for k in range(6):
                runs = [suite[lr_configkey(c, lrs[c])] for c in fit_configs]
                x = np.log10([params[c] for c in fit_configs])
                row = {'task': task, 'seed': seed, 'k_shot': k}
                for name, key in (('lp', f'{k}_shot_logprob'), ('acc', f'{k}_shot_accuracy')):
                    slope, r2, maxjump = fit_line(x, np.array([r[key] for r in runs]))
                    row.update({f'{name}_slope': slope, f'{name}_r2': r2, f'{name}_maxjump': maxjump})
                rows.append(row)

    per_seed = pd.DataFrame(rows)
    summary = per_seed.drop(columns='seed').groupby(['task', 'k_shot']).agg(['mean', 'std'])
    summary.columns = [f'{m}_{s}' for m, s in summary.columns]
    summary = summary.reset_index()
    summary.insert(2, 'fit_range', f'{args.lo}..{args.hi}')
    summary.insert(3, 'n_seeds', len(args.seeds))

    out = args.out or os.path.join(agg, f'{args.sweep}_logprob_slope.csv')
    summary.to_csv(out, index=False)
    pd.set_option('display.width', 250)
    print(f'{args.sweep}, fit {args.lo} .. {args.hi}, seeds {args.seeds}')
    print(summary.drop(columns=['fit_range', 'n_seeds']).round(2).to_string(index=False))
    print(f'-> {out}')


if __name__ == '__main__':
    main()
