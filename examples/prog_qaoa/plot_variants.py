"""X mixer (GPU, gpu_scan.py) versus Grover mixer (subspace, grover_scan.py).

Same instances, both optimized with L-BFGS and exact gradients. Two
panels over the number of data qubits, median and min-max over the
instances of that size:
  (a) P(opt) at the largest depth p_max that every instance of both
      variants reached (or --p), and random sampling of the initial state (p = 0:
      |+>^N for X, U_feas = uniform over the feasible schedules for Grover),
  (b) TTS* over p = 1..p_max for the sequential and the parallel circuit (one accumulator
      per time step) and the two random baselines.
A table of the medians is printed.

Usage (from examples/prog_qaoa/):
  python plot_variants.py
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from plot_gpu import TEXT, MUTED, style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'docs' / 'results'
FILES = {'x': (RES / 'prog_qaoa' / 'gpu_scan.jsonl', RES / 'prog_qaoa_parallel' / 'gpu_scan.jsonl'),
         'grover': (RES / 'prog_qaoa' / 'grover_subspace.jsonl',
                    RES / 'prog_qaoa_parallel' / 'grover_subspace.jsonl')}
FIG = ROOT / 'docs' / 'figures' / 'prog_qaoa' / '18_x_vs_grover.png'
# categorical slots 1 and 2 of the reference palette, as plot_tts.py
COLOR = {'x': '#257de0', 'grover': '#f47230'}
NAME = {'x': 'X', 'grover': 'Grover'}
RANDOM = {'x': '|+⟩ᴺ', 'grover': 'U_feas'}


def load(scan, par):
    tasks = defaultdict(dict)
    for line in Path(scan).read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        tasks[r['source']][r['p']] = r
    if Path(par).exists():
        for line in Path(par).read_text(encoding='utf-8').splitlines():
            q = json.loads(line)
            if q['source'] in tasks and q['p'] in tasks[q['source']]:
                tasks[q['source']][q['p']]['TTS_slice'] = q.get('TTS_slice')
    return tasks


def truncate(tasks, pmax):
    return {s: {p: r for p, r in t.items() if p <= pmax} for s, t in tasks.items()}


def star(task, key):
    vals = [r.get(key) for p, r in task.items() if p > 0 and r.get(key)]
    return min(vals) if vals else np.nan


def summarize(tasks):
    by_n = defaultdict(lambda: defaultdict(list))
    for task in tasks.values():
        r0, r5 = task[0], task[max(task)]
        d = by_n[r0['N_data']]
        d['p_rand'].append(r0['P_opt'])
        d['p_opt'].append(r5['P_opt'])
        d['tts_rand'].append(r0['TTS'] if r0['TTS'] else np.nan)
        d['tts_seq'].append(star(task, 'TTS'))
        d['tts_par'].append(star(task, 'TTS_slice'))
    return {n: {k: np.array(v, float) for k, v in d.items()} for n, d in sorted(by_n.items())}


def draw(ax, data, key, color, label, ls='-', hollow=False, dx=0.0):
    sizes = list(data)
    vals = [data[n][key] for n in sizes]
    if all(np.all(np.isnan(v)) for v in vals):
        return None
    med = np.array([np.nanmedian(v) for v in vals])
    lo = med - np.array([np.nanmin(v) for v in vals])
    hi = np.array([np.nanmax(v) for v in vals]) - med
    ax.errorbar(np.array(sizes) + dx, med, yerr=[lo, hi], color=color, linestyle=ls, marker='o',
                markersize=5.5, linewidth=1.8, capsize=2.5, elinewidth=1, label=label,
                markerfacecolor='white' if hollow else color, markeredgewidth=1.4)
    return med


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=FIG)
    parser.add_argument('--p', type=int, help='largest depth (default: common to all instances)')
    args = parser.parse_args()
    tasks = {v: load(*FILES[v]) for v in FILES}
    pmax = args.p or min(max(t) for v in tasks for t in tasks[v].values())
    data = {v: summarize(truncate(tasks[v], pmax)) for v in FILES}
    sizes = sorted(set(data['x']) | set(data['grover']))   # Grover alone above 24 qubits

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor='white')
    ax = axes[0]
    style(ax)
    for v, dx in (('x', -0.15), ('grover', 0.15)):
        draw(ax, data[v], 'p_opt', COLOR[v], f'{NAME[v]}, p = {pmax}', dx=dx)
        draw(ax, data[v], 'p_rand', COLOR[v], f'Raten {RANDOM[v]} (p = 0)', ls=':', hollow=True, dx=dx)
    ax.set_ylabel('P(Optimum)', color=TEXT)
    ax.set_title(f'(a) P(Optimum) bei p = {pmax}', loc='left', color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc='lower left')

    ax = axes[1]
    style(ax)
    for v, dx in (('x', -0.15), ('grover', 0.15)):
        draw(ax, data[v], 'tts_seq', COLOR[v], f'{NAME[v]} sequenziell', dx=dx)
        draw(ax, data[v], 'tts_par', COLOR[v], f'{NAME[v]} parallel', ls='--', dx=dx)
        draw(ax, data[v], 'tts_rand', COLOR[v], f'Raten {RANDOM[v]}', ls=':', hollow=True, dx=dx)
    ax.set_ylabel('TTS* [Schaltkreisschichten]', color=TEXT)
    ax.set_title(f'(b) TTS*, p ≤ {pmax}', loc='left', color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc='upper left', ncol=2)
    for ax in axes:
        ax.set_xticks(sizes)

    counts = ', '.join(f'{n} q: ' + '/'.join(str(len(data[v][n]['p_opt'])) if n in data[v] else '–'
                                             for v in ('x', 'grover')) for n in sizes)
    fig.text(0.01, -0.07, f'Median, Balken: Min–Max über die Instanzen (X/Grover: {counts}).'
             '\nX auf der GPU '
             '(CUAOA), Grover im zulässigen Unterraum (CPU), beide L-BFGS mit exaktem Gradienten, '
             '5 Starts + Warmstart. Parallel = ein Akkumulator je Zeitschritt.',
             fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, bbox_inches='tight')
    print(f'wrote {args.out}')

    print(f"{'N':>3} {'var':6} {'P_rand':>9} {'P_opt':>9} {'TTS seq':>9} {'TTS par':>9} "
          f"{'TTS rand':>9} {'seq/rand':>8} {'par/rand':>8}")
    for n in sizes:
        for v in ('x', 'grover'):
            if n not in data[v]:
                continue
            m = {k: np.nanmedian(a) for k, a in data[v][n].items()}
            print(f"{n:3d} {v:6} {m['p_rand']:9.2e} {m['p_opt']:9.2e} {m['tts_seq']:9.2e} "
                  f"{m['tts_par']:9.2e} {m['tts_rand']:9.2e} {m['tts_seq'] / m['tts_rand']:8.1f} "
                  f"{m['tts_par'] / m['tts_rand']:8.1f}")


if __name__ == '__main__':
    main()
