"""TTS* of the sequential and the parallel Prog-QAOA circuits.

Reads tts_parallel.py's JSON lines (one weight setting) and draws, per
variant (X, Grover), TTS* = min over p versus problem size (one-hot qubits
n*k*T), median and interquartile range over the instances, for the
sequential circuit, the parallel circuit (accumulator per time step and per
program) and the random baseline p = 0. A third panel shows the depth of
one layer.

Usage (from examples/prog_qaoa_parallel/):
  python plot_parallel.py
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'docs' / 'results' / 'prog_qaoa_parallel' / 'tts_parallel.jsonl'
FIG = ROOT / 'docs' / 'figures' / 'prog_qaoa' / '16_tts_parallel.png'

# categorical slots 1-3 of the reference palette (dataviz skill)
SERIES = [('sequential', 'sequentiell (1 Akkumulator + Flag)', '#257de0', 'o'),
          ('slice', 'parallel, Akkumulator je Zeitschritt', '#f47230', 's'),
          ('program', 'parallel, Akkumulator je Programm', '#00b894', 'D')]
RANDOM = ('Zufall (p = 0)', '#666666')
TITLE = {'x': 'Prog-QAOA X', 'grover': 'Prog-QAOA Grover'}
TEXT, MUTED, GRID = '#191919', '#666666', '#e4e4e4'


def style(ax, log=True):
    if log:
        ax.set_yscale('log')
    ax.grid(True, which='major', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)


def load(path, weights):
    tasks = defaultdict(dict)                 # (family, seed, variant) -> {p: row}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        if [float(w) for w in r['weights']] == weights:
            tasks[(r['family'], r['seed'], r['variant'])][r['p']] = r
    return tasks


def size_of(r):
    return r['n'] * r['k'] * r['T']


def star(task, mode):
    vals = [r[f'TTS_{mode}'] for p, r in task.items() if p > 0 and r[f'TTS_{mode}']]
    return min(vals) if vals else np.nan


def panel_tts(ax, tasks, variant):
    sizes = sorted({size_of(next(iter(t.values()))) for (f, s, v), t in tasks.items() if v == variant})
    families = defaultdict(set)
    for (f, s, v), t in tasks.items():
        families[size_of(next(iter(t.values())))].add(f)
    curves = [(m, lab, col, mk, lambda t, m=m: star(t, m)) for m, lab, col, mk in SERIES]
    curves.append(('random', RANDOM[0], RANDOM[1], 'v', lambda t: t[0]['TTS_sequential']))
    offsets = np.linspace(-0.4, 0.4, len(curves))
    for (mode, label, color, marker, value), dx in zip(curves, offsets):
        med, lo, hi = [], [], []
        for N in sizes:
            vals = [value(t) for (f, s, v), t in tasks.items()
                    if v == variant and size_of(next(iter(t.values()))) == N]
            q1, q2, q3 = np.nanpercentile(vals, [25, 50, 75])
            med.append(q2), lo.append(q2 - q1), hi.append(q3 - q2)
        ax.errorbar(np.array(sizes) + dx, med, yerr=[lo, hi], color=color, marker=marker,
                    markersize=6, capsize=3, linewidth=2 if mode != 'random' else 1.5,
                    linestyle=':' if mode == 'random' else '-', label=label,
                    markerfacecolor='white' if mode == 'random' else color, markeredgewidth=1.5)
    ax.set_xticks(sizes, [f'{N}\n' + '\n'.join(sorted(families[N])) for N in sizes], fontsize=8)
    ax.set_xlabel('Problemgröße N [One-Hot-Qubits n·k·T]', color=TEXT)
    ax.set_ylabel('TTS* [Schaltkreisschichten]', color=TEXT)
    ax.set_title(TITLE[variant], loc='left', color=TEXT, fontsize=11)


def panel_depth(ax, tasks):
    fams = sorted({f for f, s, v in tasks}, key=lambda f: (size_of(next(
        iter(next(t for (ff, s, v), t in tasks.items() if ff == f).values()))), f))
    width = 0.13
    x = np.arange(len(fams))
    for j, (variant, hatch) in enumerate((('x', None), ('grover', '//'))):
        for i, (mode, label, color, _) in enumerate(SERIES):
            vals = [np.median([t[1][f'depth_{mode}'] for (f, s, v), t in tasks.items()
                               if f == fam and v == variant and 1 in t]) for fam in fams]
            pos = x + (j * len(SERIES) + i - 2.5) * width
            ax.bar(pos, vals, width * 0.92, color=color, hatch=hatch, edgecolor='white',
                   linewidth=0.6, label=f'{label}' if j == 0 else None)
    ax.set_xticks(x, fams, fontsize=8)
    ax.set_ylabel('Tiefe L(1) [Schaltkreisschichten]', color=TEXT)
    ax.set_title('Tiefe einer Schicht (voll: X, schraffiert: Grover)', loc='left', color=TEXT, fontsize=11)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--out', type=Path, default=FIG)
    parser.add_argument('--weights', type=float, nargs=4, default=[1, 0, 100, 100])
    args = parser.parse_args()
    tasks = load(args.data, [float(w) for w in args.weights])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), facecolor='white')
    for ax, variant in zip(axes[:2], ('x', 'grover')):
        style(ax)
        panel_tts(ax, tasks, variant)
    axes[0].legend(fontsize=8, frameon=False, loc='upper left')
    style(axes[2], log=False)
    panel_depth(axes[2], tasks)
    axes[2].legend(fontsize=8, frameon=False, loc='upper left')
    n_inst = len({(f, s) for f, s, v in tasks})
    w = ':'.join(f'{v:g}' for v in args.weights)
    fig.suptitle(f'Sequentielle vs. parallele Programme: TTS* (99 %), {n_inst} Instanzen, '
                 f'Gewichte {w}, Tiefe ohne GlobalPhase-Barrieren', color=TEXT, fontsize=11)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print('wrote', args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out)


if __name__ == '__main__':
    main()
