"""Time-to-solution plot in the style of Fig. 5 of the IF-QAOA paper.

Reads the JSON lines of tts_scan.py (one weight setting, --weights) and
draws three panels:
  (a) median TTS over the instances of a family n<n>_k<k>_T<T> versus QAOA
      depth p (p = 0: random baseline = measuring the initial state),
  (b) TTS* = min over p versus problem size, median and interquartile range
      over all instances of that size, with an exponential fit a * b^x per
      method. Size (--x): one-hot qubits n*k*T (as the QUBO baselines count
      them), Prog-QAOA data qubits n*T*ceil(log2 k), or log2 of the number
      of schedules k^(nT). Families of equal size are pooled.
  (c) TTS* of variant X versus variant Grover, one dot per instance.

Usage (from examples/prog_qaoa/):
  python plot_tts.py
  python plot_tts.py --x data --weights 1 1 100 100 --out ../../docs/figures/prog_qaoa/tts_w.png
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'docs' / 'results' / 'prog_qaoa' / 'tts_scan.jsonl'
FIG = ROOT / 'docs' / 'figures' / 'prog_qaoa' / '15_tts.png'

# categorical slots 1 and 2 of the reference palette (dataviz skill)
COLOR = {'x': '#257de0', 'grover': '#f47230'}
LABEL = {'x': 'Prog-QAOA X', 'grover': 'Prog-QAOA Grover'}
RANDOM_LABEL = {'x': r'Zufall $|+\rangle$ (p = 0, X)', 'grover': r'Zufall $U_{feas}$ (p = 0, Grover)'}
TEXT, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
X_AXIS = {
    'onehot': ('Problemgröße N [One-Hot-Qubits n·k·T]', lambda r: r['n'] * r['k'] * r['T']),
    'data': ('Problemgröße N [Prog-QAOA-Daten-Qubits]', lambda r: r['N_data']),
    'schedules': ('log₂(Anzahl Fahrpläne $k^{nT}$)', lambda r: round(r['n'] * r['T'] * np.log2(r['k']), 2)),
}


def shade(color, t):
    """t in [0, 1]: 0 = light tint, 1 = dark shade of color."""
    c = np.array(to_rgb(color))
    return tuple(c + (1 - c) * 0.55 * (1 - 2 * t)) if t < 0.5 else tuple(c * (1 - 0.45 * (2 * t - 1)))


def family(r):
    return r.get('family') or f"n{r['n']}_k{r['k']}_T{r['T']}"


def load(path, weights, size_of):
    """{(family, seed, variant): {p: row}} for one weight setting, and
    {family: size}."""
    by_task, size, skipped = defaultdict(dict), {}, 0
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        if [float(w) for w in r['weights']] != weights:
            skipped += 1
            continue
        if r['TTS'] is not None:
            by_task[(family(r), r['seed'], r['variant'])][r['p']] = r
            size[family(r)] = size_of(r)
    if skipped:
        print(f'skipped {skipped} rows with other weights than {weights}')
    return by_task, size


def tts_star(task):
    return min(r['TTS'] for p, r in task.items() if p > 0)


def style(ax):
    ax.set_yscale('log')
    ax.grid(True, which='major', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)


def panel_a(ax, by_task, families, variants):
    ps = sorted({p for task in by_task.values() for p in task})
    for variant in variants:
        for i, fam in enumerate(families):
            t = i / max(1, len(families) - 1)
            med = []
            for p in ps:
                vals = [task[p]['TTS'] for (f, _, v), task in by_task.items()
                        if f == fam and v == variant and p in task]
                med.append(np.median(vals) if vals else np.nan)
            ax.plot(range(len(ps)), med, color=shade(COLOR[variant], 0.15 + 0.7 * t),
                    linewidth=2, marker='o', markersize=5, label=f'{LABEL[variant]} {fam}')
    ax.set_xticks(range(len(ps)), [f'{p}\nZufall' if p == 0 else str(p) for p in ps])
    ax.set_xlabel('QAOA-Tiefe p', color=TEXT)
    ax.set_ylabel('Median TTS [Schaltkreisschichten]', color=TEXT)
    ax.legend(fontsize=7, frameon=False, ncol=1 if len(families) < 4 else 2)
    ax.set_title('(a)', loc='left', color=TEXT, fontsize=11)


def panel_b(ax, by_task, size, variants, xlabel):
    sizes = sorted(set(size.values()))
    step = min(np.diff(sizes)) if len(sizes) > 1 else 1.0
    series = []
    for variant in variants:
        series.append((LABEL[variant], COLOR[variant], '-', 'o', tts_star, variant))
        series.append((RANDOM_LABEL[variant], COLOR[variant], ':', 's',
                       lambda task: task[0]['TTS'], variant))
    offsets = np.linspace(-0.12, 0.12, len(series)) * step
    for (label, color, ls, marker, value, variant), dx in zip(series, offsets):
        xs, ys, med, lo, hi = [], [], [], [], []
        for N in sizes:
            vals = [value(task) for (f, _, v), task in by_task.items()
                    if size[f] == N and v == variant]
            xs += [N] * len(vals)
            ys += vals
            q1, q2, q3 = np.percentile(vals, [25, 50, 75])
            med.append(q2), lo.append(q2 - q1), hi.append(q3 - q2)
        ax.errorbar(np.array(sizes) + dx, med, yerr=[lo, hi], color=color, linestyle='none',
                    marker=marker, markersize=6, capsize=3, linewidth=1.5,
                    markerfacecolor=color if ls == '-' else 'white', markeredgewidth=1.5)
        if len(sizes) > 1:
            slope, icept = np.polyfit(xs, np.log(ys), 1)
            grid = np.linspace(min(sizes) - 0.3 * step, max(sizes) + 0.3 * step, 50)
            ax.plot(grid, np.exp(icept + slope * grid), color=color,
                    linestyle=ls if ls != '-' else '--', linewidth=1.5, alpha=0.9,
                    label=f'{label}: ${np.exp(slope):.2f}^N$')
        else:
            ax.plot([], [], color=color, marker=marker, linestyle='none', label=label)
    fams = defaultdict(list)
    for f, N in size.items():
        fams[N].append(f)
    ax.set_xticks(sizes, [f'{N:g}\n' + '\n'.join(sorted(fams[N])) for N in sizes], fontsize=8)
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel('TTS* [Schaltkreisschichten]', color=TEXT)
    ax.legend(fontsize=8, frameon=False, loc='upper left')
    ax.set_title('(b)', loc='left', color=TEXT, fontsize=11)


def panel_c(ax, by_task, families):
    pts = defaultdict(list)
    for (fam, seed, variant), task in by_task.items():
        if variant == 'grover' and (fam, seed, 'x') in by_task:
            pts[fam].append((tts_star(task), tts_star(by_task[(fam, seed, 'x')])))
    faster = sum(g < x for v in pts.values() for g, x in v)
    total = sum(len(v) for v in pts.values())
    for i, fam in enumerate(families):
        if not pts[fam]:
            continue
        g, x = np.array(pts[fam]).T
        ax.scatter(g, x, s=36, color=shade(COLOR['x'], 0.15 + 0.7 * i / max(1, len(families) - 1)),
                   edgecolor='white', linewidth=1, label=fam, zorder=3)
    ax.set_xscale('log')
    lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lim, lim, color=TEXT, linewidth=1)
    ax.set_xlim(lim), ax.set_ylim(lim)
    ax.set_xlabel('TTS* Prog-QAOA Grover', color=TEXT)
    ax.set_ylabel('TTS* Prog-QAOA X', color=TEXT)
    ax.text(0.97, 0.04, f'Grover schneller: {faster}/{total} Instanzen\n(Punkte über der Diagonale)',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=8, color=MUTED)
    ax.legend(fontsize=8, frameon=False, loc='upper left')
    ax.set_title('(c)', loc='left', color=TEXT, fontsize=11)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=DATA, help='JSON lines from tts_scan.py')
    parser.add_argument('--out', type=Path, default=FIG, help='PNG file')
    parser.add_argument('--weights', type=float, nargs=4, default=[1, 0, 100, 100],
                        metavar=('C', 'W', 'O', 'D'), help='which scan to plot (default: 1 0 100 100)')
    parser.add_argument('--x', choices=list(X_AXIS), default='onehot',
                        help='problem size in panel (b) (default: onehot)')
    args = parser.parse_args()
    xlabel, size_of = X_AXIS[args.x]
    by_task, size = load(args.data, [float(w) for w in args.weights], size_of)
    if not by_task:
        raise SystemExit(f'no rows with weights {args.weights} in {args.data}')
    families = sorted(size, key=lambda f: (size[f], f))
    variants = [v for v in ('x', 'grover') if any(k[2] == v for k in by_task)]
    n_inst = len({(f, s) for f, s, _ in by_task})

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), facecolor='white')
    for ax in axes:
        style(ax)
    panel_a(axes[0], by_task, families, variants)
    panel_b(axes[1], by_task, size, variants, xlabel)
    if len(variants) == 2:
        panel_c(axes[2], by_task, families)
    else:
        axes[2].set_visible(False)
    w = ':'.join(f'{v:g}' for v in args.weights)
    fig.suptitle(f'Time to Solution (99 %), {n_inst} SimBench-Instanzen, Gewichte C:W:O:D = {w}',
                 color=TEXT, fontsize=11)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print('wrote', args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out)


if __name__ == '__main__':
    main()
