"""P(opt) and TTS over the depth p for the X mixer (GPU) and the Grover mixer (subspace).

Answers whether larger p pays off: for every data-qubit size (families of
equal size pooled) the median over the instances of
  (a, b) the amplification P(opt, p) / P(opt, p = 0) for X and Grover,
  (c, d) TTS(p) / TTS(p = 0) of the sequential circuit, below 1 means
         better than sampling the initial state; the marker shows the
         depth with the smallest median.
A table of the median arg-min depth of TTS per size and variant is printed.

Usage (from examples/prog_qaoa/):
  python plot_depth.py
"""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from plot_gpu import TEXT, MUTED, GRID  # noqa: E402
from plot_variants import FILES, NAME, load  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / 'docs' / 'figures' / 'prog_qaoa' / '19_depth_scan.png'
# sequential single-hue ramp, light to dark = small to large instances
LIGHT, DARK = np.array([0xa8, 0xcb, 0xf5]) / 255, np.array([0x08, 0x22, 0x48]) / 255


def shades(sizes):
    """One colour per data-qubit size, the same in every panel."""
    ts = np.linspace(0, 1, len(sizes))
    return {n: tuple(LIGHT + t * (DARK - LIGHT)) for n, t in zip(sizes, ts)}


def curves(tasks, key):
    """{N_data: (ps, median ratio over the instances)} for key in P_opt / TTS."""
    by_n = defaultdict(list)
    for task in tasks.values():
        r0 = task[0]
        if not r0.get(key):
            continue
        by_n[r0['N_data']].append({p: r[key] / r0[key] for p, r in task.items() if r.get(key)})
    out = {}
    for n, rows in sorted(by_n.items()):
        ps = sorted(set.intersection(*(set(r) for r in rows)))
        out[n] = (np.array(ps), np.array([np.median([r[p] for r in rows]) for p in ps]), len(rows))
    return out


def argmin_p(tasks):
    by_n = defaultdict(list)
    for task in tasks.values():
        vals = {p: r['TTS'] for p, r in task.items() if p > 0 and r.get('TTS')}
        if vals:
            by_n[task[0]['N_data']].append((min(vals, key=vals.get), max(vals)))
    return {n: v for n, v in sorted(by_n.items())}


def panel(ax, data, title, ylabel, colors, mark_min=False):
    ax.set_yscale('log')
    ax.grid(True, which='major', color=GRID, linewidth=0.8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    for n, (ps, med, count) in data.items():
        color = colors[n]
        ax.plot(ps, med, color=color, marker='o', markersize=3.5, linewidth=1.6)
        if mark_min:
            j = int(np.argmin(np.where(ps > 0, med, np.inf)))
            ax.plot(ps[j], med[j], marker='D', markersize=7, color=color, markeredgecolor='white')
    ax.set_title(title, loc='left', color=TEXT, fontsize=11)
    ax.set_xlabel('Tiefe p', color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.set_xticks(range(0, 11))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=FIG)
    args = parser.parse_args()
    tasks = {v: load(*FILES[v]) for v in FILES}
    counts = {v: defaultdict(int) for v in tasks}
    for v in tasks:
        for t in tasks[v].values():
            counts[v][t[0]['N_data']] += 1
    sizes = sorted(set(counts['x']) | set(counts['grover']))
    colors = shades(sizes)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), facecolor='white', sharex=True)
    for col, v in enumerate(('x', 'grover')):
        panel(axes[0, col], curves(tasks[v], 'P_opt'), f'({"ab"[col]}) {NAME[v]}: P(opt, p) / P(opt, 0)',
              'Verstärkung gegenüber Raten', colors)
        panel(axes[1, col], curves(tasks[v], 'TTS'), f'({"cd"[col]}) {NAME[v]}: TTS(p) / TTS(0)',
              'TTS relativ zum Raten', colors, mark_min=True)
        axes[1, col].axhline(1, color=MUTED, linestyle=':', linewidth=1)
    handles = [plt.Line2D([], [], color=colors[n], marker='o', markersize=3.5, linewidth=1.6)
               for n in sizes]
    labels = [f"{n} q ({counts['x'].get(n, '–')}/{counts['grover'].get(n, '–')})" for n in sizes]
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False,
               fontsize=9, title='Daten-Qubits\n(Instanzen X/Grover)', title_fontsize=9)
    fig.text(0.01, -0.02, 'Median über die Instanzen gleicher Größe. X auf der GPU (CUAOA), Grover im '
             'zulässigen Unterraum (CPU), beide L-BFGS mit exaktem Gradienten, Warmstart von p − 1. '
             'TTS sequenziell; Raute: Tiefe mit kleinstem Median.', fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, bbox_inches='tight')
    print(f'wrote {args.out}')

    print(f"{'N':>3} {'var':6} {'inst':>4} {'p_max':>5} {'argmin p (median)':>18} {'at p_max':>9}")
    for v in ('x', 'grover'):
        for n, vals in argmin_p(tasks[v]).items():
            best = np.array([b for b, _ in vals])
            top = max(m for _, m in vals)
            print(f"{n:3d} {v:6} {len(vals):4d} {top:5d} {np.median(best):18.1f} "
                  f"{np.mean(best == top):9.0%}")


if __name__ == '__main__':
    main()
