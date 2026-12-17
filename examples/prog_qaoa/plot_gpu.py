"""Plot of the GPU scan (gpu_scan.py, variant x, CUAOA on the CIP pool).

Three panels over the number of Prog-QAOA data qubits (families of equal
size pooled), median and min-max over the instances:
  (a) P(opt) at the largest depth p_max that every instance reached
      (or --p) versus random sampling (p = 0, |+>^N),
  (b) TTS* = min over p of L(p) * shots(99 %) for the sequential and the
      parallel circuit (one accumulator per time step, tts_parallel.py
      "slice") versus random sampling,
  (c) GPU time per instance (all depths, 5 starts + warm start, L-BFGS).
A table of the same numbers is printed.

Usage (from examples/prog_qaoa/):
  python plot_gpu.py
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
SCAN = ROOT / 'docs' / 'results' / 'prog_qaoa' / 'gpu_scan.jsonl'
PAR = ROOT / 'docs' / 'results' / 'prog_qaoa_parallel' / 'gpu_scan.jsonl'
META = ROOT / 'docs' / 'results' / 'prog_qaoa' / 'gpu_scan_meta.json'
FIG = ROOT / 'docs' / 'figures' / 'prog_qaoa' / '17_gpu_scan.png'

# categorical slots 1-3 of the reference palette (dataviz skill), as in plot_tts.py
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
TEXT, MUTED, GRID = '#191919', '#666666', '#e4e4e4'


def load(scan, par):
    """{(source): {p: row}} with TTS_slice from the parallel file."""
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


def instance_seconds(rows):
    """GPU seconds of one instance, as gpu_scan.instance_seconds: each run
    (Slurm job) writes its total into every row; continued runs add up."""
    runs = {}
    for r in rows:
        run = r.get('slurm_job') or r.get('started')
        runs[run] = max(runs.get(run, 0.0), r.get('seconds') or 0.0)
    return sum(runs.values())


def truncate(tasks, pmax):
    return {s: {p: r for p, r in t.items() if p <= pmax} for s, t in tasks.items()}


def tts_star(task, key):
    vals = [r.get(key) for p, r in task.items() if p > 0 and r.get(key)]
    return min(vals) if vals else np.nan


def summarize(tasks):
    """{N_data: dict of arrays over the instances of that size}."""
    by_n = defaultdict(lambda: defaultdict(list))
    for task in tasks.values():
        r0, r5 = task[0], task[max(task)]
        d = by_n[r0['N_data']]
        d['families'].append(r0['family'])
        d['p_opt_rand'].append(r0['P_opt'])
        d['p_opt'].append(r5['P_opt'])
        d['p_feas'].append(r5['P_feasible'])
        d['tts_rand'].append(r0['TTS'])
        d['tts_seq'].append(tts_star(task, 'TTS'))
        d['tts_par'].append(tts_star(task, 'TTS_slice'))
        d['gpu_s'].append(instance_seconds(task.values()))   # all runs (p 1-5, then p 6-10)
    return {n: {k: (v if k == 'families' else np.array(v, float)) for k, v in d.items()}
            for n, d in sorted(by_n.items())}


def style(ax):
    ax.set_yscale('log')
    ax.grid(True, which='major', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)
    ax.set_xlabel('Prog-QAOA-Daten-Qubits', color=TEXT)


def finish(ax, sizes, room=True):
    ax.set_xticks(sizes)
    ax.set_xlim(sizes[0] - 1.2, sizes[-1] + 1.2)
    if room:
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo / 30, hi)                # room for the factor row above the x axis


def series(ax, sizes, data, key, color, label, dx=0.0, hollow=False):
    vals = [data[n][key] for n in sizes]
    med = np.array([np.nanmedian(v) for v in vals])
    lo = med - np.array([np.nanmin(v) for v in vals])
    hi = np.array([np.nanmax(v) for v in vals]) - med
    ax.errorbar(np.array(sizes) + dx, med, yerr=[lo, hi], color=color, marker='o',
                markersize=6, linewidth=2, capsize=3, elinewidth=1.2, label=label,
                markerfacecolor='white' if hollow else color, markeredgewidth=1.5)
    return med


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scan', type=Path, default=SCAN)
    parser.add_argument('--par', type=Path, default=PAR)
    parser.add_argument('--out', type=Path, default=FIG)
    parser.add_argument('--p', type=int, help='largest depth (default: common to all instances)')
    args = parser.parse_args()
    tasks = load(args.scan, args.par)
    reached = min(max(t) for t in tasks.values())
    pmax = args.p or reached
    data = summarize(truncate(tasks, pmax))
    sizes = list(data)
    gpu = ''
    if META.exists():
        names = {g['name'] for g in json.loads(META.read_text())['gpu_run']['gpus'].values()}
        gpu = ', '.join(sorted(n.replace('NVIDIA GeForce ', '') for n in names))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), facecolor='white')

    ax = axes[0]
    style(ax)
    opt = series(ax, sizes, data, 'p_opt', BLUE, f'X-Mixer, p = {pmax}')
    rnd = series(ax, sizes, data, 'p_opt_rand', ORANGE, 'Raten |+⟩ᴺ (p = 0)', hollow=True)
    for n, a, b in zip(sizes, opt, rnd):
        ax.text(n, 0.03, f'{a / b:.0f}×', transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=8, color=MUTED)
    ax.set_ylabel('P(Optimum)', color=TEXT)
    ax.set_title('(a) P(Optimum): Verstärkung gegenüber Raten', loc='left', color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    finish(ax, sizes)

    ax = axes[1]
    style(ax)
    seq = series(ax, sizes, data, 'tts_seq', BLUE, 'X-Mixer sequenziell', dx=-0.25)
    par = series(ax, sizes, data, 'tts_par', AQUA, 'X-Mixer parallel (Akku je Zeitschritt)', dx=0.25)
    rnd = series(ax, sizes, data, 'tts_rand', ORANGE, 'Raten |+⟩ᴺ', hollow=True)
    for n, a, c, b in zip(sizes, seq, par, rnd):
        ax.text(n, 0.03, f'{a / b:.0f}×\n{c / b:.0f}×', transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=7.5, color=MUTED, linespacing=1.3)
    ax.set_ylabel('TTS* [Schaltkreisschichten]', color=TEXT)
    ax.set_title(f'(b) TTS* (p ≤ {pmax}): Abstand zum Raten schrumpft', loc='left', color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    finish(ax, sizes)

    ax = axes[2]
    style(ax)
    series(ax, sizes, data, 'gpu_s', BLUE, 'GPU-Zeit')
    ref = np.array(sizes, float)
    anchor = np.nanmedian(data[sizes[-1]]['gpu_s'])
    ax.plot(ref, anchor * 2.0 ** (ref - sizes[-1]), color=MUTED, linestyle='--', linewidth=1)
    ax.annotate('∝ 2ᴺ', (sizes[0] + 3, anchor * 2.0 ** (sizes[0] + 3 - sizes[-1])),
                textcoords='offset points', xytext=(-6, 6), ha='right', color=MUTED, fontsize=9)
    ax.set_ylabel(f'Sekunden je Instanz (p = 1…{reached})', color=TEXT)
    finish(ax, sizes, room=False)
    ax.set_title(f'(c) GPU-Zeit ({gpu or "GPU"})', loc='left', color=TEXT, fontsize=11)

    counts = ', '.join(f'{n} q: {len(data[n]["gpu_s"])}' for n in sizes)
    fig.text(0.01, -0.04, f'Median, Balken: Min–Max über die Instanzen ({counts}); Zahlen über der '
             'x-Achse: Faktor X / Raten (b: oben sequenziell, unten parallel). Variante X auf CUAOA (L-BFGS, 5 Starts + Warmstart), '
             'Gewichte (1, 0, 100, 100).', fontsize=8.5, color=MUTED)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches='tight')
    print(f'wrote {args.out}')

    print(f"{'N':>3} {'inst':>4} {'P_opt rand':>10} {'P_opt':>9} {'×':>6} {'P_feas':>9} "
          f"{'TTS* seq':>9} {'TTS* par':>9} {'TTS rand':>9} {'seq/rand':>8} {'par/rand':>8} {'GPU s':>7}")
    for n, d in data.items():
        m = {k: np.nanmedian(v) for k, v in d.items() if k != 'families'}
        print(f"{n:3d} {len(d['gpu_s']):4d} {m['p_opt_rand']:10.2e} {m['p_opt']:9.2e} "
              f"{m['p_opt'] / m['p_opt_rand']:6.0f} {m['p_feas']:9.3f} {m['tts_seq']:9.2e} "
              f"{m['tts_par']:9.2e} {m['tts_rand']:9.2e} {m['tts_seq'] / m['tts_rand']:8.0f} "
              f"{m['tts_par'] / m['tts_rand']:8.0f} {m['gpu_s']:7.0f}")


if __name__ == '__main__':
    main()
