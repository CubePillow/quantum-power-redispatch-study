"""Small worked example for task 3: one instance, its exact Pareto front in real
units, and which front schedules each method measures with few shots per weight.

Usage (from examples/benchmarks/):
    python pareto_example.py                                  # n3_k3_T2/seed_005 (N = 18), 10 shots per weight
    python pareto_example.py n2_k4_T2/seed_003 --front-shots 5
Writes pareto_example_hv.png (HV ratio over shots), pareto_example_found.png
(which front schedules each method measured) and pareto_example.md (front table).
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import paper_compare as pc
import pareto_compare as pa

HERE = Path(__file__).resolve().parent
SHOW = [('X mixer + penalty', 'full'), ('GM-QAOA', 'full'), ('IF-QAOA', 'full'), ('IF-QAOA', 'transfer'),
        ('Prog-QAOA (X)', 'full'), ('Prog-QAOA (Grover)', 'full'),
        ('Uniform (feasible)', '-'), ('Exact (weighted sum)', '-')]
SHORT = {'X mixer + penalty': 'X', 'GM-QAOA': 'GM', 'IF-QAOA': 'IF', 'Prog-QAOA (X)': 'Prog X',
         'Prog-QAOA (Grover)': 'Prog Grover', 'Uniform (feasible)': 'Unif', 'Exact (weighted sum)': 'WS'}
COL = {'X mixer + penalty': 'C0', 'GM-QAOA': 'C1', 'IF-QAOA': 'C2', 'Prog-QAOA (X)': 'C4',
       'Prog-QAOA (Grover)': 'C5', 'Uniform (feasible)': 'grey', 'Exact (weighted sum)': 'k'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('instance', nargs='?', default='n3_k3_T2/seed_005')
    ap.add_argument('--shots', type=int, default=1000, help='largest budget per weight (curve)')
    ap.add_argument('--front-shots', type=int, default=10, help='budget per weight for the table')
    ap.add_argument('--p-list', type=int, nargs='+', default=[1, 2, 3, 4])
    args = ap.parse_args()

    inst, _ = pc.load(HERE / f'{args.instance}.json')
    prob = pa.Problem(inst, 1.0)
    d = pc.ifq.build_if_diagonal(inst, [1, 1, 1, 1])
    weights = pa.weight_grid(3)
    methods = list(dict.fromkeys(m for m, _ in SHOW))
    rows, fronts = pa.run_instance(args.instance, prob, methods, ['full', 'transfer'], weights,
                                   args.p_list, args.shots, args.front_shots)
    rows = [r for r in rows if (r['method'], r['mode']) in SHOW]
    fronts = {(f['method'], f['mode']): f for f in fronts if (f['method'], f['mode']) in SHOW}

    # exact front schedules, sorted by cost
    is_front = np.zeros(len(d.F), bool)
    keys = {tuple(np.round(y, 12)) for y in prob.front}
    for i in np.flatnonzero(prob.feasible):
        is_front[i] = tuple(np.round(prob.Y[i], 12)) in keys
    idx = sorted(np.flatnonzero(is_front), key=lambda i: d.terms[i, 0])
    cols = [f"{SHORT[m]}{' tr' if mo == 'transfer' else ''}" for m, mo in SHOW]
    head = ('| # | schedule P [MW] (t1 · t2) | C [€] | W [MW] | O | D [MW²] | ' + ' | '.join(cols) + ' |')
    lines = [f'Instance {args.instance}: {prob.feasible.sum()} feasible schedules, '
             f'{len(prob.front)} on the exact Pareto front (C, W, O, D); '
             f'found with {args.front_shots} shots per weight (10 weights), WS = exact weighted-sum optima.', '',
             head, '|' + '---|' * (6 + len(cols))]
    for j, i in enumerate(idx, 1):
        z = d.states[i]
        P = [[inst.outputs[a][z[t * inst.n + a]] for a in range(inst.n)] for t in range(inst.T)]
        sched = ' · '.join('/'.join(f'{v:g}' for v in pt) for pt in P)
        C, W, O, D = d.terms[i]
        marks = ['✓' if i in fronts[k]['schedules'] else '' for k in SHOW]
        lines.append(f'| {j} | {sched} | {C:,.0f} | {W:g} | {O:g} | {D:.3g} | ' + ' | '.join(marks) + ' |')
    found = [sum(i in fronts[k]['schedules'] for i in idx) for k in SHOW]
    lines.append('| | **front points found** | | | | | ' + ' | '.join(f'**{n}/{len(idx)}**' for n in found) + ' |')
    table = '\n'.join(lines)
    (HERE / 'pareto_example.md').write_text(table + '\n', encoding='utf-8')
    print(table)

    fig, a1 = plt.subplots(figsize=(7, 4.5))
    for m, mo in SHOW:
        rr = [r for r in rows if r['method'] == m and r['mode'] == mo]
        if m == 'Exact (weighted sum)':
            a1.axhline(rr[0]['HV_ratio'], color='k', lw=1, label='exact weighted-sum optima')
            continue
        a1.plot([r['shots'] for r in rr], [r['HV_ratio'] for r in rr], color=COL[m],
                ls='--' if mo == 'transfer' else '-', marker='o', ms=3,
                label=m + (' (transfer)' if mo == 'transfer' else ''))
    a1.axvline(args.front_shots, color='0.8', lw=1, zorder=0)
    a1.set_xscale('log'); a1.set_xlabel('measurements per weight (10 weights)')
    a1.set_ylabel('hypervolume ratio'); a1.set_title('Quality of the found front'); a1.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(HERE / 'pareto_example_hv.png', dpi=150)

    fig, a2 = plt.subplots(figsize=(9, 4.5))

    # which front schedule (columns, sorted by cost) each method measured
    labels = [f"{SHORT[m]}{' (transfer)' if mo == 'transfer' else ''}" for m, mo in SHOW]
    for y, k in enumerate(SHOW):
        hit = [j for j, i in enumerate(idx, 1) if i in fronts[k]['schedules']]
        a2.scatter(range(1, len(idx) + 1), [y] * len(idx), s=40, facecolors='none', edgecolors='0.8')
        a2.scatter(hit, [y] * len(hit), s=40, color=COL[k[0]], marker='s' if k[1] == 'transfer' else 'o')
        a2.text(len(idx) + 0.8, y, f'{len(hit)}/{len(idx)}', va='center', fontsize=8)
    a2.set_yticks(range(len(SHOW)), labels); a2.invert_yaxis()
    a2.set_xticks([1] + list(range(5, len(idx) + 1, 5)) + ([len(idx)] if len(idx) % 5 else []))
    a2.set_xlim(0.3, len(idx) + 2.2)
    a2.set_xlabel('front schedule (sorted by production cost, 1 = cheapest)')
    a2.set_title(f'Front schedules found with {args.front_shots} shots per weight')
    plt.tight_layout()
    plt.savefig(HERE / 'pareto_example_found.png', dpi=150)
    print('written pareto_example_hv.png, pareto_example_found.png, pareto_example.md')


if __name__ == '__main__':
    main()
