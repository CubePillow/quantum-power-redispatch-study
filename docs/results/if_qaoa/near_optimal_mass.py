"""Analysis A1: how the QAOA probability is distributed over the best schedules.

Recomputes the final QAOA states from the optimal angles stored in
E1_small_onehot.json and prints, for p = 0, 3, 5, the probability of the
six best feasible schedules and the total probability on the cluster of
near-optimal schedules (normalised cost h < -0.99).

Run from the repository root:
    python docs/results/if_qaoa/near_optimal_mass.py > docs/results/if_qaoa/A1_near_optimal_mass.log
"""
import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / 'examples'))
from if_qaoa import QAOASim, build_if_diagonal, ring_xy_generator  # noqa: E402
from redispatch_instance import RedispatchInstance  # noqa: E402

res = json.loads((Path(__file__).parent / 'E1_small_onehot.json').read_text())
inst = RedispatchInstance(**res['instance'])
for case in res['cases']:
    d = build_if_diagonal(inst, case['weights'])
    sim = QAOASim(d.h, inst.k, inst.n * inst.T, ring_xy_generator(inst.k))
    order = np.argsort(np.where(d.feasible, d.F, np.inf))[:6]
    near = d.feasible & (d.h < -0.99)
    print(f"{case['name']}; weights (C,W,O,D)={case['weights']}; "
          f"{int(near.sum())} schedules with h < -0.99")
    for r in case['results']:
        if r['p'] not in (0, 3, 5):
            continue
        angles = np.array(r.get('gammas', []) + r.get('betas', []))
        prob = np.abs(sim.state(angles)) ** 2
        print(f"  p={r['p']}: P(h < -0.99) = {prob[near].sum():.3f}")
        for i in order:
            print(f"      {tuple(int(v) for v in d.states[i])}  F={d.F[i]:<8g} "
                  f"h={d.h[i]:.5f}  P={prob[i]:.3f}")
