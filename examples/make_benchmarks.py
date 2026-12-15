"""Generate small SimBench benchmark instances (one JSON per seed).

Every seed draws its own start time in the 48 h profile (and with it the load
situation, the line and its generators); a draw whose optimisation problem
repeats an earlier one (same feasible schedules, objective values within 2 %
after scaling to [0, 1]) is drawn again.

Each file has the same format as `qubo_adapter.py --simbench --output`,
so every solver reads it directly:

  python qubo_adapter.py benchmarks/n2_k3_T2/seed_001.json --solver all
  python if_qaoa.py      benchmarks/n2_k3_T2/seed_001.json
"""
import argparse
import csv
import itertools
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np

from redispatch_instance import RedispatchInstance

WEIGHTS = [1, 0, 100, 100]


def landscape(inst):
    """Feasible schedules and their objective, scaled to [0, 1]."""
    feasible, energy = [], []
    for s in itertools.product(range(inst.k), repeat=inst.n * inst.T):
        if inst.is_feasible(list(s)):
            feasible.append(s)
            energy.append(sum(w * v for w, v in zip(WEIGHTS, inst.evaluate(list(s)))))
    e = np.asarray(energy, float)
    return feasible, (e - e.min()) / (np.ptp(e) or 1)


def same_problem(a, b, tol=0.02):
    return a[0] == b[0] and np.abs(a[1] - b[1]).max() < tol

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--count', type=int, default=50, help='number of instances (default: 50)')
    parser.add_argument('--first-seed', type=int, default=1, help='seeds first..first+count-1 (default: 1)')
    parser.add_argument('--gens', type=int, default=2, help='generators n (default: 2)')
    parser.add_argument('--states', type=int, default=3, help='states k (default: 3)')
    parser.add_argument('--T', type=int, default=2, help='time points, 2 h apart (default: 2)')
    parser.add_argument('--grid', default='1-EHV-mixed--0-sw', help='SimBench grid')
    parser.add_argument('--tries', type=int, default=100,
                        help='start times drawn per seed before giving up (default: 100)')
    parser.add_argument('--out', type=Path, help='folder (default: benchmarks/n<gens>_k<states>_T<T>)')
    args = parser.parse_args()
    out = args.out or HERE / 'benchmarks' / f'n{args.gens}_k{args.states}_T{args.T}'
    out.mkdir(parents=True, exist_ok=True)

    rows, seen = [], []
    steps = [8 * t for t in range(args.T)]
    for seed in range(args.first_seed, args.first_seed + args.count):
        path = out / f'seed_{seed:03d}.json'
        rng = random.Random(seed)
        for _ in range(args.tries):
            start = rng.randrange(0, 192 - steps[-1])     # 48 h profile, 15 min steps
            try:
                inst, meta = RedispatchInstance.from_simbench(
                    seed=seed, time_steps=steps, time_start=start,
                    grid=args.grid, gens=args.gens, states=args.states)
            except ValueError:                             # no switchable line at this time
                continue
            land = landscape(inst)
            if not any(same_problem(land, old) for old in seen):
                seen.append(land)
                break
        else:
            print(f'stop: no new problem in {args.tries} draws after {len(rows)} instances')
            break
        data ={'instance': asdict(inst), 'metadata': meta,
                'weights': {'Illustrative fixed weights': WEIGHTS}}
        path.write_text(json.dumps(data, indent=2), encoding='utf-8')
        rows.append({'file': path.name, 'seed': seed,
                     'qubits': inst.n * inst.k * inst.T, 'lines': inst.L,
                     'time_steps': ' '.join(map(str, meta['time_step_indices'])),
                     'generators': ' '.join(g['name'] for g in meta['generators']),
                     'line_ids': ' '.join(map(str, meta['line_ids']))})
        print(f'{path.name}: t {rows[-1]["time_steps"]} | {rows[-1]["generators"]} '
              f'| lines {rows[-1]["line_ids"]}', flush=True)

    with (out / 'index.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    unique = len({(r['generators'], r['line_ids']) for r in rows})
    print(f'{len(rows)} different instances in {out} ({unique} different generator/line sets)')


if __name__ == '__main__':
    main()
