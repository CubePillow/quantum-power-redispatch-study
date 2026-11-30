"""Generate small SimBench benchmark instances (one JSON per seed).

Each file has the same format as `qubo_adapter.py --simbench --output`,
so every solver reads it directly:

  python qubo_adapter.py benchmarks/n2_k3_T2/seed_001.json --solver all
  python if_qaoa.py      benchmarks/n2_k3_T2/seed_001.json
"""
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from redispatch_instance import RedispatchInstance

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
    parser.add_argument('--out', type=Path, help='folder (default: benchmarks/n<gens>_k<states>_T<T>)')
    args = parser.parse_args()
    out = args.out or HERE / 'benchmarks' / f'n{args.gens}_k{args.states}_T{args.T}'
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in range(args.first_seed, args.first_seed + args.count):
        path = out / f'seed_{seed:03d}.json'
        inst, meta = RedispatchInstance.from_simbench(
            seed=seed, time_steps=[8 * t for t in range(args.T)],
            grid=args.grid, gens=args.gens, states=args.states)
        data = {'instance': asdict(inst), 'metadata': meta,
                'weights': {'Illustrative fixed weights': [1, 0, 100, 100]}}
        path.write_text(json.dumps(data, indent=2), encoding='utf-8')
        rows.append({'file': path.name, 'seed': seed,
                     'qubits': inst.n * inst.k * inst.T, 'lines': inst.L,
                     'generators': ' '.join(g['name'] for g in meta['generators']),
                     'line_ids': ' '.join(map(str, meta['line_ids']))})
        print(f'{path.name}: {rows[-1]["generators"]} | lines {rows[-1]["line_ids"]}', flush=True)

    with (out / 'index.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    unique = len({(r['generators'], r['line_ids']) for r in rows})
    print(f'{len(rows)} instances in {out} ({unique} different generator/line sets)')


if __name__ == '__main__':
    main()
