"""Time to solution of the parallel circuit, from the existing TTS scan.

The parallel phase operator applies the same diagonal as the sequential
one, so the QAOA state, P(opt) and the optimized angles do not change;
only the circuit depth L(p) does. This script reads the scan of
examples/prog_qaoa/tts_scan.py, recounts L(p) per instance and variant
for
  sequential  circuits.py, depth without GlobalPhase barriers
  slice       parallel_circuits.py, one accumulator per time step
  program     parallel_circuits.py, one accumulator per O/D program
(see parallel_resources.count_gates) and writes one JSON line per
(instance, variant, p) with depth and TTS for every circuit.

Usage (from examples/prog_qaoa_parallel/):
  python tts_parallel.py --jobs 12
  python plot_parallel.py
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from collections import defaultdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'prog_qaoa'))
sys.path.insert(0, str(HERE.parent))

from parallel_resources import ancillas, depth_model  # noqa: E402
from prog_qaoa import shots_to_solution  # noqa: E402
from programs import RedispatchPrograms  # noqa: E402

SCAN = ROOT / 'docs' / 'results' / 'prog_qaoa' / 'tts_scan.jsonl'
OUT = ROOT / 'docs' / 'results' / 'prog_qaoa_parallel' / 'tts_parallel.jsonl'
MODES = ('sequential', 'slice', 'program')


def source_of(r):
    return r.get('source') or f"examples/prog_qaoa/instances/n{r['n']}_k{r['k']}_T{r['T']}/seed_{r['seed']:03d}.json"


def run(task):
    source, variant, weights, rows = task
    from redispatch_instance import RedispatchInstance
    data = json.loads((ROOT / source).read_text(encoding='utf-8-sig'))
    inst = RedispatchInstance(**data['instance'])
    pr = RedispatchPrograms(inst, weights, variant)
    models = {m: depth_model(pr, m) for m in MODES}
    anc = {m: ancillas(pr, m) for m in MODES}
    out = []
    for r in rows:
        rec = {k: r[k] for k in ('family', 'n', 'k', 'T', 'seed', 'N_data', 'variant',
                                 'weights', 'p', 'P_opt', 'n_feasible') if k in r}
        rec['family'] = r.get('family') or f"n{r['n']}_k{r['k']}_T{r['T']}"
        rec['source'] = source
        rec['depth_old'] = r['depth']          # qml.specs incl. GlobalPhase barriers
        shots = shots_to_solution(r['P_opt'])
        for m in MODES:
            d = models[m](r['p'])
            rec[f'depth_{m}'] = d
            rec[f'TTS_{m}'] = d * shots if shots != float('inf') else None
            rec[f'ancillas_{m}'] = anc[m]
        out.append(rec)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scan', type=Path, default=SCAN, help='JSON lines of tts_scan.py')
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    groups = defaultdict(list)
    for line in args.scan.read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        groups[(source_of(r), r['variant'], tuple(float(w) for w in r['weights']))].append(r)
    done = set()
    if args.out.exists():
        for line in args.out.read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            done.add((r['source'], r['variant'], tuple(float(w) for w in r['weights'])))
    tasks = [(s, v, list(w), rows) for (s, v, w), rows in groups.items() if (s, v, w) not in done]
    print(f'{len(tasks)} (instance, variant) to count, {len(done)} done', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with Pool(args.jobs) as pool:
        for records in pool.imap_unordered(run, tasks):
            with args.out.open('a', encoding='utf-8') as stream:
                for rec in records:
                    stream.write(json.dumps(rec) + '\n')
            r = records[0]
            print(f"  {r['family']} seed {r['seed']:3d} {r['variant']:6} L(1): "
                  + ', '.join(f"{m} {next(x for x in records if x['p'] == 1)[f'depth_{m}']}"
                              for m in MODES), flush=True)


if __name__ == '__main__':
    main()
