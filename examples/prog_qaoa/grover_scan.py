"""TTS scan of the Grover variant with the subspace simulator (subspace.py).

Local CPU, no GPU: the Grover state lives on the F feasible schedules, so
even 24 data qubits are only F <= 10^5 amplitudes. For every instance
(--instances: JSON files or folders) and depth in --p the angles are
optimized (prog_qaoa.optimize: linear ramp + random starts + warm start
from the previous depth; L-BFGS-B with the exact adjoint gradient, or
COBYLA as tts_scan.py). One JSON line per (instance, p) in the format of
tts_scan.py / gpu_scan.py, with backend 'subspace', host, CPU and run
times. Resumable. Afterwards depth L(p) and TTS are recounted with
tts_scan.recount (sequential circuit); parallel depths:
prog_qaoa_parallel/tts_parallel.py --scan <out>.

Usage (from examples/prog_qaoa/):
  python grover_scan.py --instances instances/benchmarks/n* instances/n3_k3_T4 --jobs 8
  python grover_scan.py --instances instances/benchmarks/n3_k3_T2 --method COBYLA --out /tmp/check.jsonl
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from gpu_scan import cpu_model, now  # noqa: E402
from prog_qaoa import optimize  # noqa: E402
from subspace import GroverSubspace  # noqa: E402
from tts_scan import describe, instance_files, recount, source_of  # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / 'docs' / 'results' / 'prog_qaoa' / 'grover_subspace.jsonl'
WEIGHTS = [1.0, 0.0, 100.0, 100.0]


def run_task(task):
    path, ps, starts, maxiter, method, weights = task
    from redispatch_instance import RedispatchInstance
    n, k, T, seed = describe(path)
    inst = RedispatchInstance(**json.loads(Path(path).read_text(encoding='utf-8-sig'))['instance'])
    t0 = time.time()
    sim = GroverSubspace(inst, weights, method=method)
    setup = round(time.time() - t0, 2)
    base = {'size': f'{n}x{T}', 'family': f'n{n}_k{k}_T{T}', 'n': n, 'k': k, 'T': T,
            'seed': seed, 'source': source_of(path), 'N_data': sim.N, 'N_onehot': n * k * T,
            'n_schedules': k ** (n * T), 'variant': 'grover', 'weights': list(weights),
            'n_feasible': sim.F, 'n_opt': int(sim.optimal.sum()), 'backend': 'subspace',
            'host': socket.gethostname().split('.')[0], 'cpu': cpu_model(), 'started': now(),
            'starts': starts, 'maxiter': maxiter,
            'optimizer': 'L-BFGS-B (adjoint gradient)' if method == 'L-BFGS-B' else method,
            'setup_seconds': setup}
    records = [{**base, 'p': 0, **sim.metrics(sim.psi0), 'depth': None, 'TTS': None,
                'evaluations': 0, 'seconds_p': 0.0}]
    warm = None
    for p in ps:
        tp = time.time()
        params, _, evals = optimize(sim, p, starts, maxiter, 0, warm)
        warm = params
        records.append({**base, 'p': p, **sim.metrics(sim.state(params)), 'depth': None,
                        'TTS': None, 'evaluations': evals, 'params': params.tolist(),
                        'seconds_p': round(time.time() - tp, 2)})
    for r in records:
        r['seconds'] = round(time.time() - t0, 2)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--instances', nargs='+', type=Path, required=True,
                        help='JSON instance files or folders of seed_*.json')
    parser.add_argument('--p', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    parser.add_argument('--starts', type=int, default=5,
                        help='optimizer starts per depth, plus one warm start (default: 5)')
    parser.add_argument('--maxiter', type=int, default=300)
    parser.add_argument('--method', choices=['L-BFGS-B', 'COBYLA'], default='L-BFGS-B')
    parser.add_argument('--weights', type=float, nargs=4, default=WEIGHTS, metavar=('C', 'W', 'O', 'D'))
    parser.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--no-recount', action='store_true', help='skip depth L(p) and TTS')
    args = parser.parse_args()
    weights = [float(w) for w in args.weights]
    done = set()
    if args.out.exists():
        done = {(r['source'], tuple(r['weights'])) for r in
                map(json.loads, args.out.read_text(encoding='utf-8').splitlines())}
    paths = instance_files(args.instances)
    tasks = [(str(p), args.p, args.starts, args.maxiter, args.method, weights) for p in paths
             if (source_of(p), tuple(weights)) not in done]
    print(f'{len(paths)} instances, {len(tasks)} to run ({len(done)} done), {args.method}, '
          f'{args.jobs} processes', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with Pool(args.jobs) as pool:
        for records in pool.imap_unordered(run_task, tasks):
            with args.out.open('a', encoding='utf-8') as stream:
                for r in records:
                    stream.write(json.dumps(r) + '\n')
            r = records[-1]
            print(f"  {r['family']} seed {r['seed']:3d}: F = {r['n_feasible']}, P_opt "
                  + ' '.join(f"{x['P_opt']:.4f}" for x in records) + f"  {r['seconds']} s", flush=True)
    if not args.no_recount:
        recount(args.out, args.jobs)
        rows = [json.loads(s) for s in args.out.read_text(encoding='utf-8').splitlines()]
        with args.out.open('w', encoding='utf-8') as stream:
            for r in rows:
                if r.get('depth_previous') in (None, r.get('depth')):
                    r.pop('depth_previous', None)
                stream.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
