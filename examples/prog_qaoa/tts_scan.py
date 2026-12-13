"""Time-to-solution scan over problem sizes (as Fig. 5 of the IF-QAOA paper).

For every instance:
  1 either given with --instances (JSON files or folders of them, e.g. the
    team's benchmark folders written by make_benchmarks.py on branch
    compare-diff-qaoa), or built from SimBench for every size n x T (k
    states per generator) and seed and cached in
    examples/prog_qaoa/instances/n<n>_k<k>_T<T>/seed_<seed>.json (same
    format; the line limits M built here differ slightly from that
    branch's n2_k3_T2 files, so use --instances for a joint comparison),
  2 both Prog-QAOA variants (x, grover) are optimized for every depth in
    --p (warm start from the previous depth, see prog_qaoa.optimize),
  3 one JSON line per (instance, variant, p) is appended to --out with
    P(opt), circuit depth L(p) and TTS = L(p) * log(0.01)/log(1 - P(opt)).
    p = 0 is the random baseline (sampling the initial state).

Runs are resumable: (instance, variant, weights) already in --out are
skipped. --recount only recounts L(p) and TTS of the rows in --out (no
optimization; P(opt) stays), e.g. after a change of the depth counting;
the previous depth is kept as depth_previous. Plot with plot_tts.py.

Usage (from examples/prog_qaoa/):
  python tts_scan.py --sizes 2x2 2x3 2x4 --seeds 1-10 --p 1 2 3 4 6 8 --jobs 8
  python tts_scan.py --sizes 3x2 --states 3 --seeds 1-10
  python tts_scan.py --sizes 2x2 --states 5 --seeds 1-10 --weights 1 1 100 100
  python tts_scan.py --instances ../benchmarks/n3_k3_T2 ../benchmarks/n2_k5_T2
  python tts_scan.py --recount
  python plot_tts.py
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')   # one thread per worker process

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / 'package'))

import numpy as np  # noqa: E402

from encoding import Layout, exact_objective  # noqa: E402
from programs import RedispatchPrograms  # noqa: E402
from cuaoa_backend import make_simulator  # noqa: E402
from prog_qaoa import metrics, optimize, shots_to_solution, time_to_solution  # noqa: E402

BENCH = HERE / 'instances'
OUT = HERE.parents[1] / 'docs' / 'results' / 'prog_qaoa' / 'tts_scan.jsonl'
WEIGHTS = [1, 0, 100, 100]      # default C, W, O, D
ROOT = HERE.parents[1]


def parse_size(text):
    n, T = (int(v) for v in text.lower().split('x'))
    return n, T


def parse_seeds(items):
    seeds = []
    for item in items:
        if '-' in item:
            a, b = (int(v) for v in item.split('-'))
            seeds += list(range(a, b + 1))
        else:
            seeds.append(int(item))
    return seeds


def instance_path(n, k, T, seed):
    return BENCH / f'n{n}_k{k}_T{T}' / f'seed_{seed:03d}.json'


def build_instance(args):
    """Cached SimBench instance (JSON as make_benchmarks.py writes it)."""
    n, k, T, seed, grid = args
    path = instance_path(n, k, T, seed)
    if not path.exists():
        from redispatch_instance import RedispatchInstance
        inst, meta = RedispatchInstance.from_simbench(
            seed=seed, time_steps=[8 * t for t in range(T)],
            grid=grid, gens=n, states=k)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {'instance': asdict(inst), 'metadata': meta,
                'weights': {'Illustrative fixed weights': list(WEIGHTS)}}
        path.write_text(json.dumps(data, indent=2), encoding='utf-8')
        print(f'  built {path.relative_to(ROOT)}', flush=True)
    return path


def instance_files(items):
    """JSON files from --instances (files or folders of seed_*.json)."""
    files = []
    for item in items:
        item = Path(item)
        files += sorted(item.glob('*.json')) if item.is_dir() else [item]
    return [f for f in files if f.name != 'index.json']


def describe(path):
    """(n, k, T, seed) of an instance file; seed from the file name."""
    from redispatch_instance import RedispatchInstance
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    inst = RedispatchInstance(**data['instance'])
    match = re.search(r'(\d+)', Path(path).stem)
    seed = int(match.group(1)) if match else 0
    return inst.n, inst.k, inst.T, seed


def source_of(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def run_task(task):
    """All depths of one (instance, variant); returns JSON records."""
    path, n, k, T, seed, variant, ps, starts, maxiter, backend, device, weights = task
    from redispatch_instance import RedispatchInstance
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    inst = RedispatchInstance(**data['instance'])
    layout = Layout(inst.T, inst.n, inst.k)
    feasible, objective, _ = exact_objective(inst, layout, weights)
    best = np.nanmin(objective[feasible])
    n_opt = int(np.sum(feasible & (objective <= best + 1e-9 * max(1.0, abs(best)))))
    programs = RedispatchPrograms(inst, weights, variant)
    backend = backend if variant == 'x' else 'numpy'     # CUAOA has no Grover mixer
    sim = make_simulator(programs, backend, device)
    from resources import prog_depth_model
    depth = prog_depth_model(programs)
    base = {'size': f'{n}x{T}', 'family': f'n{n}_k{k}_T{T}', 'n': n, 'k': k, 'T': T,
            'seed': seed, 'source': source_of(path), 'N_data': layout.n_data,
            'N_onehot': n * k * T, 'n_schedules': k ** (n * T),
            'variant': variant, 'weights': list(weights),
            'n_feasible': int(feasible.sum()), 'n_opt': n_opt, 'backend': backend}
    t0 = time.time()
    m = metrics(sim.psi0, feasible, objective, shots=1, seed=0)
    records = [{**base, 'p': 0, 'P_opt': m['P_opt'], 'P_feasible': m['P_feasible'],
                'approx_ratio': m['approx_ratio'], 'depth': depth(0),
                'TTS': time_to_solution(m['P_opt'], depth(0)), 'evaluations': 0}]
    warm = None
    for p in ps:
        params, _, evals = optimize(sim, p, starts, maxiter, seed, warm)
        warm = params
        m = metrics(sim.state(params), feasible, objective, shots=1, seed=0)
        records.append({**base, 'p': p, 'P_opt': m['P_opt'],
                        'P_feasible': m['P_feasible'], 'approx_ratio': m['approx_ratio'],
                        'depth': depth(p), 'TTS': time_to_solution(m['P_opt'], depth(p)),
                        'evaluations': evals, 'params': params.tolist()})
    if hasattr(sim, 'close'):
        sim.close()
    for r in records:
        r['seconds'] = round(time.time() - t0, 1)
        if not np.isfinite(r['TTS']):
            r['TTS'] = None
    return records


def recount_task(task):
    """New depth L(p) and TTS for the rows of one (instance, variant, weights)."""
    source, variant, weights, rows = task
    from redispatch_instance import RedispatchInstance
    from resources import prog_depth_model
    data = json.loads((ROOT / source).read_text(encoding='utf-8-sig'))
    programs = RedispatchPrograms(RedispatchInstance(**data['instance']), weights, variant)
    depth = prog_depth_model(programs)
    for r in rows:
        r.setdefault('depth_previous', r['depth'])
        r['depth'] = depth(r['p'])
        shots = shots_to_solution(r['P_opt'])
        r['TTS'] = r['depth'] * shots if np.isfinite(shots) else None
    return rows


def recount(path, jobs):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    groups = {}
    for r in rows:
        source = r.get('source') or source_of(instance_path(r['n'], r['k'], r['T'], r['seed']))
        key = (source, r['variant'], tuple(float(w) for w in r['weights']))
        groups.setdefault(key, []).append(r)
    tasks = [(s, v, list(w), rs) for (s, v, w), rs in groups.items()]
    print(f'recounting L(p) for {len(tasks)} (instance, variant, weights)...', flush=True)
    with Pool(jobs) as pool:
        done = pool.map(recount_task, tasks)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as stream:
        for rs in done:
            for r in rs:
                stream.write(json.dumps(r) + '\n')
    tmp.replace(path)
    print(f'rewrote {path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sizes', nargs='+', default=['2x2', '2x3', '2x4'],
                        help='problem sizes n x T (generators x time points, default: 2x2 2x3 2x4)')
    parser.add_argument('--states', type=int, default=3, help='states per generator k (default: 3)')
    parser.add_argument('--seeds', nargs='+', default=['1-10'],
                        help='SimBench seeds, e.g. 1-10 or 1 2 5 (default: 1-10)')
    parser.add_argument('--variants', nargs='+', choices=['x', 'grover'], default=['x', 'grover'])
    parser.add_argument('--p', type=int, nargs='+', default=[1, 2, 3, 4, 6, 8],
                        help='QAOA depths (default: 1 2 3 4 6 8)')
    parser.add_argument('--starts', type=int, default=3,
                        help='optimizer starts per depth, plus one warm start (default: 3)')
    parser.add_argument('--maxiter', type=int, default=300, help='COBYLA iterations per start (default: 300)')
    parser.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help='parallel processes (default: half the CPU cores)')
    parser.add_argument('--grid', default='1-EHV-mixed--0-sw', help='SimBench grid')
    parser.add_argument('--backend', choices=['numpy', 'cuaoa'], default='numpy',
                        help='cuaoa: variant x on the GPU (CUAOA fork, L-BFGS); grover stays on '
                             'the CPU. Use few --jobs, all processes share the GPU (default: numpy)')
    parser.add_argument('--device', type=int, default=0, help='CUDA device for --backend cuaoa')
    parser.add_argument('--weights', type=float, nargs=4, default=WEIGHTS, metavar=('C', 'W', 'O', 'D'),
                        help='objective weights (default: 1 0 100 100)')
    parser.add_argument('--instances', nargs='+', type=Path,
                        help='JSON instance files or folders (e.g. the team benchmarks); '
                             'replaces --sizes/--states/--seeds')
    parser.add_argument('--recount', action='store_true',
                        help='only recount depth L(p) and TTS of the rows in --out')
    parser.add_argument('--out', type=Path, default=OUT, help=f'JSON lines (default: {OUT.relative_to(HERE.parents[1])})')
    args = parser.parse_args()

    if args.recount:
        recount(args.out, args.jobs)
        return
    weights = [float(w) for w in args.weights]
    done = set()
    if args.out.exists():
        for line in args.out.read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            source = r.get('source') or source_of(instance_path(r['n'], r['k'], r['T'], r['seed']))
            done.add((source, r['variant'], tuple(float(w) for w in r['weights'])))
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.instances:
        paths = instance_files(args.instances)
    else:
        jobs = [(n, args.states, T, seed, args.grid)
                for n, T in (parse_size(s) for s in args.sizes)
                for seed in parse_seeds(args.seeds)]
        missing = [j for j in jobs if not instance_path(*j[:4]).exists()]
        if missing:
            print(f'building {len(missing)} SimBench instances...', flush=True)
            with Pool(min(args.jobs, 4)) as pool:
                pool.map(build_instance, missing)
        paths = [instance_path(*j[:4]) for j in jobs]
    tasks = []
    for path in paths:
        n, k, T, seed = describe(path)
        for variant in args.variants:
            if (source_of(path), variant, tuple(weights)) not in done:
                tasks.append((str(path), n, k, T, seed, variant, args.p, args.starts,
                              args.maxiter, args.backend, args.device, weights))
    print(f'{len(paths)} instances, {len(tasks)} tasks ({len(done)} already in {args.out.name}), '
          f'weights {weights}, {args.jobs} processes', flush=True)
    with Pool(args.jobs) as pool:
        for records in pool.imap_unordered(run_task, tasks):
            with args.out.open('a', encoding='utf-8') as stream:
                for r in records:
                    stream.write(json.dumps(r) + '\n')
            r = records[-1]
            best = min((x for x in records if x['p'] > 0 and x['TTS']),
                       key=lambda x: x['TTS'], default=None)
            print(f"  {r['family']} seed {r['seed']:3d} {r['variant']:6} "
                  f"TTS*={best['TTS'] if best else float('inf'):.3g} "
                  f"(random {records[0]['TTS'] or float('inf'):.3g}) {r['seconds']} s", flush=True)


if __name__ == '__main__':
    main()
