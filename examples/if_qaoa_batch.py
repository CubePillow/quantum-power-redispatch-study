"""Run IF-QAOA on many instances and summarise the results (benchmark).

Two steps:

1) make   build SimBench instances for a range of seeds and save each as
          JSON (instance + metadata), so that every later run uses exactly
          the same, versioned inputs:

    python if_qaoa_batch.py make --seeds 1-30 --gens 2 --states 3 --T 2 \
        --out instances/simbench_g2_k3_T2

2) run    run every configuration (ansatz x norm x weight case) on every
          instance file; one JSON line per (instance, configuration) in the
          output file. Runs are resumable: lines already present are skipped.

    python if_qaoa_batch.py run instances/simbench_g2_k3_T2/*.json \
        --ansatz onehot --norm none rank --p 3 --jobs 4 \
        --out ../docs/results/if_qaoa/B1.jsonl

   --backend cupy runs the simulator on a CUDA GPU (one process per GPU is
   sensible: --jobs 1); --backend numpy with --jobs J runs J CPU processes,
   each single-threaded (BLAS threads per process are set to 1, because
   several multithreaded processes slow each other down).

3) summary  aggregate one or more JSONL files: per configuration and depth
          median / mean / IQR of P(feasible), P(optimum), ratio, the share
          of instances whose best sample is the optimum, the gain
          P(optimum) / P(optimum at p=0) (p = 0 is the uniform start state,
          i.e. random guessing in the one-hot space), and runtime.

    python if_qaoa_batch.py summary ../docs/results/if_qaoa/B1.jsonl
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

if __package__:
    from .redispatch_instance import RedispatchInstance
else:
    from redispatch_instance import RedispatchInstance

# weight cases of legacy/instances/small.json (C, W, O, D)
DEFAULT_CASES = {'Cost priority': [1, 0, 0, 100],
                 'Overload priority': [1, 0, 100, 100],
                 'Switching priority': [1, 10, 100, 100]}


def parse_seeds(text):
    seeds = []
    for part in text.split(','):
        a, _, b = part.partition('-')
        seeds += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return seeds


# --------------------------------------------------------------------------
def cmd_make(args):
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in parse_seeds(args.seeds):
        path = args.out / f'seed{seed}.json'
        if path.exists():
            print('exists, skipped:', path)
            continue
        t0 = time.perf_counter()
        inst, meta = RedispatchInstance.from_simbench(
            seed=seed, time_steps=[8 * t for t in range(args.T)],
            gens=args.gens, states=args.states)
        meta['command'] = ' '.join(sys.argv)
        path.write_text(json.dumps({'instance': asdict(inst), 'metadata': meta,
                                    'weights': DEFAULT_CASES}, indent=2))
        print(f'{path}  ({time.perf_counter() - t0:.1f} s)')


# --------------------------------------------------------------------------
def _run_one(task):
    """Worker: one (instance file, configuration). Imports here so that the
    BLAS thread limit set in the parent is active before numpy loads."""
    if __package__:
        from .if_qaoa import array_module, run_case
    else:
        from if_qaoa import array_module, run_case
    path, cfg = task
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    inst = RedispatchInstance(**data['instance'])
    t0 = time.perf_counter()
    case = run_case(inst, cfg['weights'], ansatz=cfg['ansatz'], hard_lines=cfg['hard_lines'],
                    norm=cfg['norm'], p=cfg['p'], restarts=cfg['restarts'],
                    shots=cfg['shots'], rng=np.random.default_rng(cfg['seed']),
                    xp=array_module(cfg['backend']), verbose=False, name=cfg['case'],
                    objective=cfg.get('objective', 'energy'), alpha=cfg.get('alpha', 0.1))
    case.update(instance_file=str(path), instance_seed=data.get('metadata', {}).get('seed'),
                n=inst.n, k=inst.k, T=inst.T, n_qubits=inst.n * inst.k * inst.T,
                config=cfg, runtime_s=time.perf_counter() - t0)
    return case


def row_key(path, cfg):
    key = [str(path), cfg['case'], cfg['ansatz'], cfg['norm'],
           cfg['hard_lines'], cfg['weights'], cfg['p']]
    if cfg.get('objective', 'energy') != 'energy':   # older files have no objective
        key += [cfg['objective'], cfg['alpha']]
    return json.dumps(key)


def cmd_run(args):
    cases = DEFAULT_CASES if args.weights is None else {'Custom weights': args.weights}
    if args.cases:
        cases = {c: cases[c] for c in args.cases}
    tasks = []
    for path in args.instances:
        for ansatz in args.ansatz:
            for norm in args.norm:
                for objective in args.objective:
                    for case, w in cases.items():
                        cfg = dict(case=case, weights=list(w), ansatz=ansatz, norm=norm,
                                   objective=objective, alpha=args.alpha,
                                   hard_lines=args.hard_lines, p=args.p,
                                   restarts=args.restarts, shots=args.shots, seed=args.seed,
                                   backend=args.backend)
                        tasks.append((str(path), cfg))
    done = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            r = json.loads(line)
            done.add(row_key(r['instance_file'], r['config']))
    todo = [t for t in tasks if row_key(*t) not in done]
    print(f'{len(tasks)} runs, {len(tasks) - len(todo)} already in {args.out}, '
          f'{len(todo)} to do; backend={args.backend}, jobs={args.jobs}')
    header = dict(command=' '.join(sys.argv), python=platform.python_version(),
                  numpy=np.__version__)
    t0 = time.perf_counter()
    with args.out.open('a', encoding='utf-8') as stream:
        def write(case):
            case['run_info'] = header
            stream.write(json.dumps(case) + '\n')
            stream.flush()
            last = case['results'][-1]
            print(f'[{time.perf_counter() - t0:7.1f} s] {Path(case["instance_file"]).name:12s} '
                  f'{case["config"]["ansatz"]:6s} {case["config"]["norm"]:6s} '
                  f'{case["config"].get("objective", "energy"):6s} '
                  f'{case["name"]:18s} p={last["p"]} P(feas)={last["P_feasible"]:.3f} '
                  f'P(opt)={last["P_optimum"]:.4f} ({case["runtime_s"]:.1f} s)', flush=True)
        if args.jobs == 1:
            for t in todo:
                write(_run_one(t))
        else:
            with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context('spawn')) as pool:
                for fut in as_completed([pool.submit(_run_one, t) for t in todo]):
                    write(fut.result())
    if args.summary:
        summarise([args.out])


# --------------------------------------------------------------------------
def summarise(paths, out_csv=None):
    rows = [json.loads(line) for p in paths for line in Path(p).read_text().splitlines()]
    groups = {}
    for r in rows:
        c = r['config']
        obj = c.get('objective', 'energy')
        obj = f'cvar{c["alpha"]:g}' if obj == 'cvar' else obj
        key = (f'n{r["n"]}k{r["k"]}T{r["T"]}', c['ansatz'], c['norm'], obj,
               'hard' if c['hard_lines'] else 'soft', r['name'])
        groups.setdefault(key, []).append(r)
    table = []
    for key, rs in sorted(groups.items()):
        depths = sorted({res['p'] for r in rs for res in r['results']})
        for p in depths:
            res = [next(x for x in r['results'] if x['p'] == p) for r in rs]
            p0 = [r['results'][0]['P_optimum'] for r in rs]
            pf = np.array([x['P_feasible'] for x in res])
            po = np.array([x['P_optimum'] for x in res])
            ratio = np.array([x['ratio'] for x in res])
            hit = np.array([x['best_sample_rank'] == 1 for x in res])
            gain = po / np.array(p0)
            table.append(dict(
                instances=key[0], ansatz=key[1], norm=key[2], objective=key[3],
                lines=key[4], case=key[5],
                p=p, n_instances=len(rs),
                P_feasible_median=float(np.median(pf)), P_feasible_mean=float(pf.mean()),
                P_optimum_median=float(np.median(po)), P_optimum_mean=float(po.mean()),
                P_optimum_q25=float(np.quantile(po, .25)), P_optimum_q75=float(np.quantile(po, .75)),
                gain_vs_uniform_median=float(np.median(gain)),
                ratio_median=float(np.median(ratio)),
                best_sample_is_optimum=float(hit.mean()),
                runtime_s_median=float(np.median([r['runtime_s'] for r in rs]))))
    cols = ['instances', 'ansatz', 'norm', 'objective', 'lines', 'case', 'p', 'n_instances',
            'P_feasible_median', 'P_optimum_median', 'P_optimum_q25', 'P_optimum_q75',
            'gain_vs_uniform_median', 'ratio_median', 'best_sample_is_optimum',
            'runtime_s_median']
    print('\n' + ' | '.join(cols))
    for t in table:
        if t['p'] in (0, max(x['p'] for x in table)):
            print(' | '.join(f'{t[c]:.4g}' if isinstance(t[c], float) else str(t[c])
                             for c in cols))
    if out_csv:
        import csv
        with open(out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        print('\nSaved:', out_csv)
    return table


def cmd_summary(args):
    summarise(args.files, args.csv)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    mk = sub.add_parser('make', help='build SimBench instance files')
    mk.add_argument('--seeds', required=True, help='e.g. 1-30 or 1,4,7')
    mk.add_argument('--gens', type=int, default=2)
    mk.add_argument('--states', type=int, default=3)
    mk.add_argument('--T', type=int, default=2)
    mk.add_argument('--out', type=Path, required=True)
    mk.set_defaults(func=cmd_make)

    rn = sub.add_parser('run', help='run IF-QAOA on instance files')
    rn.add_argument('instances', nargs='+', type=Path)
    rn.add_argument('--ansatz', nargs='+', choices=['onehot', 'x'], default=['onehot'])
    rn.add_argument('--norm', nargs='+', choices=['none', 'terms', 'rank', 'log0', 'logmin'],
                    default=['none'])
    rn.add_argument('--objective', nargs='+', choices=['energy', 'cvar'], default=['energy'])
    rn.add_argument('--alpha', type=float, default=0.1, help='CVaR fraction')
    rn.add_argument('--weights', type=float, nargs=4, metavar=('C', 'W', 'O', 'D'),
                    help='one custom weight vector instead of the three default cases')
    rn.add_argument('--cases', nargs='+', choices=list(DEFAULT_CASES),
                    help='subset of the default weight cases')
    rn.add_argument('--hard-lines', action='store_true')
    rn.add_argument('--p', type=int, default=3)
    rn.add_argument('--restarts', type=int, default=5)
    rn.add_argument('--shots', type=int, default=1000)
    rn.add_argument('--seed', type=int, default=0, help='RNG seed of every run')
    rn.add_argument('--backend', choices=['numpy', 'cupy'], default='numpy')
    rn.add_argument('--jobs', type=int, default=1, help='parallel processes')
    rn.add_argument('--out', type=Path, required=True, help='JSONL file (appended)')
    rn.add_argument('--summary', action='store_true', help='print the summary at the end')
    rn.set_defaults(func=cmd_run)

    sm = sub.add_parser('summary', help='aggregate JSONL result files')
    sm.add_argument('files', nargs='+', type=Path)
    sm.add_argument('--csv', type=Path, help='write the full table as CSV')
    sm.set_defaults(func=cmd_summary)

    args = ap.parse_args()
    if getattr(args, 'jobs', 1) > 1:
        for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            os.environ[var] = '1'
    args.func(args)


if __name__ == '__main__':
    main()
