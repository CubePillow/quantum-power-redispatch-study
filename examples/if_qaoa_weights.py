"""Tune the penalty weights lambda_O, lambda_D of IF-QAOA.

Question: can smaller penalty weights raise P(optimum) without changing
the problem? mu_C and mu_W define the actual objective and stay fixed;
lambda_O and lambda_D are penalty weights and are scaled by factors
a_O, a_D <= 1 (grid --factors-o, --factors-d):

    weights(a) = (mu_C, mu_W, a_O * lambda_O, a_D * lambda_D)

A grid point is *valid* on an instance if the set of optimal schedules is
the same as with the base weights (otherwise QAOA would solve a different
problem, cf. finding F9 in docs/if-qaoa.md). For every valid point the IF
diagonal is rebuilt and QAOA is optimised as in if_qaoa.py (run_case).

Selection protocol (no tuning on the evaluation data):
  - instances are split into train / test by file order (--train N)
  - for every weight case, the grid point with the highest median
    P(optimum) on the train instances is chosen among the points that are
    valid on *all* train instances
  - the chosen factors are evaluated on the test instances: validity rate
    (does the optimum stay the same?) and P(optimum) compared with the
    base weights (a_O = a_D = 1)

For each instance and weight the script also reports the exact interval of
lambda_D (other weights fixed) on which the optimum stays the same,
computed by brute force over all feasible schedules:
    G(s) + l*D(s) >= G(s*) + l*D(s*)  for all s  <=>  l in [l_lo, l_hi].

Oracle reference: lambda_D = (instance's own lower bound) * (1 + margin),
i.e. the smallest penalty that keeps that instance's optimum. It needs the
optimum of every instance, so it is an upper reference for what penalty
tuning can achieve, not a usable method.

Note: validity and P(optimum) need the optimum, i.e. brute force. This is a
study of what weight choice would help, not a method that scales.

Usage (from examples/):
    python if_qaoa_weights.py instances/simbench_g2_k3_T2/seed{1..30}.json \
        --train 15 --p 3 --jobs 4 --out ../docs/results/if_qaoa/W1.json
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

if __package__:
    from .if_qaoa import build_if_diagonal, optimum_mask
    from .redispatch_instance import RedispatchInstance
else:
    from if_qaoa import build_if_diagonal, optimum_mask
    from redispatch_instance import RedispatchInstance

DEFAULT_CASES = {'Cost priority': [1, 0, 0, 100],
                 'Overload priority': [1, 0, 100, 100],
                 'Switching priority': [1, 10, 100, 100]}


def load(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    return RedispatchInstance(**data['instance'])


def scaled(w, a_o, a_d):
    return [w[0], w[1], w[2] * a_o, w[3] * a_d]


def lambda_interval(d, w, term=3):
    """Exact interval of the weight of `term` (others fixed) on which the
    optimal set stays the same. Uses the raw terms of d (norm 'none')."""
    feas = d.feasible
    opt = np.flatnonzero(optimum_mask(d))
    s_star = opt[0]
    T = d.terms[feas]
    w = np.asarray(w, float)
    rest = T @ w - T[:, term] * w[term]          # G(s)
    g0 = d.terms[s_star] @ w - d.terms[s_star, term] * w[term]
    x0 = d.terms[s_star, term]
    dx = T[:, term] - x0
    dg = rest - g0
    opt_f = np.isin(np.flatnonzero(feas), opt)
    lo, hi = 0.0, np.inf
    # dg + l*dx >= 0 for all non-optimal s (strict to keep the same optimal set)
    up = (dx > 0) & ~opt_f
    dn = (dx < 0) & ~opt_f
    if up.any():
        lo = max(lo, float(np.max(-dg[up] / dx[up])))
    if dn.any():
        hi = min(hi, float(np.min(-dg[dn] / dx[dn])))
    return lo, hi


def classical_point(inst, w, base_opt):
    """Validity and h-scale diagnostics of one weight vector (no QAOA)."""
    d = build_if_diagonal(inst, w)
    opt = set(np.flatnonzero(optimum_mask(d)).tolist())
    hs = np.sort(d.h[d.feasible])
    gap = float(hs[np.searchsorted(hs, hs[0], side='right')] - hs[0]) \
        if (hs > hs[0]).any() else float('nan')
    return dict(valid=opt == base_opt, gap=gap,
                n_h_below_minus_099=int((d.feasible & (d.h < -0.99)).sum()))


def _qaoa_point(task):
    if __package__:
        from .if_qaoa import run_case
    else:
        from if_qaoa import run_case
    path, w, p, restarts, seed, norm = task
    case = run_case(load(path), w, p=p, restarts=restarts, shots=1,
                    rng=np.random.default_rng(seed), verbose=False, norm=norm)
    last = case['results'][-1]
    return dict(P_optimum=last['P_optimum'], P_feasible=last['P_feasible'],
                ratio=last['ratio'], P_optimum_p0=case['results'][0]['P_optimum'])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('instances', nargs='+', type=Path)
    ap.add_argument('--train', type=int, help='first N files = train (default: half)')
    ap.add_argument('--factors-o', type=float, nargs='+', default=[1, 0.1, 0.01])
    ap.add_argument('--factors-d', type=float, nargs='+',
                    default=[1, 0.1, 0.01, 1e-3, 1e-4, 1e-5])
    ap.add_argument('--cases', nargs='+', choices=list(DEFAULT_CASES),
                    default=list(DEFAULT_CASES))
    ap.add_argument('--p', type=int, default=3)
    ap.add_argument('--restarts', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--oracle-margin', type=float, default=0.1,
                    help='oracle lambda_D = lower bound * (1 + margin), per instance')
    ap.add_argument('--out', type=Path, required=True, help='JSON (no overwrite)')
    args = ap.parse_args()
    if args.out.exists():
        ap.error('Output already exists; choose a new path')
    files = [str(f) for f in args.instances]
    n_train = args.train if args.train is not None else len(files) // 2
    train, test = files[:n_train], files[n_train:]
    print(f'{len(files)} instances: {len(train)} train, {len(test)} test; '
          f'grid a_O={args.factors_o} a_D={args.factors_d}; p={args.p}')

    insts = {f: load(f) for f in files}
    out = dict(command=' '.join(sys.argv), python=platform.python_version(),
               numpy=np.__version__, train=train, test=test, cases=[])
    pool = ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context('spawn')) \
        if args.jobs > 1 else None
    pmap = (lambda fn, it: list(pool.map(fn, it))) if pool else (lambda fn, it: [fn(x) for x in it])
    t0 = time.perf_counter()

    for case in args.cases:
        w0 = DEFAULT_CASES[case]
        fo = [a for a in args.factors_o if w0[2] > 0 or a == 1]   # lambda_O = 0 stays 0
        grid = [(a_o, a_d) for a_o in fo for a_d in args.factors_d]
        print(f'\n=== {case}, base weights {w0}: {len(grid)} grid points ===')
        base_opt, intervals = {}, {}
        for f in files:
            d = build_if_diagonal(insts[f], w0)
            base_opt[f] = set(np.flatnonzero(optimum_mask(d)).tolist())
            intervals[f] = lambda_interval(d, w0, term=3)
        lo = np.array([intervals[f][0] for f in files])
        print(f'  lambda_D interval keeping the optimum (base lambda_D={w0[3]}): '
              f'lower bound median {np.median(lo):.3g}, max {lo.max():.3g}; '
              f'upper bound min {min(i[1] for i in intervals.values()):.3g}')

        # classical part: validity of every grid point on every instance
        cls = {(g, f): classical_point(insts[f], scaled(w0, *g), base_opt[f])
               for g in grid for f in files}
        # QAOA for every valid point on every instance, plus the rank transform
        tasks = [(f, scaled(w0, *g), args.p, args.restarts, args.seed, 'none')
                 for g in grid for f in files if cls[(g, f)]['valid']]
        tasks += [(f, w0, args.p, args.restarts, args.seed, 'rank') for f in files]
        # per-instance "oracle": lambda_D just above the instance's own lower bound
        # (needs the optimum, so an upper reference, not a usable method)
        oracle_w = {}
        for f in files:
            lam = max(intervals[f][0], 1e-6 * w0[3]) * (1 + args.oracle_margin)
            lam = min(lam, w0[3])
            w_or = [w0[0], w0[1], w0[2], lam]
            ok = classical_point(insts[f], w_or, base_opt[f])['valid']
            oracle_w[f] = (w_or, ok)
            if ok:
                tasks.append((f, w_or, args.p, args.restarts, args.seed, 'none'))
        res = dict(zip([(tuple(t[1]), t[0], t[5]) for t in tasks], pmap(_qaoa_point, tasks)))

        table = []
        for g in grid:
            w = tuple(scaled(w0, *g))
            row = dict(a_O=g[0], a_D=g[1], weights=list(w))
            for split, fs in (('train', train), ('test', test)):
                valid = [cls[(g, f)]['valid'] for f in fs]
                po = [res[(w, f, 'none')]['P_optimum'] for f in fs if cls[(g, f)]['valid']]
                gaps = [cls[(g, f)]['gap'] for f in fs]
                row[split] = dict(valid_rate=float(np.mean(valid)) if fs else None,
                                  P_optimum_median=float(np.median(po)) if po else None,
                                  P_optimum_mean=float(np.mean(po)) if po else None,
                                  gap_median=float(np.median(gaps)) if fs else None)
            table.append(row)
            print(f'  a_O={g[0]:<6g} a_D={g[1]:<7g} train: valid {row["train"]["valid_rate"]:.2f} '
                  f'P(opt) median {row["train"]["P_optimum_median"] or float("nan"):.4f} | '
                  + (f'test: valid {row["test"]["valid_rate"]:.2f} P(opt) median '
                     f'{row["test"]["P_optimum_median"] or float("nan"):.4f}' if test else ''))

        ok = [r for r in table if r['train']['valid_rate'] == 1.0]
        best = max(ok, key=lambda r: r['train']['P_optimum_median'])
        base = next(r for r in table if r['a_O'] == 1 and r['a_D'] == 1)
        rank = {split: float(np.median([res[(tuple(w0), f, 'rank')]['P_optimum'] for f in fs]))
                if fs else None for split, fs in (('train', train), ('test', test))}
        # paired per-instance comparison on the test set (valid instances only)
        paired = []
        wb = tuple(scaled(w0, best['a_O'], best['a_D']))
        for f in (test or train):
            if cls[((best['a_O'], best['a_D']), f)]['valid']:
                paired.append(res[(wb, f, 'none')]['P_optimum']
                              / res[(tuple(w0), f, 'none')]['P_optimum'])
        oracle = {}
        for split, fs in (('train', train), ('test', test)):
            vals = [res[(tuple(oracle_w[f][0]), f, 'none')]['P_optimum']
                    for f in fs if oracle_w[f][1]]
            gains = [res[(tuple(oracle_w[f][0]), f, 'none')]['P_optimum']
                     / res[(tuple(w0), f, 'none')]['P_optimum'] for f in fs if oracle_w[f][1]]
            oracle[split] = dict(valid_rate=float(np.mean([oracle_w[f][1] for f in fs])) if fs else None,
                                 P_optimum_median=float(np.median(vals)) if vals else None,
                                 paired_gain_median=float(np.median(gains)) if gains else None)
        summary = dict(chosen_a_O=best['a_O'], chosen_a_D=best['a_D'],
                       oracle_lambda_D=oracle, oracle_margin=args.oracle_margin,
                       chosen_weights=best['weights'],
                       base=dict(train=base['train'], test=base['test']),
                       chosen=dict(train=best['train'], test=best['test']),
                       rank_transform_P_optimum_median=rank,
                       paired_gain_median=float(np.median(paired)) if paired else None,
                       paired_gain_split='test' if test else 'train (no test set)')
        print(f'  -> chosen on train: a_O={best["a_O"]}, a_D={best["a_D"]} '
              f'(weights {best["weights"]})')
        for split in ('train', 'test') if test else ('train',):
            print(f'     {split}: base P(opt) median {base[split]["P_optimum_median"]:.4f}, '
                  f'chosen {best[split]["P_optimum_median"] or float("nan"):.4f} '
                  f'(optimum unchanged on {best[split]["valid_rate"]:.0%} of instances), '
                  f'rank transform {rank[split]:.4f}')
        print(f'     paired gain P(opt) chosen / base, median over {summary["paired_gain_split"]}: '
              f'{summary["paired_gain_median"]:.2f}')
        for split in ('train', 'test') if test else ('train',):
            o = oracle[split]
            print(f'     oracle lambda_D per instance ({split}): P(opt) median '
                  f'{o["P_optimum_median"]:.4f}, paired gain {o["paired_gain_median"]:.2f}, '
                  f'optimum unchanged on {o["valid_rate"]:.0%}')
        out['cases'].append(dict(
            case=case, base_weights=w0, grid=table, summary=summary,
            lambda_D_interval={f: list(intervals[f]) for f in files},
            oracle_weights={f: dict(weights=v[0], valid=v[1]) for f, v in oracle_w.items()},
            per_instance={f'{f}|{g[0]}|{g[1]}': dict(**cls[(g, f)], **(
                res.get((tuple(scaled(w0, *g)), f, 'none')) or {}))
                for g in grid for f in files}))
    if pool:
        pool.shutdown()
    out['runtime_s'] = time.perf_counter() - t0
    args.out.write_text(json.dumps(out, indent=2))
    print(f'\nSaved: {args.out} ({out["runtime_s"]:.0f} s)')


if __name__ == '__main__':
    main()
