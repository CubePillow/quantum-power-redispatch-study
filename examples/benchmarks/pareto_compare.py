"""Task 3: multi-objective redispatch with QAOA. Pareto fronts from normalised
scalarisation weights, compared between the methods of paper_compare.py.

Objectives (all minimised): production cost C, switching cost W, overloads O
and the demand-tracking term D. Every term is min-max normalised over the
feasible schedules of the instance (X~ in [0, 1]; same idea as
get_qubo_obj_normed of Lee et al., with exact instead of analytic bounds), and

    F_mu = mu_C C~ + mu_W W~ + mu_O O~ + lambda_D D~

with mu on a simplex grid (step 1/--grid, default 3 -> 10 weight vectors,
corners included) or, with --weights random, --n-weights vectors drawn
uniformly from the simplex (Dirichlet(1, 1, 1), --weight-seed; the same for
every instance and method, as in Kotil et al.), and lambda_D fixed
(--lambda-d, default 1). Many random weights go with --modes transfer (one
optimisation); a fixed total budget is n_weights x shots, e.g. 10 x 10 =
50 x 2 = 100 x 1. In raw units this
is the weight vector (mu_C / span_C, ..., lambda_D / span_D), so every method
of paper_compare.py runs unchanged on it (same penalty rule, cost scaling and
optimiser).

Per instance, method and mode:
  * every weight vector: QAOA at depth p (p in --p-list one after another, as
    in paper_compare.py, the last p is used), then --shots measurements;
  * all feasible schedules measured for any weight are pooled and filtered to
    the non-dominated ones in (C~, W~, O~, D~): the Pareto approximation.
    This is evaluated for the first s measurements per weight, s = 1, 2, 5,
    10, ... up to --shots (column shots), so one run gives the curve
    "quality of the front over the measurement budget";
  * HV_ratio = hypervolume(approximation) / hypervolume(exact front), reference
    point 1.1 in every normalised objective; the exact front is the set of
    non-dominated feasible schedules (enumeration);
    coverage = share of the exact front's points that were found;
    hit_rate = share of weights whose weighted-sum optimum was measured;
    iterations = optimiser iterations summed over all weights.
Modes:
  full      angles optimised for every weight vector;
  transfer  angles optimised once, for the centre weight mu = (1/3, 1/3, 1/3),
            and reused for every other weight (parameter transfer across
            weights, cf. Kotil et al.): fewer optimiser iterations.
References without a circuit (mode '-'):
  Uniform (feasible)    the same number of shots per weight, uniform over the
                        feasible schedules (what QAOA has to beat);
  Exact (weighted sum)  the exact optimum for every weight vector: the best a
                        weighted-sum scan with these weights can find (only the
                        supported points of the front).

Usage (from examples/benchmarks/):
    python pareto_compare.py n2_k3_T2 --limit 2 --methods GM-QAOA      # quick test
    python pareto_compare.py n2_k3_T2 n2_k4_T2 --sample 15
    python pareto_compare.py n3_k3_T2 --weights random --n-weights 100 --modes transfer
Results go to pareto_results.csv (random weights: pareto_results_random<K>_s<seed>.csv;
one row per instance, method and mode) and
the fronts (normalised C, W, O, D of the found and the exact front) to
pareto_results_fronts.jsonl; finished rows are skipped on a restart.
"""
import argparse
import csv
import itertools
import json
import time
import zlib
from pathlib import Path

import numpy as np

import paper_compare as pc

HERE = Path(__file__).resolve().parent
QAOA = pc.METHODS
REFS = ['Uniform (feasible)', 'Exact (weighted sum)']
FIELDS = ['size', 'N', 'instance', 'method', 'mode', 'p', 'n_weights', 'shots', 'HV_ratio',
          'coverage', 'front_found', 'front_exact', 'hit_rate', 'P_feasible', 'iterations', 'seconds']
TERMS = ['C', 'W', 'O', 'D']


# ---------------------------------------------------------------------------
# Pareto tools (minimisation)
# ---------------------------------------------------------------------------
def nondominated(P):
    """Unique rows of P that no other row dominates."""
    P = np.unique(np.round(np.asarray(P, float), 12), axis=0)
    if len(P) == 0:
        return P
    le = (P[:, None, :] <= P[None, :, :]).all(-1)    # le[j, i]: P[j] <= P[i] everywhere
    lt = (P[:, None, :] < P[None, :, :]).any(-1)
    dominated = (le & lt).any(0)
    return P[~dominated]


def hypervolume(P, ref):
    """Volume dominated by the points P and bounded by ref (exact, by slicing)."""
    P = np.asarray(P, float)
    P = P[(P < ref).all(1)] if len(P) else P
    if len(P) == 0:
        return 0.0
    if P.shape[1] == 1:
        return float(ref[0] - P[:, 0].min())
    P = nondominated(P)
    P = P[np.argsort(P[:, -1], kind='stable')]
    vol = 0.0
    for i in range(len(P)):
        top = P[i + 1, -1] if i + 1 < len(P) else ref[-1]
        if top > P[i, -1]:
            vol += (top - P[i, -1]) * hypervolume(P[:i + 1, :-1], ref[:-1])
    return vol


def weight_grid(H):
    """mu = (mu_C, mu_W, mu_O) on the simplex with step 1/H, corners included."""
    return [np.array(c) / H for c in itertools.product(range(H + 1), repeat=3) if sum(c) == H]


def weight_random(K, seed):
    """K weights mu drawn uniformly from the simplex (Dirichlet(1, 1, 1)), the same for every instance."""
    return list(np.random.default_rng(seed).dirichlet(np.ones(3), size=K))


# ---------------------------------------------------------------------------
# One instance
# ---------------------------------------------------------------------------
class Problem:
    """Normalised objective vectors of all schedules and the raw weights for each mu."""

    def __init__(self, inst, lambda_d):
        self.inst = inst
        d = pc.ifq.build_if_diagonal(inst, [1, 1, 1, 1])
        self.feasible, lo, hi = d.feasible, d.term_lo, d.term_hi
        self.span = np.where(hi > lo, hi - lo, 0.0)
        safe = np.where(self.span > 0, self.span, 1.0)
        self.Y = np.where(self.span > 0, (d.terms - lo) / safe, 0.0)   # normalised C, W, O, D
        self.lambda_d = lambda_d
        self.front = nondominated(self.Y[self.feasible])
        self.ref = np.full(4, 1.1)
        self.hv_exact = hypervolume(self.front, self.ref)

    def raw_weights(self, mu):
        nw = np.r_[mu, self.lambda_d]
        return list(np.where(self.span > 0, nw / np.where(self.span > 0, self.span, 1.0), 0.0))

    def score(self, found):
        """found: indices of measured feasible schedules -> HV_ratio, coverage, front sizes."""
        approx = nondominated(self.Y[sorted(found)]) if found else np.empty((0, 4))
        exact = {tuple(r) for r in self.front}
        hit = sum(tuple(r) in exact for r in approx)
        return dict(HV_ratio=hypervolume(approx, self.ref) / self.hv_exact if self.hv_exact > 0 else 1.0,
                    coverage=hit / len(self.front), front_found=len(approx),
                    front_exact=len(self.front)), approx


def sample(ps, shots, rng):
    """shots measurements in order; ps over schedules, the rest is 'no schedule' (-1)."""
    rest = max(0.0, 1.0 - ps.sum())
    seq = rng.choice(len(ps) + 1, size=shots, p=np.r_[ps, rest] / (ps.sum() + rest))
    return np.where(seq == len(ps), -1, seq)


def budgets(shots):
    """1, 2, 5, 10, 20, ... up to shots (measurements per weight vector)."""
    out = [b * 10 ** e for e in range(7) for b in (1, 2, 5) if b * 10 ** e < shots]
    return out + [shots]


def final_angles(sim, p_list):
    nits = 0
    for p, angles, nit, sec in pc.optimise(sim, p_list):
        nits += nit
    return angles, nits


def run_instance(name, prob, methods, modes, weights, p_list, shots, front_shots=None):
    """Rows (one per method, mode and budget) and the fronts after front_shots (default shots)
    measurements per weight, each with the indices of its schedules."""
    inst, rows, fronts = prob.inst, [], []
    refs = [pc.reference(inst, prob.raw_weights(mu)) for mu in weights]    # (d, opt, h_rand)
    centre = np.full(3, 1 / 3)
    for method in methods:
        for mode in (modes if method in QAOA else ['-']):
            t0 = time.time()
            rng = np.random.default_rng(zlib.crc32(f'{name}|{method}|{mode}'.encode()))
            seqs, p_feas, iters = [], [], 0              # per weight: measured schedules in order
            if method in QAOA and mode == 'transfer':
                w = prob.raw_weights(centre)
                d_c = pc.reference(inst, w)[0]
                sim, _ = pc.BUILDERS[method](inst, w, d_c)
                shared, iters = final_angles(sim, p_list)
            for mu, (d, opt, _) in zip(weights, refs):
                if method == 'Exact (weighted sum)':
                    seq, pf = np.flatnonzero(opt), 1.0
                elif method == 'Uniform (feasible)':
                    seq, pf = sample(d.feasible / d.feasible.sum(), shots, rng), 1.0
                else:
                    sim, probs = pc.BUILDERS[method](inst, prob.raw_weights(mu), d)
                    if mode == 'transfer':
                        angles = shared
                    else:
                        angles, nit = final_angles(sim, p_list)
                        iters += nit
                    ps = probs(pc.state(sim, angles))
                    seq, pf = sample(ps, shots, rng), float(ps[d.feasible].sum())
                ok = (seq >= 0) & d.feasible[np.maximum(seq, 0)]
                seqs.append((np.where(ok, seq, -1), opt))
                p_feas.append(pf)
            sec = round(time.time() - t0, 2)
            fs = front_shots or shots
            grid = budgets(shots) if fs in budgets(shots) else sorted(set(budgets(shots)) | {fs})
            for s in ([''] if method == 'Exact (weighted sum)' else grid):
                found, hits = set(), 0
                for seq, opt in seqs:
                    idx = seq[:s] if s else seq
                    idx = idx[idx >= 0]
                    found.update(int(i) for i in idx)
                    hits += bool(opt[idx].any())
                met, approx = prob.score(found)
                if s in ('', fs):
                    front = dict(instance=name, method=method, mode=mode, shots=s,
                                 points=approx.round(6).tolist(), schedules=sorted(found))
                rows.append(dict(instance=name, method=method, mode=mode,
                                 p=p_list[-1] if method in QAOA else '', n_weights=len(weights),
                                 shots=s, hit_rate=hits / len(weights), P_feasible=float(np.mean(p_feas)),
                                 iterations=iters, seconds=sec, **met))
            fronts.append(front)
    fronts.append(dict(instance=name, method='Exact front', mode='-', points=prob.front.round(6).tolist()))
    return rows, fronts


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sizes', nargs='+', help='benchmark folders, e.g. n2_k3_T2')
    ap.add_argument('--methods', nargs='+', choices=QAOA + REFS, default=QAOA + REFS)
    ap.add_argument('--modes', nargs='+', choices=['full', 'transfer'], default=['full', 'transfer'])
    ap.add_argument('--p-list', type=int, nargs='+', default=[1, 2, 3, 4],
                    help='depths optimised one after another, the last one is used (default 1 2 3 4)')
    ap.add_argument('--weights', choices=['grid', 'random'], default='grid',
                    help='mu on a simplex grid (default) or drawn uniformly from the simplex')
    ap.add_argument('--grid', type=int, default=3, help='simplex step 1/grid for mu (default 3: 10 weights)')
    ap.add_argument('--n-weights', type=int, default=100, help='number of random weights (default 100)')
    ap.add_argument('--weight-seed', type=int, default=0, help='seed of the random weights (default 0)')
    ap.add_argument('--lambda-d', type=float, default=1.0, help='fixed weight of the normalised D (default 1)')
    ap.add_argument('--shots', type=int, default=1000, help='measurements per weight vector (default 1000)')
    ap.add_argument('--limit', type=int, help='first instances per size only')
    ap.add_argument('--sample', type=int, help='random instances per size (same draw as paper_compare.py)')
    ap.add_argument('--shard', help='I/K: only every K-th instance from the I-th on')
    ap.add_argument('--output', type=Path,
                    help='default pareto_results.csv (grid) or pareto_results_random<K>_s<seed>.csv')
    args = ap.parse_args()
    print('backend:', pc.BACKEND, flush=True)
    if args.weights == 'random':
        weights = weight_random(args.n_weights, args.weight_seed)
        args.output = args.output or HERE / f'pareto_results_random{args.n_weights}_s{args.weight_seed}.csv'
    else:
        weights = weight_grid(args.grid)
        args.output = args.output or HERE / 'pareto_results.csv'
    fronts_file = args.output.with_name(args.output.stem + '_fronts.jsonl')

    done = set()
    if args.output.exists():
        with args.output.open(encoding='utf-8') as f:
            done = {(r['instance'], r['method'], r['mode']) for r in csv.DictReader(f)}
    new = not args.output.exists()
    with args.output.open('a', newline='', encoding='utf-8') as f, \
            fronts_file.open('a', encoding='utf-8') as ff:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for size in args.sizes:
            files = sorted((HERE / size).glob('seed_*.json'))[:args.limit]
            if args.sample:
                files = pc.sample_files(files, args.sample)
            if args.shard:
                i, n_shards = map(int, args.shard.split('/'))
                files = files[i::n_shards]
            for path in files:
                name = f'{size}/{path.stem}'
                todo = [m for m in args.methods
                        if any((name, m, mo) not in done for mo in (args.modes if m in QAOA else ['-']))]
                if not todo:
                    continue
                inst, _ = pc.load(path)
                prob = Problem(inst, args.lambda_d)
                for m in todo:                       # one method at a time: resumable
                    modes = [mo for mo in args.modes if (name, m, mo) not in done]
                    rows, fronts = run_instance(name, prob, [m], modes, weights, args.p_list, args.shots)
                    for r in rows:
                        r.update(size=size, N=inst.n * inst.k * inst.T)
                    for r in rows:
                        if r['shots'] not in (10, args.shots, ''):
                            continue
                        print(f"{name:22s} {m:20s} {r['mode']:8s} shots={r['shots']!s:5s} HV={r['HV_ratio']:.3f} "
                              f"cov={r['coverage']:.2f} ({round(r['coverage'] * r['front_exact'])}/{r['front_exact']}) "
                              f"hit={r['hit_rate']:.2f} it={r['iterations']} {r['seconds']:.0f}s", flush=True)
                    wr.writerows(rows)
                    f.flush()
                    # the exact front is the last entry; written with every method (readers keep one)
                    ff.writelines(json.dumps(x) + '\n' for x in fronts)
                    ff.flush()


if __name__ == '__main__':
    main()
