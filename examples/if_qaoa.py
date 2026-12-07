"""IF-QAOA (indicator-function QAOA) for the redispatch problem.

Objective (minimised), with the exact overload count O:

    F(z) = mu_C*C + mu_W*W + mu_O*O + lambda_D*D

Inequality constraints are not turned into penalties or slack qubits.
They enter the cost operator as an indicator function
1(z) = 1 if z is feasible, else 0:

    ramp  |s_{t+1,a} - s_{t,a}| <= 1          (always)
    lines sum_a S_la P_{t,a} < M_lt  (O = 0)  (only with --hard-lines;
                                               otherwise O stays a soft term)

The cost operator is diagonal, so it is set by hand, classically:

    H_IF = diag( 1(z) * (F(z) - F_ub) ) / (F_ub - F_min)

F_ub is the largest F over feasible schedules. The shift F - F_ub is
needed because we minimise: if we multiplied 1(z) onto F >= 0 directly,
every infeasible z would get 0 and look *better* than every feasible
one. After the shift, feasible z have values in [-1, 0] and infeasible z
have 0, so the ground state is still the true optimum. This is the
maximisation form 1(z)*(F_ub - F(z)) of the original IF-QAOA, negated.

Ansatz (--ansatz):
  onehot  one-hot ansatz (default). Each (t, a) block of k qubits is kept
          in the one-hot subspace: start in a W state (uniform over the k
          levels), XY ring mixer inside each block. One-hot is therefore
          satisfied by construction; the indicator only checks the
          inequalities. Simulated in the k^(n*T) one-hot subspace.
  x       plain X mixer on all n*k*T qubits, start |+>^N. The indicator
          must then also check one-hot. Simulated on 2^(n*k*T) amplitudes.

Normalisation (--norm): 'none' uses the raw terms; 'terms' min-max
normalises C, W, O, D separately over the feasible set before weighting;
'rank' replaces the raw weighted objective by its rank among the feasible
schedules; 'log0' / 'logmin' by log(F - F_lb + eps) with F_lb = 0 or
F_lb = F_min (see build_if_diagonal).

Objective of the angle optimisation (--objective): 'energy' = <H_IF>
(default); 'cvar' = CVaR_alpha, the mean of h over the best alpha fraction
of the measurement distribution (Barkoutsos et al., Quantum 4, 256 (2020)),
which rewards probability on the very best schedules.

Statevector simulation with numpy/scipy only; angles optimised with
L-BFGS-B, layer by layer (p = 1..P, warm start by interpolation).

Usage (from examples/):
    python if_qaoa.py legacy/instances/small.json --p 3
    python if_qaoa.py legacy/instances/small.json --ansatz x --p 3
    python if_qaoa.py legacy/instances/simbench_seed7_T2.json --p 4
    python if_qaoa.py --simbench --seed 1 --gens 2 --states 3 --T 2 --p 3 --hard-lines
"""
import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
from scipy.linalg import expm
from scipy.optimize import minimize

if __package__:
    from .redispatch_instance import RedispatchInstance
else:
    from redispatch_instance import RedispatchInstance


# --------------------------------------------------------------------------
# Classical part: cost diagonal with indicator function
# --------------------------------------------------------------------------
@dataclass
class IFDiagonal:
    states: np.ndarray     # (k^m, m) schedules, m = n*T, order (time, gen)
    terms: np.ndarray      # (k^m, 4) raw C, W, O, D
    F: np.ndarray          # (k^m,) objective F(z) (with --norm terms: of normalised terms)
    feasible: np.ndarray   # (k^m,) indicator 1(z) for the inequalities
    h: np.ndarray          # (k^m,) normalised cost diagonal 1(z)*(F-F_ub)/(F_ub-F_min)
    F_min: float
    F_ub: float
    term_lo: np.ndarray    # (4,) per-term minimum over feasible schedules
    term_hi: np.ndarray    # (4,) per-term maximum over feasible schedules


def build_if_diagonal(inst, weights, hard_lines=False, norm='none', log_eps=1e-6):
    """Enumerate all k^(n*T) one-hot schedules (classically) and build the
    IF cost diagonal. Index order equals numpy C order of shape (k,)*m.

    norm='none'   F = mu_C*C + mu_W*W + mu_O*O + lambda_D*D (raw terms)
    norm='terms'  every term is min-max normalised over the feasible set,
                  X~ = (X - X_lo) / (X_hi - X_lo) in [0, 1] (0 if X is
                  constant there), and F = mu_C*C~ + mu_W*W~ + mu_O*O~ + lambda_D*D~.
                  Same idea as get_qubo_obj_normed of the original repository
                  (division by ub - lb), with exact instead of analytic bounds.
    norm='rank'   F = dense rank of the raw weighted objective among the
                  feasible schedules (0 = optimum, 1 = second-best value, ...;
                  equal values share a rank). Order-preserving, so the optimum
                  is unchanged, but neighbouring values are equally spaced on
                  the h scale (1 / max rank), whatever the raw differences are.
    norm='log0'   F = log(F_raw - F_lb + eps) with the analytic lower bound
                  F_lb = 0 (all terms and weights are >= 0). Pointwise, i.e.
                  computable for each schedule on its own; order-preserving.
    norm='logmin' the same with F_lb = F_min (the true optimum value): an
                  oracle reference for the best case of the log transform,
                  since F_min is unknown without enumeration.
                  eps = log_eps * (F_ub_raw - F_lb) (default log_eps = 1e-6,
                  i.e. well below the relative gaps of ~1e-4 seen in E1/E4).
    """
    m = inst.n * inst.T
    states = np.array(list(product(range(inst.k), repeat=m)), dtype=np.int64)
    terms = np.empty((len(states), 4))
    feasible = np.empty(len(states), dtype=bool)
    for idx, s in enumerate(states):
        s = tuple(int(v) for v in s)
        terms[idx] = inst.evaluate(s)
        feasible[idx] = inst.is_feasible(s) and (not hard_lines or terms[idx, 2] == 0)
    if not feasible.any():
        raise SystemExit('No feasible schedule: the indicator is 0 everywhere')
    lo, hi = terms[feasible].min(axis=0), terms[feasible].max(axis=0)
    if norm == 'terms':
        span = np.where(hi > lo, hi - lo, 1.0)
        X = np.where(hi > lo, (terms - lo) / span, 0.0)
    elif norm in ('none', 'rank', 'log0', 'logmin'):
        X = terms
    else:
        raise ValueError(f'unknown norm {norm!r}')
    F = X @ np.asarray(weights, dtype=float)
    if norm == 'rank':
        F = dense_rank(F, feasible)
    elif norm in ('log0', 'logmin'):
        F_lb = 0.0 if norm == 'log0' else F[feasible].min()
        eps = log_eps * max(F[feasible].max() - F_lb, 1e-12)
        F = np.log(np.maximum(F - F_lb, 0.0) + eps)
    F_min, F_ub = F[feasible].min(), F[feasible].max()
    scale = max(F_ub - F_min, 1e-12)
    h = np.where(feasible, (F - F_ub) / scale, 0.0)
    return IFDiagonal(states, terms, F, feasible, h, F_min, F_ub, lo, hi)


def dense_rank(F, feasible, rtol=1e-9):
    """Dense rank (0 = smallest) of F over the feasible entries; values
    closer than rtol (relative) count as equal. Infeasible entries get the
    largest rank (irrelevant: their h is 0 anyway)."""
    idx = np.flatnonzero(feasible)
    order = idx[np.argsort(F[idx], kind='stable')]
    ranks = np.empty(len(F))
    r, prev = 0, None
    for i in order:
        if prev is not None and F[i] - prev > rtol * max(1.0, abs(prev)):
            r += 1
        ranks[i] = r
        prev = F[i]
    ranks[~feasible] = r
    return ranks


def full_space_diagonal(inst, d: IFDiagonal):
    """Diagonal on all 2^(n*k*T) bit strings for the plain X-mixer ansatz.
    Indicator = one-hot AND inequalities; returns (h, map to schedule or -1)."""
    m, k = inst.n * inst.T, inst.k
    N = m * k
    bits = ((np.arange(2**N)[:, None] >> np.arange(N - 1, -1, -1)) & 1).astype(np.int8)
    blocks = bits.reshape(-1, m, k)
    onehot = (blocks.sum(axis=2) == 1).all(axis=1)
    levels = blocks.argmax(axis=2)
    sched_idx = np.ravel_multi_index(levels.T, (k,) * m)
    sched_idx = np.where(onehot, sched_idx, -1)
    h = np.where(onehot, d.h[np.maximum(sched_idx, 0)], 0.0)
    return h, sched_idx


# --------------------------------------------------------------------------
# Quantum part: statevector simulation
# --------------------------------------------------------------------------
def ring_xy_generator(k):
    """XY ring mixer restricted to the one-hot subspace of k qubits:
    sum_i (X_i X_{i+1} + Y_i Y_{i+1}) / 2 maps |e_i> <-> |e_{i+1}>,
    i.e. the adjacency matrix of a ring on the k levels."""
    A = np.zeros((k, k))
    for i in range(k if k > 2 else 1):
        j = (i + 1) % k
        A[i, j] = A[j, i] = 1.0
    return A


class QAOASim:
    """Statevector simulator for p-layer QAOA on m sites of local dimension d.

    xp is the array module: numpy (CPU, default) or cupy (CUDA GPU). The
    small d x d mixer unitary is computed on the CPU and copied over; the
    state, the diagonal and all products stay on the device."""

    def __init__(self, h, local_dim, n_sites, mixer_generator, xp=np):
        self.xp = xp
        self.h = xp.asarray(h)
        self.d = local_dim
        self.m = n_sites
        self.B = mixer_generator
        self.psi0 = xp.full(local_dim**n_sites, local_dim ** (-n_sites / 2), dtype=complex)

    def _mix(self, psi, beta):
        xp = self.xp
        U = xp.asarray(expm(-1j * beta * self.B))
        psi = psi.reshape((self.d,) * self.m)
        for ax in range(self.m):   # same U on every site (blocks commute)
            psi = xp.moveaxis(xp.tensordot(U, psi, axes=([1], [ax])), 0, ax)
        return psi.reshape(-1)

    def state(self, angles):
        p = len(angles) // 2
        gammas, betas = angles[:p], angles[p:]
        psi = self.psi0.copy()
        for g, b in zip(gammas, betas):
            psi = psi * self.xp.exp(-1j * float(g) * self.h)   # IF cost operator
            psi = self._mix(psi, float(b))
        return psi

    def probs(self, angles):
        """|psi|^2 as a numpy array on the CPU."""
        pr = self.xp.abs(self.state(angles)) ** 2
        return pr.get() if hasattr(pr, 'get') else pr

    def energy(self, angles):
        return float(self.xp.real(self.xp.abs(self.state(angles)) ** 2 @ self.h))

    def cvar(self, angles, alpha):
        """CVaR_alpha: mean of h over the lowest-h alpha fraction of the
        distribution (alpha = 1 gives <H>). Basis states are sorted by h;
        probability is taken from the top until alpha is reached."""
        xp = self.xp
        if not hasattr(self, '_order'):
            self._order = xp.argsort(self.h, kind='stable')
            self._h_sorted = self.h[self._order]
        pr = (xp.abs(self.state(angles)) ** 2)[self._order]
        before = xp.cumsum(pr) - pr
        w = xp.clip(alpha - before, 0.0, pr)
        return float(xp.real(w @ self._h_sorted)) / alpha


def optimise(sim, p_max, restarts, rng, objective=None):
    """Layer-wise optimisation: p = 1..p_max, INTERP warm start + random starts.
    objective: function of the angles to minimise (default sim.energy)."""
    fn = sim.energy if objective is None else objective
    history, best = [], None
    for p in range(1, p_max + 1):
        starts = []
        if best is not None:   # interpolate previous optimum to p layers
            g, b = best[: p - 1], best[p - 1:]
            x_old = np.linspace(0, 1, p - 1)
            x_new = np.linspace(0, 1, p)
            starts.append(np.concatenate([np.interp(x_new, x_old, g) if p > 2 else np.repeat(g, p),
                                          np.interp(x_new, x_old, b) if p > 2 else np.repeat(b, p)]))
        starts.append(np.concatenate([np.linspace(0.1, 1.0, p) * np.pi,      # linear ramp
                                      np.linspace(1.0, 0.1, p) * np.pi / 4]))
        starts += [np.concatenate([rng.uniform(0, 2 * np.pi, p), rng.uniform(0, np.pi, p)])
                   for _ in range(restarts)]
        results = [minimize(fn, x0, method='L-BFGS-B') for x0 in starts]
        res = min(results, key=lambda r: r.fun)
        best = res.x
        history.append((p, res.fun, best))
    return history


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def report(p, energy, probs_sched, p_outside, d: IFDiagonal, rng, shots, verbose=True):
    """Metrics of one QAOA state; printed and returned as a dict.

    energy     <H_IF> = sum_z P(z) h(z), the quantity the optimiser minimises
    P_feasible probability of measuring a schedule with 1(z) = 1
    P_optimum  probability of measuring an optimal schedule
    E_F_feas   E[F | feasible], expected objective among feasible outcomes
    ratio      (F_ub - E_F_feas) / (F_ub - F_min): 1 = optimum, 0 = worst feasible
    best       best feasible schedule among `shots` simulated measurements
    """
    feas = d.feasible
    opt = feas & np.isclose(d.F, d.F_min, rtol=1e-9, atol=1e-9)
    p_feas = float(probs_sched[feas].sum())
    p_opt = float(probs_sched[opt].sum())
    exp_F = float(probs_sched[feas] @ d.F[feas]) / p_feas if p_feas > 0 else float('nan')
    ratio = (d.F_ub - exp_F) / max(d.F_ub - d.F_min, 1e-12)
    all_p = np.append(probs_sched, p_outside)
    sample = rng.choice(len(all_p), size=shots, p=all_p / all_p.sum())
    sample = sample[sample < len(probs_sched)]
    sample = sample[feas[sample]]
    row = dict(p=p, energy=energy, P_feasible=p_feas, P_optimum=p_opt,
               P_outside_onehot=float(p_outside), E_F_feasible=exp_F, ratio=ratio,
               best_sample=None, best_sample_F=None, best_sample_rank=None)
    if sample.size:
        best = sample[np.argmin(d.F[sample])]
        rank = 1 + int((d.F[feas] < d.F[best] - 1e-9 * max(1.0, abs(d.F[best]))).sum())
        row.update(best_sample=[int(v) for v in d.states[best]],
                   best_sample_F=float(d.F[best]), best_sample_rank=rank)
        best_txt = f'{tuple(row["best_sample"])} F={d.F[best]:g} (rank {rank})'
    else:
        best_txt = 'no feasible sample'
    if verbose:
        print(f'  p={p}: <H>={energy:.4f}  P(feasible)={p_feas:.3f}  P(optimum)={p_opt:.4f}  '
              f'E[F|feasible]={exp_F:.4g}  ratio={ratio:.3f}  '
              + (f'P(outside one-hot)={p_outside:.3f}  ' if p_outside else '')
              + f'best of {shots} shots: {best_txt}')
    return row


def optimum_mask(d: IFDiagonal):
    return d.feasible & np.isclose(d.F, d.F_min, rtol=1e-9, atol=1e-9)


def run_case(inst, weights, *, ansatz='onehot', hard_lines=False, norm='none', p=3,
             restarts=5, shots=1000, rng=None, xp=np, verbose=True, name='case',
             objective='energy', alpha=0.1):
    """Build the IF diagonal for one weight vector, optimise QAOA for
    p = 1..p and return a dict with all diagnostics and per-depth metrics.
    Shared by if_qaoa.py, if_qaoa_batch.py and if_qaoa_weights.py."""
    rng = np.random.default_rng(0) if rng is None else rng
    say = print if verbose else (lambda *a, **k: None)
    m, k = inst.n * inst.T, inst.k
    N = m * k
    say(f'\n{name}; weights (C,W,O,D)={list(weights)}'
        + ('; line limits hard' if hard_lines else '')
        + {'none': '', 'terms': '; terms normalised', 'rank': '; rank transform',
           'log0': '; log transform (F_lb = 0)', 'logmin': '; log transform (F_lb = F_min)'}[norm]
        + (f'; objective CVaR alpha={alpha}' if objective == 'cvar' else ''))
    d = build_if_diagonal(inst, weights, hard_lines=hard_lines, norm=norm)
    if norm == 'terms':
        say('  term ranges over feasible set (C,W,O,D): lo='
            f'{np.round(d.term_lo, 4).tolist()} hi={np.round(d.term_hi, 4).tolist()}')
    n_feas = int(d.feasible.sum())
    opt = np.flatnonzero(optimum_mask(d))
    opt_states = [[int(v) for v in d.states[i]] for i in opt]
    say(f'  indicator: {n_feas} of {len(d.F)} one-hot schedules feasible; '
        f'optimum F={d.F_min:g} at {[tuple(s) for s in opt_states]}; F_ub={d.F_ub:g}; '
        f'raw C,W,O,D of optimum: {d.terms[opt[0]].tolist()}')
    near = int((d.feasible & (d.h < -0.99)).sum())
    h_sorted = np.sort(d.h[d.feasible])
    gap = float(h_sorted[np.searchsorted(h_sorted, h_sorted[0], side='right')] - h_sorted[0]) \
        if (h_sorted > h_sorted[0]).any() else float('nan')
    say(f'  h scale: {near} feasible schedules with h < -0.99; '
        f'gap optimum -> next value {gap:.4g}')
    same_as_raw = True
    if norm != 'none':
        raw = build_if_diagonal(inst, weights, hard_lines=hard_lines)
        raw_opt = np.flatnonzero(optimum_mask(raw))
        same_as_raw = set(opt.tolist()) == set(raw_opt.tolist())
        say('  optimum is', 'the same as' if same_as_raw else 'DIFFERENT from',
            'the optimum of the unnormalised objective')

    if ansatz == 'onehot':
        sim = QAOASim(d.h, k, m, ring_xy_generator(k), xp=xp)
        to_sched = lambda pr: (pr, 0.0)  # noqa: E731
    else:
        h_full, sched_idx = full_space_diagonal(inst, d)
        sim = QAOASim(h_full, 2, N, np.array([[0.0, 1.0], [1.0, 0.0]]), xp=xp)

        def to_sched(pr):
            valid = sched_idx >= 0
            ps = np.bincount(sched_idx[valid], weights=pr[valid], minlength=len(d.F))
            return ps, pr[~valid].sum()

    ps, pin = to_sched(sim.probs(np.zeros(0)))
    rows = [report(0, sim.energy(np.zeros(0)), ps, pin, d, rng, shots, verbose)]
    obj = (lambda a: sim.cvar(a, alpha)) if objective == 'cvar' else None
    for depth, fun, angles in optimise(sim, p, restarts, rng, obj):
        ps, pin = to_sched(sim.probs(angles))
        # 'energy' is always <H_IF>; with CVaR the optimised value is stored separately
        row = report(depth, fun if obj is None else sim.energy(angles), ps, pin, d, rng,
                     shots, verbose)
        if obj is not None:
            row['cvar'] = fun
        row.update(gammas=angles[:depth].tolist(), betas=angles[depth:].tolist())
        rows.append(row)
    return dict(name=name, weights=list(weights), hard_lines=hard_lines,
                norm=norm, objective=objective,
                alpha=alpha if objective == 'cvar' else None, term_lo=d.term_lo.tolist(),
                term_hi=d.term_hi.tolist(),
                optimal_terms_raw=d.terms[opt].tolist(),
                n_schedules=len(d.F), n_feasible=n_feas,
                n_h_below_minus_099=near, h_gap_opt_next=gap,
                F_min=float(d.F_min), F_ub=float(d.F_ub),
                optimal_states=opt_states, optimum_same_as_raw=same_as_raw,
                results=rows)


def array_module(name):
    """'numpy' (CPU) or 'cupy' (CUDA GPU, needs the cupy package)."""
    if name == 'numpy':
        return np
    import cupy
    return cupy


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', nargs='?', type=Path, help='JSON instance (or --simbench)')
    ap.add_argument('--simbench', action='store_true', help='build instance from SimBench')
    ap.add_argument('--seed', type=int, help='SimBench: line/cost seed; also RNG seed (default 0)')
    ap.add_argument('--gens', type=int, default=2)
    ap.add_argument('--states', type=int, default=3)
    ap.add_argument('--T', type=int, default=2)
    ap.add_argument('--weights', type=float, nargs=4, metavar=('C', 'W', 'O', 'D'))
    ap.add_argument('--ansatz', choices=['onehot', 'x'], default='onehot',
                    help='onehot: W states + XY ring mixer (default); x: plain X mixer')
    ap.add_argument('--hard-lines', action='store_true',
                    help='line limits as hard inequality in the indicator (O must be 0)')
    ap.add_argument('--norm', choices=['none', 'terms', 'rank', 'log0', 'logmin'],
                    default='none',
                    help='terms: min-max normalise C, W, O, D separately before weighting; '
                         'rank: use the rank of the raw objective among feasible schedules; '
                         'log0/logmin: log(F - F_lb + eps), F_lb = 0 or F_min (oracle)')
    ap.add_argument('--objective', choices=['energy', 'cvar'], default='energy',
                    help='optimise <H> (default) or CVaR_alpha')
    ap.add_argument('--alpha', type=float, default=0.1, help='CVaR fraction (default 0.1)')
    ap.add_argument('--p', type=int, default=3, help='max. QAOA depth (default 3)')
    ap.add_argument('--restarts', type=int, default=5, help='random starts per depth')
    ap.add_argument('--shots', type=int, default=1000)
    ap.add_argument('--max-dim', type=int, default=2**20,
                    help='limit for the simulated state dimension')
    ap.add_argument('--backend', choices=['numpy', 'cupy'], default='numpy',
                    help='array backend of the simulator: numpy (CPU) or cupy (CUDA GPU)')
    ap.add_argument('--output', type=Path, help='save all results as JSON (no overwrite)')
    args = ap.parse_args()
    xp = array_module(args.backend)
    if bool(args.input) == args.simbench:
        ap.error('Provide either a JSON path or --simbench')
    if args.output and args.output.exists():
        ap.error('Output already exists; choose a new path')

    if args.simbench:
        inst, meta = RedispatchInstance.from_simbench(
            seed=args.seed, time_steps=[8 * t for t in range(args.T)],
            gens=args.gens, states=args.states)
        cases = {'Illustrative fixed weights': [1, 0, 100, 100]}
        print('SimBench seed:', meta['seed'])
    else:
        data = json.loads(args.input.read_text(encoding='utf-8-sig'))
        inst = RedispatchInstance(**data['instance'])
        cases = data.get('weights', {'Default': [1, 0, 100, 100]})
    if args.weights is not None:
        cases = {'Custom weights': args.weights}

    m, k = inst.n * inst.T, inst.k
    N = m * k
    dim = k**m if args.ansatz == 'onehot' else 2**N
    print(f'{inst.n} generators, {inst.T} time steps, {k} states -> {N} qubits; '
          f'ansatz={args.ansatz}, simulated dimension {dim}')
    if dim > args.max_dim:
        raise SystemExit(f'dimension {dim} > --max-dim {args.max_dim}')
    rng = np.random.default_rng(args.seed or 0)

    out = {'command': ' '.join(sys.argv),
           'args': {key: (str(v) if isinstance(v, Path) else v) for key, v in vars(args).items()},
           'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                        'scipy': scipy.__version__},
           'instance': asdict(inst), 'n_qubits': N, 'sim_dimension': dim, 'cases': []}
    for name, weights in cases.items():
        out['cases'].append(run_case(
            inst, weights, ansatz=args.ansatz, hard_lines=args.hard_lines, norm=args.norm,
            p=args.p, restarts=args.restarts, shots=args.shots, rng=rng, xp=xp, name=name,
            objective=args.objective, alpha=args.alpha))

    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(out, stream, indent=2)
        print('\nSaved:', args.output)


if __name__ == '__main__':
    main()
