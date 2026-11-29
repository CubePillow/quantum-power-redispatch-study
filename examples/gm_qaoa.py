"""GM-QAOA (Grover-mixer QAOA) for the redispatch problem.

Objective (minimised), with the exact overload count O:

    F(z) = mu_C*C + mu_W*W + mu_O*O + lambda_D*D

Constraints are not penalised. The state never leaves the feasible set:

    one-hot  every (t, a) block selects exactly one level
    ramp     |s_{t+1,a} - s_{t,a}| <= 1
    lines    sum_a S_la P_{t,a} < M_lt (O = 0), only with --hard-lines

Ansatz (Baertschi & Eidenbenz, Grover mixers for QAOA):

    |F>       = uniform superposition of all feasible schedules
    U_C(g)    = exp(-i g H_C),  H_C = diag(h) on the feasible schedules
    U_M(b)    = exp(-i b |F><F|) = I - (1 - e^{-ib}) |F><F|
    |psi>     = U_M(b_p) U_C(g_p) ... U_M(b_1) U_C(g_1) |F>

Simulation ("brute force", as recommended in the feedback): the feasible
schedules are enumerated classically, h is precomputed for every one of
them, and the state is simulated only on the feasible set. U_C is an
element-wise phase; U_M is a rank-1 update, so one layer costs O(|F|).
On hardware |F> would need a state-preparation circuit A with A|0> = |F>,
and U_M = A (I - (1 - e^{-ib}) |0><0|) A^dagger; see gm_qaoa_qiskit_check.py.

Cost diagonal: the same normalisation as if_qaoa.py,

    h(z) = (F(z) - F_ub) / (F_ub - F_min)   in [-1, 0],  optimum = -1,

so <H> and all other metrics are directly comparable with IF-QAOA.
(Infeasible schedules have no amplitude here, so no indicator is needed.)

Property used as a correctness test (--check-fair): with a Grover mixer,
schedules with the same objective value always have the same probability.

Usage (from examples/):
    python gm_qaoa.py legacy/instances/small.json --p 3
    python gm_qaoa.py legacy/instances/simbench_seed7_T2.json --p 4
    python gm_qaoa.py --simbench --seed 1 --gens 2 --states 3 --T 2 --p 3 --hard-lines
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

if __package__:
    from .if_qaoa import build_if_diagonal, optimise, report
    from .redispatch_instance import RedispatchInstance
else:
    from if_qaoa import build_if_diagonal, optimise, report
    from redispatch_instance import RedispatchInstance


class GMSim:
    """Statevector of GM-QAOA on the feasible schedules only."""

    def __init__(self, h_feasible):
        self.h = np.asarray(h_feasible, dtype=float)
        self.size = len(self.h)
        self.psi0 = np.full(self.size, self.size ** -0.5, dtype=complex)   # |F>

    def mix(self, psi, beta):
        # U_M = I - (1 - e^{-i beta}) |F><F|,  <F|psi> = sum(psi) / sqrt(|F|)
        return psi - (1 - np.exp(-1j * beta)) * psi.sum() / self.size

    def state(self, angles):
        p = len(angles) // 2
        gammas, betas = angles[:p], angles[p:]
        psi = self.psi0.copy()
        for g, b in zip(gammas, betas):
            psi = psi * np.exp(-1j * g * self.h)   # cost operator (diagonal)
            psi = self.mix(psi, b)                 # Grover mixer
        return psi

    def energy(self, angles):
        return float(np.abs(self.state(angles)) ** 2 @ self.h)


def fair_sampling_error(probs, F, rel_tol=1e-9):
    """Largest probability difference between schedules with the same F."""
    order = np.argsort(F)
    F_sorted, p_sorted = F[order], probs[order]
    worst, start = 0.0, 0
    for end in range(1, len(F_sorted) + 1):
        if end == len(F_sorted) or not np.isclose(F_sorted[end], F_sorted[start],
                                                  rtol=rel_tol, atol=rel_tol):
            group = p_sorted[start:end]
            worst = max(worst, float(group.max() - group.min()))
            start = end
    return worst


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
    ap.add_argument('--hard-lines', action='store_true',
                    help='line limits as hard constraint (feasible set only has O = 0)')
    ap.add_argument('--p', type=int, default=3, help='max. QAOA depth (default 3)')
    ap.add_argument('--restarts', type=int, default=5, help='random starts per depth')
    ap.add_argument('--shots', type=int, default=1000)
    ap.add_argument('--check-fair', action='store_true',
                    help='check that equal F gives equal probability (Grover-mixer property)')
    ap.add_argument('--max-schedules', type=int, default=2**22,
                    help='limit for the enumerated k^(n*T) schedules')
    ap.add_argument('--output', type=Path, help='save all results as JSON (no overwrite)')
    args = ap.parse_args()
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
    n_sched = k ** m
    print(f'{inst.n} generators, {inst.T} time steps, {k} states -> {N} qubits; '
          f'ansatz=grover, {n_sched} one-hot schedules enumerated')
    if n_sched > args.max_schedules:
        raise SystemExit(f'{n_sched} schedules > --max-schedules {args.max_schedules}')
    rng = np.random.default_rng(args.seed or 0)

    out = {'command': ' '.join(sys.argv),
           'args': {key: (str(v) if isinstance(v, Path) else v) for key, v in vars(args).items()},
           'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                        'scipy': scipy.__version__},
           'instance': asdict(inst), 'n_qubits': N, 'ansatz': 'grover', 'cases': []}
    for name, weights in cases.items():
        print(f'\n{name}; weights (C,W,O,D)={weights}'
              + ('; line limits hard' if args.hard_lines else ''))
        d = build_if_diagonal(inst, weights, hard_lines=args.hard_lines)
        feas_idx = np.flatnonzero(d.feasible)
        opt = np.flatnonzero(d.feasible & np.isclose(d.F, d.F_min))
        opt_states = [[int(v) for v in d.states[i]] for i in opt]
        print(f'  feasible set: {len(feas_idx)} of {n_sched} schedules (simulated dimension); '
              f'optimum F={d.F_min:g} at {[tuple(s) for s in opt_states]}; F_ub={d.F_ub:g}')

        sim = GMSim(d.h[feas_idx])

        def to_sched(psi):
            probs = np.zeros(n_sched)
            probs[feas_idx] = np.abs(psi) ** 2
            return probs, 0.0   # nothing outside the feasible set

        ps, pin = to_sched(sim.psi0)
        rows = [report(0, sim.energy(np.zeros(0)), ps, pin, d, rng, args.shots)]
        for p, fun, angles in optimise(sim, args.p, args.restarts, rng):
            psi = sim.state(angles)
            ps, pin = to_sched(psi)
            row = report(p, fun, ps, pin, d, rng, args.shots)
            row.update(gammas=angles[:p].tolist(), betas=angles[p:].tolist())
            if args.check_fair:
                err = fair_sampling_error(np.abs(psi) ** 2, d.F[feas_idx])
                row['fair_sampling_error'] = err
                print(f'        fair sampling: max. probability difference for equal F = {err:.1e}')
            rows.append(row)
        out['cases'].append(dict(name=name, weights=list(weights), hard_lines=args.hard_lines,
                                 n_schedules=n_sched, n_feasible=len(feas_idx),
                                 F_min=float(d.F_min), F_ub=float(d.F_ub),
                                 optimal_states=opt_states, results=rows))

    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(out, stream, indent=2)
        print('\nSaved:', args.output)


if __name__ == '__main__':
    main()
