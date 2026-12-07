"""Prog-QAOA for the redispatch problem: run, verify, count resources.

Pipeline (Bako et al., four steps; see docs/prog-qaoa.md):
  1 docs/prog-qaoa.md, section 1: problem description (text, no code)
  2 programs.py  classical programs for C, W, O, D (+ ramp/domain penalty)
  3 circuits.py  programs -> compute / Z phase / uncompute circuits
  4 mixers.py    'x': |+> and X mixer (constraints as programs)
                 'grover': uniform superposition of ramp-feasible
                 schedules and Grover mixer (constraints in the mixer)
  encoding.py    shared helper (no step of its own): register layout,
                 basis index <-> schedule, feasibility, instance loading

Simulation: every program uncomputes its ancillas, so the phase operator
acts on the data qubits as diag(exp(-i gamma f(z)/scale)). The QAOA
loop therefore simulates only the 2^(n*T*b) data amplitudes; --verify
checks this against the full PennyLane circuit with all ancillas.

Usage (from examples/prog_qaoa/):
  python prog_qaoa.py ../legacy/instances/small.json --variant both --p 3 --verify --resources
  python prog_qaoa.py --simbench --seed 1 --gens 2 --states 3 --T 2 --variant both --p 3
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

if __package__:
    from .encoding import Layout, exact_objective, load_instance
    from .programs import RedispatchPrograms
    from .mixers import feasible_state
else:
    from encoding import Layout, exact_objective, load_instance
    from programs import RedispatchPrograms
    from mixers import feasible_state


# ---------------------------------------------------------------------------
# Diagonal-equivalent statevector simulation (data qubits only)
# ---------------------------------------------------------------------------
class Simulator:
    """QAOA on the data register: phase diag(exp(-i gamma f)), then the
    X mixer (RX on every data qubit) or the Grover mixer
    exp(-i beta |psi0><psi0|)."""

    def __init__(self, programs):
        self.programs = programs
        lay = programs.layout
        self.N = lay.n_data
        Z = lay.all_registers()
        self.f = programs.phase(Z) / programs.scale
        if programs.variant == 'x':
            self.psi0 = np.full(1 << self.N, 2 ** (-self.N / 2), complex)
        else:
            self.psi0 = feasible_state(lay)

    def _rx_all(self, psi, beta):
        c, s = np.cos(beta), -1j * np.sin(beta)
        for q in range(self.N):
            v = psi.reshape(1 << q, 2, -1)
            a0, a1 = v[:, 0].copy(), v[:, 1].copy()
            v[:, 0] = c * a0 + s * a1
            v[:, 1] = s * a0 + c * a1

    def state(self, params):
        p = len(params) // 2
        psi = self.psi0.copy()
        for gamma, beta in zip(params[:p], params[p:]):
            psi *= np.exp(-1j * gamma * self.f)
            if self.programs.variant == 'x':
                self._rx_all(psi, beta)
            else:
                psi -= (1 - np.exp(-1j * beta)) * self.psi0 * np.vdot(self.psi0, psi)
        return psi

    def expectation(self, params):
        psi = self.state(params)
        return float(np.real(np.sum(np.abs(psi) ** 2 * self.f)))


def linear_ramp(p, dt=0.75):
    x = (np.arange(p) + 0.5) / p
    return np.concatenate([dt * x, dt * (1 - x)])


def optimize(sim, p, starts=10, maxiter=300, seed=0):
    """COBYLA from a linear ramp and random starts; best result."""
    rng = np.random.default_rng(seed)
    best, evals = None, 0
    beta_max = np.pi / 2 if sim.programs.variant == 'x' else np.pi
    for r in range(starts):
        x0 = linear_ramp(p) if r == 0 else np.concatenate(
            [rng.uniform(0, 1.5, p), rng.uniform(0, beta_max, p)])
        res = minimize(sim.expectation, x0, method='COBYLA',
                       options={'maxiter': maxiter, 'rhobeg': 0.3})
        evals += res.nfev
        if best is None or res.fun < best.fun:
            best = res
    return best.x, best.fun, evals


# ---------------------------------------------------------------------------
# Metrics against the exact optimum
# ---------------------------------------------------------------------------
def metrics(psi, feasible, objective, shots=1000, seed=0):
    probs = np.abs(psi) ** 2
    probs /= probs.sum()
    obj_f = objective[feasible]
    best, worst = obj_f.min(), obj_f.max()
    tol = 1e-9 * max(1.0, abs(best))
    p_feas = float(probs[feasible].sum())
    p_opt = float(probs[feasible & (objective <= best + tol)].sum())
    cond = (float((probs[feasible] * obj_f).sum() / p_feas)
            if p_feas > 0 else np.nan)
    ratio = (worst - cond) / (worst - best) if worst > best else 1.0
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(probs), size=shots, p=probs)
    sample = sample[feasible[sample]]
    s_best = float(objective[sample].min()) if len(sample) else np.nan
    rank = (1 + int(np.sum(obj_f < s_best - tol))) if len(sample) else None
    return {'P_feasible': p_feas, 'P_opt': p_opt, 'E_feasible': cond,
            'approx_ratio': ratio, 'sample_best': s_best,
            'sample_best_rank': rank, 'n_feasible': int(feasible.sum()),
            'shots': shots}


# ---------------------------------------------------------------------------
# Full-circuit verification
# ---------------------------------------------------------------------------
def verify(programs, params, max_wires=22):
    """Run the full PennyLane circuit (data + ancillas) and compare with
    the diagonal-equivalent simulation. Returns (ancilla norm, overlap)
    or None if the circuit is too large for a statevector."""
    import pennylane as qml
    if __package__:
        from .circuits import all_wires
        from .mixers import qaoa_circuit
    else:
        from circuits import all_wires
        from mixers import qaoa_circuit
    wires = all_wires(programs)
    if len(wires) > max_wires:
        return None
    p = len(params) // 2
    dev = qml.device('default.qubit', wires=wires)

    @qml.qnode(dev)
    def circuit():
        qaoa_circuit(programs, params[:p], params[p:])
        return qml.state()

    full = np.asarray(circuit()).reshape(1 << programs.layout.n_data, -1)
    ancilla_norm = float(np.linalg.norm(full[:, 1:]))
    overlap = float(abs(np.vdot(Simulator(programs).state(params), full[:, 0])))
    return ancilla_norm, overlap


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def exact_reference(inst, weights, layout):
    """True optimum (exact O) by enumeration, MILP if gurobipy exists."""
    feasible, objective, records = exact_objective(inst, layout, weights)
    best = np.nanmin(objective)
    s = int(np.nanargmin(objective))
    states = tuple(int(v) for v in layout.registers(s))
    print(f'  true optimum (enumeration of {len(records)} feasible schedules): '
          f'states={states} score={best:g}')
    try:
        if __package__:
            from ..milp_solver import solve
        else:
            from milp_solver import solve
        m_states, _, m_obj = solve(inst, weights)
        agree = abs(m_obj - best) <= 1e-6 * max(1.0, abs(best))
        print(f'  MILP: states={m_states} score={m_obj:g} -> '
              f"{'agrees' if agree else 'MISMATCH'}")
    except ImportError:
        print('  MILP skipped (pip install gurobipy)')
    return feasible, objective, records


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', nargs='?', type=Path, help='JSON instance file (or use --simbench)')
    parser.add_argument('--simbench', action='store_true', help='build instance from SimBench (as qubo_adapter.py)')
    parser.add_argument('--seed', type=int, help='SimBench: which switchable line is picked, and the costs')
    parser.add_argument('--gens', type=int, default=2, help='generators n (default: 2)')
    parser.add_argument('--states', type=int, default=3, help='states per generator k, >= 3 (default: 3)')
    parser.add_argument('--T', type=int, default=2, help='time points, 2 h apart (default: 2)')
    parser.add_argument('--grid', default='1-EHV-mixed--0-sw', help='SimBench grid')
    parser.add_argument('--weights', type=float, nargs=4, metavar=('C', 'W', 'O', 'D'),
                        help='objective weights (default: from JSON / 1 0 100 100)')
    parser.add_argument('--case', help='weight case name from the JSON (default: all)')
    parser.add_argument('--variant', choices=['x', 'grover', 'both'], default='both',
                        help='x: X mixer + constraint programs; grover: feasible initial state + Grover mixer')
    parser.add_argument('--p', type=int, default=3, help='QAOA depth (default: 3)')
    parser.add_argument('--starts', type=int, default=10, help='optimizer starts (default: 10)')
    parser.add_argument('--maxiter', type=int, default=300, help='COBYLA iterations per start (default: 300)')
    parser.add_argument('--penalty', type=float, default=1.0,
                        help='X variant: A = penalty * range of f on feasible schedules (default: 1)')
    parser.add_argument('--d-tol', type=float, default=1e-3,
                        help='allowed relative error of the fixed-point demand term (default: 1e-3)')
    parser.add_argument('--shots', type=int, default=1000, help='samples drawn from the final state (default: 1000)')
    parser.add_argument('--max-qubits', type=int, default=22, help='limit for data qubits n*T*b (default: 22)')
    parser.add_argument('--verify', action='store_true', help='compare with the full circuit incl. ancillas')
    parser.add_argument('--resources', action='store_true', help='print gate counts vs. one-hot QUBO baseline')
    parser.add_argument('--log', type=Path, help='append results as JSON lines')
    args = parser.parse_args()
    if bool(args.input) == args.simbench:
        parser.error('Provide either a JSON path or --simbench')
    if args.p < 1 or args.starts < 1:
        parser.error('Need --p >= 1 and --starts >= 1')

    inst, cases, _ = load_instance(args)
    layout = Layout(inst.T, inst.n, inst.k)
    print(f'{inst.n} generators, {inst.T} time steps, {inst.k} states, {inst.L} lines '
          f'-> {layout.R} registers x {layout.b} qubits = {layout.n_data} data qubits '
          f'(one-hot QUBO: {inst.n * inst.k * inst.T})')
    if layout.n_data > args.max_qubits:
        raise SystemExit(f'{layout.n_data} data qubits > --max-qubits {args.max_qubits}')
    variants = ['x', 'grover'] if args.variant == 'both' else [args.variant]

    for name, weights in cases.items():
        print(f'\n{name}; weights (C,W,O,D)={list(weights)}')
        feasible, objective, records = exact_reference(inst, weights, layout)
        for variant in variants:
            programs = RedispatchPrograms(inst, weights, variant,
                                          penalty=args.penalty, d_tol=args.d_tol)
            errors = programs.check_against_evaluate(records)
            print(f'\n  [{variant}] programs vs evaluate (max abs error): '
                  + ', '.join(f'{k}={v:.3g}' for k, v in errors.items()))
            print(programs.report())
            if variant == 'x':
                print(f'  penalty A = {programs.A:g}')
            sim = Simulator(programs)
            t0 = time.time()
            params, energy, evals = optimize(sim, args.p, args.starts, args.maxiter,
                                             args.seed or 0)
            m = metrics(sim.state(params), feasible, objective, args.shots, args.seed or 0)
            print(f'  QAOA p={args.p}: {evals} evaluations, {time.time() - t0:.1f} s, '
                  f'<f>/scale={energy:.4f}')
            print(f"  P(feasible)={m['P_feasible']:.4f}  P(opt)={m['P_opt']:.4f}  "
                  f"E[f|feasible]={m['E_feasible']:.6g}  approx.ratio={m['approx_ratio']:.4f}")
            print(f"  best of {m['shots']} shots: score={m['sample_best']:g} "
                  f"(rank {m['sample_best_rank']} of {m['n_feasible']})")
            if args.verify:
                check = verify(programs, params)
                if check is None:
                    print('  verify: skipped (too many wires for a statevector)')
                else:
                    print(f'  verify: ancilla norm {check[0]:.2e}, '
                          f'|<simulator|circuit>| = {check[1]:.12f}')
            if args.resources:
                if __package__:
                    from .resources import format_table
                else:
                    from resources import format_table
                print(format_table(programs, inst, weights))
            if args.log:
                with args.log.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({
                        'case': name, 'weights': list(weights), 'variant': variant,
                        'p': args.p, 'params': params.tolist(), 'evaluations': evals,
                        **m}) + '\n')


if __name__ == '__main__':
    main()
