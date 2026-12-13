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

Time to solution (--tts, IF-QAOA paper Eq. 26): TTS = L(p) * shots,
shots = log(0.01) / log(1 - P_opt), L(p) = depth of the full circuit
(initial state + p layers, incl. ancilla arithmetic) after decomposition
into CNOT + single-qubit gates. p = 0 is the random baseline (sampling
the initial state). TTS* is the minimum over the depths in --p.

Usage (from examples/prog_qaoa/):
  python prog_qaoa.py ../legacy/instances/small.json --variant both --p 3 --verify --resources
  python prog_qaoa.py --simbench --seed 1 --gens 2 --states 3 --T 2 --variant both --p 3
  python prog_qaoa.py ../legacy/instances/small.json --p 1 2 3 4 6 8 --tts --log tts.jsonl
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
    from .cuaoa_backend import make_simulator
else:
    from encoding import Layout, exact_objective, load_instance
    from programs import RedispatchPrograms
    from mixers import feasible_state
    from cuaoa_backend import make_simulator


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


def interpolate(params, p):
    """Warm start for depth p from optimized angles of a smaller depth:
    gammas and betas are read as schedules over (i + 0.5)/p and linearly
    interpolated (INTERP, Zhou et al. 2020)."""
    q = len(params) // 2
    old = (np.arange(q) + 0.5) / q
    new = (np.arange(p) + 0.5) / p
    return np.concatenate([np.interp(new, old, params[:q]),
                           np.interp(new, old, params[q:])])


def start_points(p, starts, variant, seed=0, warm=None):
    """Linear ramp, starts - 1 random points and, with warm (angles of a
    smaller depth), one interpolated start."""
    rng = np.random.default_rng(seed)
    beta_max = np.pi / 2 if variant == 'x' else np.pi
    x0s = [linear_ramp(p)] + [np.concatenate([rng.uniform(0, 1.5, p),
                                              rng.uniform(0, beta_max, p)])
                              for _ in range(starts - 1)]
    if warm is not None:
        x0s.append(interpolate(warm, p))
    return x0s


def optimize(sim, p, starts=10, maxiter=300, seed=0, warm=None):
    """Best local optimum over start_points(): COBYLA on sim.expectation,
    or the simulator's own optimizer if it has one (CUAOA: L-BFGS with
    adjoint gradients on the GPU, see cuaoa_backend.py)."""
    best, evals = None, 0
    for x0 in start_points(p, starts, sim.programs.variant, seed, warm):
        if hasattr(sim, 'local_optimize'):
            x, fun, nfev = sim.local_optimize(x0, maxiter)
        else:
            res = minimize(sim.expectation, x0, method='COBYLA',
                           options={'maxiter': maxiter, 'rhobeg': 0.3})
            x, fun, nfev = res.x, res.fun, res.nfev
        evals += nfev
        if best is None or fun < best[1]:
            best = (x, fun)
    return best[0], best[1], evals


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


def shots_to_solution(p_opt, confidence=0.99):
    """Shots until the optimum is measured at least once with the given
    confidence: log(1 - confidence) / log(1 - P_opt), at least 1."""
    if p_opt <= 0:
        return np.inf
    if p_opt >= 1:
        return 1.0
    return max(1.0, np.log1p(-confidence) / np.log1p(-p_opt))


def time_to_solution(p_opt, depth, confidence=0.99):
    """TTS as in the IF-QAOA paper (Bucher et al., Eq. 26):
    T_p = L(p) * log(0.01) / log(1 - P_opt), with L(p) the circuit depth
    (layers of CNOT + single-qubit gates). Unlike the paper, the number
    of shots is clipped at 1 for P_opt > 0.99."""
    return depth * shots_to_solution(p_opt, confidence)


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
    parser.add_argument('--p', type=int, nargs='+', default=[3],
                        help='QAOA depth(s), e.g. --p 1 2 3 4; each depth gets one extra start '
                             'interpolated from the previous one (default: 3)')
    parser.add_argument('--tts', action='store_true',
                        help='time to solution: circuit depth L(p) x shots for 99%% confidence '
                             '(IF-QAOA paper, Eq. 26), incl. the random baseline p = 0')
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
    parser.add_argument('--backend', choices=['numpy', 'cuaoa'], default='numpy',
                        help='numpy: CPU simulator + COBYLA; cuaoa: GPU via the CUAOA fork '
                             '(external/cuaoa) + L-BFGS, variant x only (default: numpy)')
    parser.add_argument('--device', type=int, default=0, help='CUDA device for --backend cuaoa (default: 0)')
    args = parser.parse_args()
    if bool(args.input) == args.simbench:
        parser.error('Provide either a JSON path or --simbench')
    if min(args.p) < 1 or args.starts < 1:
        parser.error('Need --p >= 1 and --starts >= 1')

    inst, cases, _ = load_instance(args)
    layout = Layout(inst.T, inst.n, inst.k)
    print(f'{inst.n} generators, {inst.T} time steps, {inst.k} states, {inst.L} lines '
          f'-> {layout.R} registers x {layout.b} qubits = {layout.n_data} data qubits '
          f'(one-hot QUBO: {inst.n * inst.k * inst.T})')
    if layout.n_data > args.max_qubits:
        raise SystemExit(f'{layout.n_data} data qubits > --max-qubits {args.max_qubits}')
    variants = ['x', 'grover'] if args.variant == 'both' else [args.variant]

    if args.tts or args.resources:
        if __package__:
            from .resources import format_table, prog_depth_model, qubo_depth_model
        else:
            from resources import format_table, prog_depth_model, qubo_depth_model
    seed = args.seed or 0

    def log(record):
        if args.log:
            with args.log.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record) + '\n')

    for name, weights in cases.items():
        print(f'\n{name}; weights (C,W,O,D)={list(weights)}')
        feasible, objective, records = exact_reference(inst, weights, layout)
        qubo_depth = None
        if args.tts:
            qubo_depth = qubo_depth_model(inst, weights)
            print('  QUBO baseline (one-hot, X mixer) depth L(p): '
                  + ', '.join(f'p={p}: {qubo_depth(p)}' for p in args.p)
                  + f' (about +{qubo_depth.step:g} per layer); TTS needs its P(opt) '
                  '(branch baseline-standard-x-mixer)')
        for variant in variants:
            programs = RedispatchPrograms(inst, weights, variant,
                                          penalty=args.penalty, d_tol=args.d_tol)
            errors = programs.check_against_evaluate(records)
            print(f'\n  [{variant}] programs vs evaluate (max abs error): '
                  + ', '.join(f'{k}={v:.3g}' for k, v in errors.items()))
            print(programs.report())
            if variant == 'x':
                print(f'  penalty A = {programs.A:g}')
            backend = args.backend if variant == 'x' else 'numpy'
            if backend != args.backend:
                print('  backend numpy (CUAOA has no Grover mixer)')
            sim = make_simulator(programs, backend, args.device)
            base = {'case': name, 'weights': list(weights), 'variant': variant}
            depth, tts_rows = None, []
            if args.tts:
                depth = prog_depth_model(programs)
                m0 = metrics(sim.psi0, feasible, objective, args.shots, seed)
                tts_rows.append((0, m0['P_opt'], depth(0)))
                log({**base, 'p': 0, 'params': [], 'evaluations': 0, **m0,
                     'depth': depth(0), 'TTS': _finite(time_to_solution(m0['P_opt'], depth(0))),
                     'qubo_depth': qubo_depth(0)})
            warm = None
            for p in args.p:
                t0 = time.time()
                params, energy, evals = optimize(sim, p, args.starts, args.maxiter,
                                                 seed, warm)
                warm = params
                m = metrics(sim.state(params), feasible, objective, args.shots, seed)
                print(f'  QAOA p={p}: {evals} evaluations, {time.time() - t0:.1f} s, '
                      f'<f>/scale={energy:.4f}')
                print(f"  P(feasible)={m['P_feasible']:.4f}  P(opt)={m['P_opt']:.4f}  "
                      f"E[f|feasible]={m['E_feasible']:.6g}  approx.ratio={m['approx_ratio']:.4f}")
                print(f"  best of {m['shots']} shots: score={m['sample_best']:g} "
                      f"(rank {m['sample_best_rank']} of {m['n_feasible']})")
                extra = {}
                if depth is not None:
                    tts_rows.append((p, m['P_opt'], depth(p)))
                    extra = {'depth': depth(p),
                             'TTS': _finite(time_to_solution(m['P_opt'], depth(p))),
                             'qubo_depth': qubo_depth(p)}
                if args.verify:
                    check = verify(programs, params)
                    if check is None:
                        print('  verify: skipped (too many wires for a statevector)')
                    else:
                        print(f'  verify: ancilla norm {check[0]:.2e}, '
                              f'|<simulator|circuit>| = {check[1]:.12f}')
                log({**base, 'p': p, 'params': params.tolist(), 'evaluations': evals,
                     **m, **extra})
            if args.tts:
                print(format_tts(tts_rows, variant))
            if hasattr(sim, 'close'):
                sim.close()
            if args.resources:
                print(format_table(programs, inst, weights))


def _finite(x):
    """JSON-safe float (inf -> None)."""
    return float(x) if np.isfinite(x) else None


def format_tts(rows, variant):
    """Table of (p, P_opt, L(p)) with shots and TTS; T* over p >= 1."""
    start = ('|+>: all bitstrings' if variant == 'x'
             else 'U_feas: all feasible schedules')
    out = [f'  time to solution [{variant}] (99 % confidence, depth = circuit layers '
           'after decomposition into CNOT + 1-qubit gates)',
           f"    {'p':>3} {'P(opt)':>9} {'depth L(p)':>11} {'shots':>9} {'TTS':>11}"]
    for p, p_opt, L in rows:
        shots, tts = shots_to_solution(p_opt), time_to_solution(p_opt, L)
        note = f'  random baseline ({start})' if p == 0 else ''
        out.append(f'    {p:3d} {p_opt:9.4f} {L:11d} {shots:9.1f} {tts:11.4g}{note}')
    qaoa = [(time_to_solution(q, L), p) for p, q, L in rows if p > 0]
    if qaoa:
        best, p_best = min(qaoa)
        out.append(f'    TTS* = min over p = {best:.4g} at p = {p_best}')
    return '\n'.join(out)


if __name__ == '__main__':
    main()
