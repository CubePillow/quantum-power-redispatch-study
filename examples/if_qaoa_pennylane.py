"""IF-QAOA as a PennyLane circuit (gate model, all n*k*T qubits).

Same method as if_qaoa.py, but written as a quantum circuit instead of a
hand-written statevector simulation in the one-hot subspace:

  start   one-hot ansatz: a W state on every (t, a) block of k qubits,
          prepared with X + a CRY/CNOT cascade;
          x ansatz: Hadamard on every qubit
  cost    exp(-i*gamma*H_IF) with H_IF = diag(1(z)*(F(z)-F_ub))/(F_ub-F_min),
          hard-coded classically and written as gates (--cost pauli, default):
          H_IF = c_0 + sum_S c_S Z_S, one MultiRZ(2*gamma*c_S) per term.
          One-hot ansatz: expansion in the level indicators, exact on all
          one-hot strings, at most (k+1)^(n*T) terms (onehot_z_terms);
          x ansatz: full Walsh expansion on 2^N strings, non-one-hot = 0
          (walsh_z_terms). --cost diag uses one DiagonalQubitUnitary
          instead (PennyLane makes it a dense matrix: small N only).
  mixer   one-hot: XY ring per block, exp(-i*beta*sum (XX+YY)/2),
          either exact (--mixer exact) or as r Trotter steps of IsingXY
          gates (--mixer trotter --trotter-steps r), which is what a device
          would run; x: RX(2*beta) on every qubit

Wire w = j*k + l is level l of site j (site order time-major, as in
if_qaoa.py), so PennyLane's basis index equals the index used by
full_space_diagonal().

Modes
  --check     optimise with the numpy simulator of if_qaoa.py, then run the
              PennyLane circuit at the same angles and compare the
              probability distributions (independent check of QAOASim)
  (default)   optimise directly on the PennyLane circuit with the same
              layer-wise L-BFGS-B procedure (optimise() from if_qaoa.py)

--device selects the PennyLane device: default.qubit, lightning.qubit
(C++ CPU) or lightning.gpu (CUDA, needs pennylane-lightning-gpu). The full
2^N state is simulated, so N = n*k*T is limited to about 20-30 qubits
(small.json: 12 qubits; simbench_seed7_T2.json: 30 qubits, too large for
default.qubit).

Usage (from examples/):
    python if_qaoa_pennylane.py legacy/instances/small.json --check --p 3
    python if_qaoa_pennylane.py legacy/instances/small.json --p 3 --mixer trotter
    python if_qaoa_pennylane.py legacy/instances/small.json --p 3 --device lightning.gpu
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pennylane as qml
import scipy
from scipy.linalg import expm

if __package__:
    from .if_qaoa import (build_if_diagonal, full_space_diagonal, optimise, report,
                          run_case)
    from .redispatch_instance import RedispatchInstance
else:
    from if_qaoa import (build_if_diagonal, full_space_diagonal, optimise, report,
                         run_case)
    from redispatch_instance import RedispatchInstance


def w_state(wires):
    """Uniform superposition of the k one-hot states |10..0>, ..., |0..01>.
    Step i moves amplitude sqrt((k-i-1)/(k-i)) from wire i to wire i+1."""
    k = len(wires)
    qml.PauliX(wires[0])
    for i in range(k - 1):
        theta = 2 * np.arccos(np.sqrt(1 / (k - i)))
        qml.CRY(theta, wires=[wires[i], wires[i + 1]])
        qml.CNOT(wires=[wires[i + 1], wires[i]])


def ring_pairs(k):
    return [(i, (i + 1) % k) for i in range(k if k > 2 else 1)]


def xy_ring_hamiltonian(wires):
    k = len(wires)
    return qml.sum(*[0.5 * (qml.PauliX(wires[i]) @ qml.PauliX(wires[j])
                            + qml.PauliY(wires[i]) @ qml.PauliY(wires[j]))
                     for i, j in ring_pairs(k)])


_XY_MATRIX = {}


def xy_ring_mixer(beta, wires, mixer='exact', steps=1):
    """exp(-i*beta*H_XY) on one block. 'exact': the 2^k x 2^k matrix
    exponential as QubitUnitary (runs on every device, incl. lightning);
    'trotter': IsingXY(phi) = exp(i*phi/4*(XX+YY)), so one ring term
    exp(-i*b*(XX+YY)/2) is IsingXY(-2*b), repeated `steps` times."""
    if mixer == 'exact':
        k = len(wires)
        if k not in _XY_MATRIX:
            _XY_MATRIX[k] = qml.matrix(xy_ring_hamiltonian(list(range(k))))
        qml.QubitUnitary(expm(-1j * beta * _XY_MATRIX[k]), wires=wires)
        return
    for _ in range(steps):
        for i, j in ring_pairs(len(wires)):
            qml.IsingXY(-2 * beta / steps, wires=[wires[i], wires[j]])


def onehot_z_terms(h_sched, k, m, tol=1e-12):
    """Pauli-Z expansion of the cost diagonal that is exact on all one-hot
    bit strings (the only ones the one-hot ansatz ever populates).

    With x_{j,l} = (1 - Z_{j,l})/2 the level indicators,
        h(levels) = sum_l h(l) * prod_j x_{j,l_j}.
    Expanding the product, every site j contributes either the constant
    1/2 or -Z_{j,q}/2 for one level q, so the Z strings are indexed by
    q in {none, 0..k-1}^m: at most (k+1)^m terms instead of 2^(k*m).
    Coefficient c(q) = (1/2)^m * (-1)^|Q| * sum_{l: l_j = q_j, j in Q} h(l).
    Returns (constant, [(wires, coefficient), ...])."""
    M = np.vstack([np.ones((1, k)), -np.eye(k)])          # (k+1, k)
    C = np.asarray(h_sched, float).reshape((k,) * m)
    for ax in range(m):
        C = np.moveaxis(np.tensordot(M, C, axes=([1], [ax])), 0, ax)
    C = C * 0.5 ** m
    terms, const = [], 0.0
    for q in zip(*np.nonzero(np.abs(C) > tol)):
        wires = [j * k + (qj - 1) for j, qj in enumerate(q) if qj > 0]
        if wires:
            terms.append((wires, float(C[q])))
        else:
            const = float(C[q])
    return const, terms


def walsh_z_terms(h_full, N, tol=1e-12):
    """Exact Pauli-Z (Walsh-Hadamard) expansion of a diagonal on all 2^N
    bit strings, needed for the x ansatz (up to 2^N terms)."""
    c = np.asarray(h_full, float).copy()
    step = 1
    while step < len(c):                                   # fast WHT
        c = c.reshape(-1, 2, step)
        c = np.stack([c[:, 0] + c[:, 1], c[:, 0] - c[:, 1]], axis=1).reshape(-1)
        step *= 2
    c /= len(c)
    terms, const = [], 0.0
    for idx in np.flatnonzero(np.abs(c) > tol):
        wires = [w for w in range(N) if (idx >> (N - 1 - w)) & 1]
        if wires:
            terms.append((wires, float(c[idx])))
        else:
            const = float(c[idx])
    return const, terms


def cost_cnot_estimate(terms):
    """CNOTs of the standard MultiRZ decomposition (ladder): 2(|S|-1) per term."""
    return int(sum(2 * (len(w) - 1) for w, _ in terms))


class PennyLaneSim:
    """Same interface as QAOASim (energy, probs) for optimise() and report()."""

    def __init__(self, h_full, n_sites, k, ansatz='onehot', device='default.qubit',
                 mixer='exact', steps=1, cost='pauli', h_sched=None, tol=1e-12):
        """cost='pauli': cost layer as MultiRZ gates (onehot_z_terms for the
        one-hot ansatz, needs h_sched; walsh_z_terms for x); cost='diag':
        one DiagonalQubitUnitary (PennyLane builds a dense 2^N x 2^N matrix
        for it, so only for small N)."""
        self.h = None if h_full is None else np.asarray(h_full, float)
        self.cost = cost
        self.z_const, self.z_terms = 0.0, []
        if cost == 'pauli':
            self.z_const, self.z_terms = (onehot_z_terms(h_sched, k, n_sites, tol)
                                          if ansatz == 'onehot'
                                          else walsh_z_terms(h_full, n_sites * k, tol))
        self.m, self.k, self.ansatz = n_sites, k, ansatz
        self.N = n_sites * k
        self.mixer, self.steps = mixer, steps
        self.dev = qml.device(device, wires=self.N)
        self.blocks = [list(range(j * k, (j + 1) * k)) for j in range(n_sites)]
        self.qnode = qml.QNode(self.circuit, self.dev, diff_method=None)
        self.n_evals = 0

    def circuit(self, gammas, betas):
        if self.ansatz == 'onehot':
            for b in self.blocks:
                w_state(b)
        else:
            for w in range(self.N):
                qml.Hadamard(w)
        for g, beta in zip(gammas, betas):
            if self.cost == 'diag':
                qml.DiagonalQubitUnitary(np.exp(-1j * g * self.h), wires=range(self.N))
            else:   # exp(-i g c Z_S) = MultiRZ(2 g c); the constant is a global phase
                for wires, c in self.z_terms:
                    qml.MultiRZ(2 * g * c, wires=wires)
            if self.ansatz == 'onehot':
                for b in self.blocks:
                    xy_ring_mixer(beta, b, self.mixer, self.steps)
            else:
                for w in range(self.N):
                    qml.RX(2 * beta, wires=w)
        return qml.probs(wires=range(self.N))

    def probs(self, angles):
        p = len(angles) // 2
        self.n_evals += 1
        return np.asarray(self.qnode(angles[:p], angles[p:]), float)

    def energy(self, angles):
        return float(self.probs(angles) @ self.h)

    def resources(self, p, decompose=False):
        """Gate counts of the circuit at depth p. With cost='diag' the
        DiagonalQubitUnitary counts as one gate; with cost='pauli' the cost
        layer is real MultiRZ gates (CNOT estimate: 2(|S|-1) per term).
        decompose=True also counts after decomposition into CNOT + single-
        qubit rotations (use with --mixer trotter: an exact QubitUnitary
        mixer would be decomposed generically)."""
        angles = np.full(2 * p, 0.3)
        spec = qml.specs(self.qnode)(angles[:p], angles[p:])
        res = spec['resources']
        out = dict(num_gates=int(res.num_gates), depth=int(res.depth),
                   gate_types={str(key): int(v) for key, v in res.gate_types.items()})
        if decompose:   # elementary gates: CNOT + single-qubit rotations
            gs = {'CNOT', 'RX', 'RY', 'RZ', 'PauliX', 'Hadamard', 'PhaseShift'}
            dq = qml.transforms.decompose(self.qnode, gate_set=gs)
            r = qml.specs(dq)(angles[:p], angles[p:])['resources']
            out['decomposed'] = dict(num_gates=int(r.num_gates), depth=int(r.depth),
                                     gate_types={str(key): int(v)
                                                 for key, v in r.gate_types.items()})
        if self.cost == 'pauli':
            out.update(cost_terms_per_layer=len(self.z_terms),
                       max_term_weight=max((len(w) for w, _ in self.z_terms), default=0),
                       cost_cnots_per_layer=cost_cnot_estimate(self.z_terms))
        return out


def to_schedules(pr, sched_idx, n_sched):
    valid = sched_idx >= 0
    return (np.bincount(sched_idx[valid], weights=pr[valid], minlength=n_sched),
            float(pr[~valid].sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', type=Path, help='JSON instance')
    ap.add_argument('--weights', type=float, nargs=4, metavar=('C', 'W', 'O', 'D'))
    ap.add_argument('--ansatz', choices=['onehot', 'x'], default='onehot')
    ap.add_argument('--mixer', choices=['exact', 'trotter'], default='exact',
                    help='XY ring: exact exponential or Trotterised IsingXY gates')
    ap.add_argument('--trotter-steps', type=int, default=1)
    ap.add_argument('--cost', choices=['pauli', 'diag'], default='pauli',
                    help='cost layer: MultiRZ gates of the Pauli-Z expansion (default) '
                         'or one DiagonalQubitUnitary (dense in PennyLane, small N only)')
    ap.add_argument('--hard-lines', action='store_true')
    ap.add_argument('--norm', choices=['none', 'terms', 'rank'], default='none')
    ap.add_argument('--device', default='default.qubit',
                    help='default.qubit | lightning.qubit | lightning.gpu')
    ap.add_argument('--decompose', action='store_true',
                    help='also count gates after decomposition into CNOT + rotations')
    ap.add_argument('--resources-only', action='store_true',
                    help='only print/save the gate counts for p = 1..--p, no optimisation')
    ap.add_argument('--check', action='store_true',
                    help='angles from the numpy simulator, compare distributions')
    ap.add_argument('--p', type=int, default=3)
    ap.add_argument('--restarts', type=int, default=5)
    ap.add_argument('--shots', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-qubits', type=int, default=24)
    ap.add_argument('--output', type=Path, help='save results as JSON (no overwrite)')
    args = ap.parse_args()
    if args.output and args.output.exists():
        ap.error('Output already exists; choose a new path')

    data = json.loads(args.input.read_text(encoding='utf-8-sig'))
    inst = RedispatchInstance(**data['instance'])
    cases = data.get('weights', {'Default': [1, 0, 100, 100]})
    if args.weights is not None:
        cases = {'Custom weights': args.weights}
    m, k = inst.n * inst.T, inst.k
    N = m * k
    print(f'{inst.n} generators, {inst.T} time steps, {k} states -> {N} qubits; '
          f'ansatz={args.ansatz}, mixer={args.mixer}'
          + (f' ({args.trotter_steps} Trotter steps)' if args.mixer == 'trotter' else '')
          + f', device={args.device}')
    if N > args.max_qubits and not args.resources_only:
        raise SystemExit(f'{N} qubits > --max-qubits {args.max_qubits}')

    out = {'command': ' '.join(sys.argv),
           'args': {key: (str(v) if isinstance(v, Path) else v) for key, v in vars(args).items()},
           'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                        'scipy': scipy.__version__, 'pennylane': qml.__version__},
           'instance': asdict(inst), 'n_qubits': N, 'cases': []}
    for name, weights in cases.items():
        rng = np.random.default_rng(args.seed)
        d = build_if_diagonal(inst, weights, hard_lines=args.hard_lines, norm=args.norm)
        # the 2^N diagonal is only needed to simulate (not for gate counts)
        h_full, sched_idx = (None, None) if (args.resources_only and args.ansatz == 'onehot'
                                             and args.cost == 'pauli') \
            else full_space_diagonal(inst, d)
        sim = PennyLaneSim(h_full, m, k, args.ansatz, args.device, args.mixer,
                           args.trotter_steps, args.cost, d.h)
        case = dict(name=name, weights=list(weights),
                    resources_at_p=sim.resources(args.p, args.decompose))
        print(f'\n{name}; weights (C,W,O,D)={list(weights)}; '
              f'circuit at p={args.p}: {case["resources_at_p"]}')

        if args.resources_only:
            case['resources_by_p'] = {p: sim.resources(p, args.decompose)
                                      for p in range(1, args.p + 1)}
            for p, r in case['resources_by_p'].items():
                dec = r.get('decomposed', {})
                print(f'  p={p}: {r["num_gates"]} gates' + (
                    f'; decomposed: {dec["gate_types"].get("CNOT", 0)} CNOT, '
                    f'{dec["num_gates"]} gates, depth {dec["depth"]}' if dec else ''))
            out['cases'].append(case)
            continue
        if args.check:
            ref = run_case(inst, weights, ansatz=args.ansatz, hard_lines=args.hard_lines,
                           norm=args.norm, p=args.p, restarts=args.restarts, shots=args.shots,
                           rng=np.random.default_rng(args.seed), verbose=False, name=name)
            rows = []
            for r in ref['results']:
                angles = np.array(r.get('gammas', []) + r.get('betas', []))
                ps, pin = to_schedules(sim.probs(angles), sched_idx, len(d.F))
                row = report(r['p'], float(sim.h @ sim.probs(angles)), ps, pin, d, rng,
                             args.shots)
                diff = {key: abs(row[key] - r[key])
                        for key in ('energy', 'P_feasible', 'P_optimum', 'ratio')}
                print(f'       |PennyLane - numpy|: ' +
                      '  '.join(f'{key}={v:.2e}' for key, v in diff.items()))
                row.update(numpy=dict((key, r[key]) for key in diff), abs_diff=diff,
                           gammas=r.get('gammas', []), betas=r.get('betas', []))
                rows.append(row)
            case['max_abs_diff'] = max(max(r['abs_diff'].values()) for r in rows)
            print(f'  max |difference| over all depths and metrics: {case["max_abs_diff"]:.2e}')
        else:
            t0 = time.perf_counter()
            ps, pin = to_schedules(sim.probs(np.zeros(0)), sched_idx, len(d.F))
            rows = [report(0, sim.energy(np.zeros(0)), ps, pin, d, rng, args.shots)]
            for p, fun, angles in optimise(sim, args.p, args.restarts, rng):
                ps, pin = to_schedules(sim.probs(angles), sched_idx, len(d.F))
                row = report(p, fun, ps, pin, d, rng, args.shots)
                row.update(gammas=angles[:p].tolist(), betas=angles[p:].tolist())
                rows.append(row)
            case.update(runtime_s=time.perf_counter() - t0, circuit_evaluations=sim.n_evals)
            print(f'  runtime {case["runtime_s"]:.1f} s, {sim.n_evals} circuit evaluations')
        case['results'] = rows
        out['cases'].append(case)

    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(out, stream, indent=2)
        print('\nSaved:', args.output)


if __name__ == '__main__':
    main()
