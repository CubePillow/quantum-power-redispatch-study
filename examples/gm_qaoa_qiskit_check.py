"""Check gm_qaoa.py against an explicit Qiskit circuit ("einmal exakt").

gm_qaoa.py simulates GM-QAOA on the feasible schedules only. Here the same
GM-QAOA is built as a real circuit on all N = n*k*T qubits:

    A                  StatePreparation with A|0> = |F> (uniform over feasible)
    U_C(gamma)         DiagonalGate exp(-i gamma h(x)) on all 2^N bit strings
    U_M(beta)          A^dagger, X on all qubits, multi-controlled phase(-beta),
                       X on all qubits, A   =  I - (1 - e^{-i beta}) |F><F|

The circuit is simulated with qiskit.quantum_info.Statevector and the
probability of every feasible schedule is compared with gm_qaoa.py for the
same angles. Brute force: the diagonal has 2^N entries, so use small
instances (N <= about 14).

Requires: pip install qiskit

Usage (from examples/):
    python gm_qaoa_qiskit_check.py legacy/instances/small.json --p 2
    python gm_qaoa_qiskit_check.py legacy/instances/small.json --angles 0.8 2.1 1.3 0.4
    python gm_qaoa_qiskit_check.py legacy/instances/small.json --p 2 --gates
"""
import argparse
import json
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import DiagonalGate, StatePreparation
from qiskit.quantum_info import Statevector

if __package__:
    from .gm_qaoa import GMSim
    from .if_qaoa import build_if_diagonal
    from .redispatch_instance import RedispatchInstance
else:
    from gm_qaoa import GMSim
    from if_qaoa import build_if_diagonal
    from redispatch_instance import RedispatchInstance


def schedule_to_index(schedule, k):
    """One-hot bit string of a schedule as an integer. Bit j (j = block*k + level,
    block in (time, generator) order) is bit N-1-j of the integer, i.e. block 0 is
    the most significant part. Any fixed mapping works, as long as the state
    preparation, the cost diagonal and the read-out use the same one."""
    N = len(schedule) * k
    return sum(1 << (N - 1 - (blk * k + lvl)) for blk, lvl in enumerate(schedule))


def gm_qaoa_circuit(N, F_vec, h_full, gammas, betas):
    prep = StatePreparation(F_vec)
    qc = QuantumCircuit(N)
    qc.append(prep, range(N))
    for g, b in zip(gammas, betas):
        qc.append(DiagonalGate(list(np.exp(-1j * g * h_full))), range(N))   # U_C
        qc.append(prep.inverse(), range(N))                             # U_M ...
        qc.x(range(N))
        qc.mcp(-b, list(range(N - 1)), N - 1)        # phase e^{-i b} on |0...0>
        qc.x(range(N))
        qc.append(prep, range(N))                                       # ... U_M
    return qc


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', type=Path, help='small JSON instance')
    ap.add_argument('--case', type=int, default=0, help='index of the weight case in the file')
    ap.add_argument('--hard-lines', action='store_true')
    ap.add_argument('--p', type=int, default=2, help='layers for random angles (default 2)')
    ap.add_argument('--angles', type=float, nargs='+',
                    help='gamma_1..gamma_p beta_1..beta_p (default: random)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gates', action='store_true',
                    help='also transpile to {cx, u} and print depth and gate counts')
    args = ap.parse_args()

    data = json.loads(args.input.read_text(encoding='utf-8-sig'))
    inst = RedispatchInstance(**data['instance'])
    name, weights = list(data.get('weights', {'Default': [1, 0, 100, 100]}).items())[args.case]
    k, m = inst.k, inst.n * inst.T
    N = m * k
    if N > 16:
        raise SystemExit(f'{N} qubits: too large for a brute-force circuit check')

    d = build_if_diagonal(inst, weights, hard_lines=args.hard_lines)
    feas_idx = np.flatnonzero(d.feasible)
    full_idx = np.array([schedule_to_index(d.states[i], k) for i in feas_idx])

    F_vec = np.zeros(2**N, dtype=complex)
    F_vec[full_idx] = 1 / np.sqrt(len(feas_idx))
    h_full = np.zeros(2**N)                     # infeasible: no amplitude, value irrelevant
    h_full[full_idx] = d.h[feas_idx]

    if args.angles:
        if len(args.angles) % 2:
            ap.error('--angles needs gamma_1..gamma_p beta_1..beta_p')
        angles = np.array(args.angles)
    else:
        rng = np.random.default_rng(args.seed)
        angles = np.concatenate([rng.uniform(0, 2 * np.pi, args.p), rng.uniform(0, np.pi, args.p)])
    p = len(angles) // 2
    gammas, betas = angles[:p], angles[p:]

    print(f'{name}; weights {weights}; {N} qubits, {len(feas_idx)} feasible schedules, p={p}')
    print(f'angles gamma={np.round(gammas, 4).tolist()} beta={np.round(betas, 4).tolist()}')

    qc = gm_qaoa_circuit(N, F_vec, h_full, gammas, betas)
    probs_circuit = np.abs(Statevector.from_instruction(qc).data) ** 2

    psi = GMSim(d.h[feas_idx]).state(angles)
    probs_sim = np.abs(psi) ** 2

    leak = 1 - probs_circuit[full_idx].sum()
    diff = np.abs(probs_circuit[full_idx] - probs_sim).max()
    e_circ = float(probs_circuit @ h_full)
    e_sim = float(probs_sim @ d.h[feas_idx])
    print(f'probability outside the feasible set (circuit): {leak:.1e}')
    print(f'max |P_circuit - P_gm_qaoa| over feasible schedules: {diff:.1e}')
    print(f'<H> circuit {e_circ:.10f}   gm_qaoa {e_sim:.10f}')
    ok = diff < 1e-9 and abs(leak) < 1e-9
    print('-> circuit and gm_qaoa.py agree' if ok else '-> MISMATCH')

    if args.gates:
        tqc = transpile(qc, basis_gates=['cx', 'u'], optimization_level=1)
        ops = tqc.count_ops()
        print(f'transpiled to {{cx, u}}: depth {tqc.depth()}, cx {ops.get("cx", 0)}, u {ops.get("u", 0)}')


if __name__ == '__main__':
    main()
