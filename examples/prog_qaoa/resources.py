"""Circuit resources of Prog-QAOA and of the one-hot QUBO baseline.

Every circuit is decomposed into CNOT + single-qubit gates
(qml.transforms.decompose) and counted with qml.specs: qubits, gates,
two-qubit gates (= CNOTs after decomposition) and depth. Multi-controlled
gates are decomposed without extra work wires (PennyLane default).

Baseline: the standard X-mixer QAOA on the repository QUBO
(qubo_adapter.build_qubo, one-hot, n*k*T qubits): x^T Q x gives a
PhaseShift per diagonal entry and a ControlledPhaseShift (2 CNOTs) per
non-zero off-diagonal pair.
"""
import contextlib
import io
import warnings

import numpy as np
import pennylane as qml

if __package__:
    from .circuits import all_wires, phase_blocks
    from .mixers import init_fn, mixer_fn
else:
    from circuits import all_wires, phase_blocks
    from mixers import init_fn, mixer_fn

GATE_SET = {'CNOT', 'RX', 'RY', 'RZ', 'PhaseShift', 'Hadamard', 'PauliX',
            'PauliY', 'PauliZ', 'GlobalPhase', 'S', 'T', 'Adjoint(S)',
            'Adjoint(T)', 'SX', 'Adjoint(SX)'}


def count(qfunc, wires, *args):
    """Resources of qfunc(*args) on wires after decomposition."""
    dev = qml.device('default.qubit', wires=wires)

    @qml.transforms.decompose(gate_set=GATE_SET)
    @qml.qnode(dev)
    def circuit(*a):
        qfunc(*a)
        return qml.state()

    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter('ignore')
        res = qml.specs(circuit)(*args).resources
    gates = sum(v for k, v in res.gate_types.items() if k != 'GlobalPhase')
    return {'gates': int(gates),
            'cnot': int(res.gate_types.get('CNOT', 0)),
            'two_qubit': int(res.gate_sizes.get(2, 0)),
            'depth': int(res.depth)}


def prog_resources(programs):
    """Per block and per layer: (label, qubits touched, counts)."""
    wires = all_wires(programs)
    lay = programs.layout
    rows = [('initial state', len(lay.data_wires),
             count(init_fn(programs), wires, 0.3))]
    layer_fns = []
    for text, block_wires, fn in phase_blocks(programs):
        rows.append((f'phase: {text}', len(block_wires), count(fn, wires, 0.3)))
        layer_fns.append(fn)
    rows.append(('mixer', len(lay.data_wires),
                 count(mixer_fn(programs), wires, 0.3)))
    layer_fns.append(mixer_fn(programs))

    def layer(g):
        for fn in layer_fns:
            fn(g)
    rows.append(('one layer (phase + mixer)', len(wires),
                 count(layer, wires, 0.3)))
    return rows, len(lay.data_wires), len(wires) - len(lay.data_wires)


def qubo_baseline_resources(inst, weights):
    """One layer of X-mixer QAOA on the one-hot repository QUBO."""
    if __package__:
        from ..qubo_adapter import build_qubo
    else:
        from qubo_adapter import build_qubo
    Q, _, _ = build_qubo(inst, weights)
    N = len(Q)
    wires = [f'x{i}' for i in range(N)]
    pair = np.triu(Q + Q.T, 1)

    def layer(g):
        for i in range(N):
            if Q[i, i]:
                qml.PhaseShift(-g * Q[i, i], wires=wires[i])
        for i, j in zip(*np.nonzero(pair)):
            qml.ControlledPhaseShift(-g * pair[i, j], wires=[wires[i], wires[j]])
        for w in wires:
            qml.RX(2 * g, wires=w)
    return N, count(layer, wires, 0.3), int(np.count_nonzero(pair))


def format_table(programs, inst, weights):
    rows, n_data, n_anc = prog_resources(programs)
    out = [f'  Prog-QAOA ({programs.variant}): {n_data} data + {n_anc} ancilla '
           f'qubits (acc {programs.acc_bits if n_anc else 0} bits + flag)',
           f"    {'block':34} {'qubits':>6} {'gates':>7} {'CNOT':>7} {'depth':>7}"]
    for label, q, c in rows:
        out.append(f"    {label:34} {q:6d} {c['gates']:7d} {c['cnot']:7d} {c['depth']:7d}")
    N, c, pairs = qubo_baseline_resources(inst, weights)
    out.append(f'  QUBO baseline (one-hot, X mixer): {N} qubits, {pairs} ZZ pairs')
    out.append(f"    {'one layer (phase + mixer)':34} {N:6d} {c['gates']:7d} "
               f"{c['cnot']:7d} {c['depth']:7d}")
    return '\n'.join(out)
