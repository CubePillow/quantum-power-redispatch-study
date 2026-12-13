"""Circuit resources of Prog-QAOA and of the one-hot QUBO baseline.

Every circuit is decomposed into CNOT + single-qubit gates
(qml.transforms.decompose) and counted: gates, CNOTs, two-qubit gates and
depth. Multi-controlled gates are decomposed without extra work wires
(PennyLane default). The depth is the longest chain of gates that share a
wire. qml.GlobalPhase operations (emitted by the decompositions of
controlled gates) are dropped: they have no physical effect, but qml.specs
counts each as one layer on all wires, i.e. as a barrier (with qml.specs
the depths were 8-29 % too high for the X variant and 36-59 % for Grover).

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


def count(qfunc, wires=None, *args):
    """Resources of qfunc(*args) after decomposition into CNOT +
    single-qubit gates, without GlobalPhase (wires: kept for the old
    signature, not needed)."""
    tape = qml.tape.make_qscript(qfunc)(*args)
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter('ignore')
        [tape], _ = qml.transforms.decompose(tape, gate_set=GATE_SET)
    level, gates, cnot, two = {}, 0, 0, 0
    for op in tape.operations:
        if op.name == 'GlobalPhase':
            continue
        gates += 1
        cnot += op.name == 'CNOT'
        two += len(op.wires) == 2
        d = 1 + max((level.get(w, 0) for w in op.wires), default=0)
        for w in op.wires:
            level[w] = d
    return {'gates': gates, 'cnot': cnot, 'two_qubit': two,
            'depth': max(level.values(), default=0)}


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


def _qubo_layer(inst, weights):
    """(N, wires, layer(g), ZZ pairs) of X-mixer QAOA on the one-hot QUBO."""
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
    return N, wires, layer, int(np.count_nonzero(pair))


def qubo_baseline_resources(inst, weights):
    """One layer of X-mixer QAOA on the one-hot repository QUBO."""
    N, wires, layer, pairs = _qubo_layer(inst, weights)
    return N, count(layer, wires, 0.3), pairs


# ---------------------------------------------------------------------------
# Circuit depth L(p) for the time to solution
# ---------------------------------------------------------------------------
class DepthModel:
    """Depth L(p) of the full depth-p QAOA circuit (initial state + p
    layers) after decomposition into CNOT + single-qubit gates.

    L(0) is the initial state alone (the random-sampling baseline).
    Adjacent layers overlap by a few time steps, so L(p) is not exactly
    L(0) + p * depth(one layer), and the increment per layer can
    alternate (QUBO baseline: +29, +37, +29, ...). L(p) is therefore
    counted exactly for p <= exact_max; beyond, it is extrapolated with
    the mean increment of the last two exactly counted layers."""

    def __init__(self, depth_of, exact_max=4):
        self.depth_of, self.exact_max, self.cache = depth_of, exact_max, {}

    def exact(self, p):
        if p not in self.cache:
            self.cache[p] = int(self.depth_of(p))
        return self.cache[p]

    def __call__(self, p):
        if p <= self.exact_max:
            return self.exact(p)
        top = self.exact_max
        step = (self.exact(top) - self.exact(top - 2)) / 2
        return int(round(self.exact(top) + (p - top) * step))

    @property
    def step(self):
        """Mean depth per extra layer (from the exactly counted layers)."""
        top = self.exact_max
        return (self.exact(top) - self.exact(top - 2)) / 2


def prog_depth_model(programs, exact_max=4):
    """DepthModel of Prog-QAOA (data + ancillas, programs unboxed)."""
    wires = all_wires(programs)

    def circuit(p):
        init_fn(programs)(0.0)
        for _ in range(p):
            for _, _, fn in phase_blocks(programs):
                fn(0.3)
            mixer_fn(programs)(0.2)
    return DepthModel(lambda p: count(circuit, wires, p)['depth'], exact_max)


def qubo_depth_model(inst, weights, exact_max=4):
    """DepthModel of the one-hot QUBO baseline (|+>^N, X mixer)."""
    N, wires, layer, _ = _qubo_layer(inst, weights)

    def circuit(p):
        for w in wires:
            qml.Hadamard(w)
        for _ in range(p):
            layer(0.3)
    return DepthModel(lambda p: count(circuit, wires, p)['depth'], exact_max)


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
