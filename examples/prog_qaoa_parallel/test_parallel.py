"""Tests of the parallel phase operator (run: pytest examples/prog_qaoa_parallel -q).

1 moebius() reproduces every lookup table
2 compute_sum leaves exactly offset + sum_a term[a][z_a] mod 2^m in acc
  (for every register value, including invalid ones, in one simulation)
3 every parallel program block applies exp(-i gamma value/scale) and
  returns its accumulator to |0> (same check as the sequential version)
4 the parallel layer has less depth than the sequential one
5 count_gates ignores GlobalPhase (no barrier)
"""
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'prog_qaoa'))

from parallel_circuits import (ACC_MODES, acc_groups, all_wires, compute_sum,  # noqa: E402
                               moebius, phase_blocks)
from parallel_resources import depth_model  # noqa: E402
from circuits import time_slice_wires  # noqa: E402
from encoding import Layout, load_json  # noqa: E402
from programs import RedispatchPrograms, wrap  # noqa: E402
from test_prog_qaoa import block_values  # noqa: E402

INSTANCES = HERE.parent / 'legacy' / 'instances'
WEIGHTS = [1, 2, 100, 100]


def programs_for(name, variant):
    inst, _ = load_json(INSTANCES / f'{name}.json')
    return RedispatchPrograms(inst, WEIGHTS, variant)


def test_moebius_reproduces_table():
    rng = np.random.default_rng(0)
    for b in (1, 2, 3):
        table = rng.integers(-50, 50, 1 << b)
        alpha = moebius(table, b)
        for v in range(1 << b):
            bits = Layout.bits(v, b)
            mask = sum(1 << q for q in range(b) if bits[q])
            assert sum(c for S, c in alpha.items() if S & mask == S) == table[v]


@pytest.mark.parametrize('name', ['small', 'simbench_seed7_T2'])
def test_compute_sum_register_contents(name):
    pr = programs_for(name, 'x')
    lay = pr.layout
    sums = [(t, fps) for (t, _), fps in pr.overload.items()][:2] + [(0, pr.demand[0])]
    for t, fps in sums:
        regs = time_slice_wires(lay, t)
        acc = [f'acc[{j}]' for j in reversed(range(fps.m))]
        data = sum(regs, [])
        dev = qml.device('default.qubit', wires=data + acc)

        @qml.qnode(dev)
        def circuit():                    # all register values at once
            for w in data:
                qml.Hadamard(w)
            compute_sum(fps, regs, acc)
            return qml.state()
        state = np.abs(np.asarray(circuit()).reshape(1 << len(data), 1 << fps.m)) ** 2
        for d in range(1 << len(data)):
            Zt = np.array([(d >> (lay.b * (lay.n - 1 - a))) & ((1 << lay.b) - 1)
                           for a in range(lay.n)])
            expect = fps.value(Zt[None, :], lay.b)[0]
            assert state[d].argmax() == expect % (1 << fps.m)
            assert np.isclose(state[d].max(), 2.0 ** -len(data))


@pytest.mark.parametrize('variant', ['x', 'grover'])
@pytest.mark.parametrize('mode', ACC_MODES)
def test_each_parallel_block(variant, mode):
    pr = programs_for('small', variant)
    lay, gamma = pr.layout, 0.37
    Z = lay.all_registers()
    expected = block_values(pr, Z)
    for text, wires, fn in phase_blocks(pr, mode):
        wires = list(dict.fromkeys(lay.data_wires + [w for w in wires if w not in lay.data_wires]))
        dev = qml.device('default.qubit', wires=wires)

        @qml.qnode(dev)
        def circuit():
            for w in lay.data_wires:
                qml.Hadamard(w)
            fn(gamma)
            return qml.state()
        state = np.asarray(circuit()).reshape(1 << lay.n_data, -1)
        assert np.linalg.norm(state[:, 1:]) < 1e-9, f'{text}: accumulator not clean'
        want = np.exp(-1j * gamma * expected[text] / pr.scale) / np.sqrt(len(Z))
        assert abs(np.vdot(want, state[:, 0])) > 1 - 1e-9, f'{text}: wrong phase'


def test_accumulator_layouts():
    pr = programs_for('small', 'x')
    shared, per_slice, per_prog = (acc_groups(pr, m) for m in ('shared', 'slice', 'program'))
    assert len(set(sum(shared.values(), []))) == pr.acc_bits
    assert len(set(sum(per_slice.values(), []))) == pr.inst.T * pr.acc_bits
    assert len(set(sum(per_prog.values(), []))) == sum(len(v) for v in per_prog.values())
    assert 'flag' not in all_wires(pr, 'slice')


@pytest.mark.parametrize('variant', ['x', 'grover'])
def test_parallel_is_shallower(variant):
    pr = programs_for('small', variant)
    seq, par = depth_model(pr, 'sequential', exact_max=2), depth_model(pr, 'slice', exact_max=2)
    assert par(1) < seq(1) and par(2) < seq(2)


def test_count_gates_ignores_global_phase():
    from parallel_resources import count_gates

    def circuit():
        qml.Hadamard('q0'), qml.Hadamard('q0')
        qml.GlobalPhase(0.1)
        qml.Hadamard('q1'), qml.Hadamard('q1')
    assert count_gates(circuit) == {'gates': 4, 'cnot': 0, 'depth': 2}
