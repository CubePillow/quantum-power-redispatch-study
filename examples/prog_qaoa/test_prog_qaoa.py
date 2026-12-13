"""Tests of the Prog-QAOA steps (run: pytest examples/prog_qaoa -q).

1 programs == RedispatchInstance.evaluate on all feasible schedules
2 every program circuit applies exactly exp(-i gamma value/scale) and
  returns its ancillas to |0>
3 the Grover initial state is the uniform superposition of exactly the
  ramp-feasible schedules (circuit and classical vector)
4 full circuit (data + ancillas) == diagonal-equivalent simulator
5 time to solution: shot formula, warm start, depth model L(p) ==
  exact depth of the full circuit (Prog-QAOA and QUBO baseline)
"""
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from circuits import FLAG, acc_wires, all_wires, phase_blocks, square_coefficients  # noqa: E402
from mixers import feasible_prep, feasible_state, qaoa_circuit  # noqa: E402
from encoding import exact_objective, is_ramp_feasible, load_json  # noqa: E402
from programs import RedispatchPrograms, choose_sum, wrap  # noqa: E402
from prog_qaoa import (Simulator, interpolate, shots_to_solution,  # noqa: E402
                       time_to_solution, verify)
from resources import (_qubo_layer, count, prog_depth_model,  # noqa: E402
                       qubo_depth_model)

INSTANCES = Path(__file__).resolve().parents[1] / 'legacy' / 'instances'
WEIGHTS = [1, 2, 100, 100]


def programs_for(name, variant, weights=WEIGHTS):
    inst, _ = load_json(INSTANCES / f'{name}.json')
    return RedispatchPrograms(inst, weights, variant)


@pytest.mark.parametrize('name', ['small', 'three_steps', 'simbench_seed7_T2'])
@pytest.mark.parametrize('variant', ['x', 'grover'])
def test_programs_match_evaluate(name, variant):
    pr = programs_for(name, variant)
    _, _, records = exact_objective(pr.inst, pr.layout, WEIGHTS)
    err = pr.check_against_evaluate(records)
    assert err['C'] < 1e-6 and err['W'] < 1e-9 and err['O'] == 0
    if all(f.exact for f in pr.demand.values()):
        assert err['D'] == 0
    else:   # fixed-point demand: within the per-time-step bound
        assert err['D'] <= sum(f.max_error for f in pr.demand.values()) + 1e-6


def test_overload_sign_exact_on_random_reals():
    rng = np.random.default_rng(3)
    for _ in range(20):
        values = rng.uniform(-50, 300, size=(3, 4)).tolist()
        target = float(rng.uniform(0, 400))
        fps = choose_sum(values, target, 'sign')
        assert fps.checked
        for z in np.ndindex(4, 4, 4):
            exact = sum(values[a][z[a]] for a in range(3)) >= target
            q = fps.offset + sum(fps.terms[a][z[a]] for a in range(3))
            assert (wrap(q, fps.m) >= 0) == exact


def test_square_coefficients_are_twos_complement():
    m = 5
    c = square_coefficients(m)
    for x in range(1 << m):
        bits = [(x >> j) & 1 for j in reversed(range(m))]
        assert sum(cj * bj for cj, bj in zip(c, bits)) == wrap(x, m)


def block_values(pr, Z):
    """Expected phase value of every block of phase_blocks()."""
    lay, n = pr.layout, pr.inst.n
    t = pr.terms(Z)
    mu_c, mu_w, mu_o, lam_d = pr.weights
    values = {'C': mu_c * t['C'], 'W': mu_w * t['W'],
              'Ramp': pr.A * t['ramp'], 'Domain': pr.A * t['domain']}
    for (ti, l), fps in pr.overload.items():
        values[f'O t{ti} l{l}'] = mu_o * (fps.value(Z[:, ti * n:(ti + 1) * n], lay.b) >= 0)
    for ti, fps in pr.demand.items():
        s = fps.value(Z[:, ti * n:(ti + 1) * n], lay.b) * fps.delta
        values[f'D t{ti}'] = lam_d * s ** 2
    return values


@pytest.mark.parametrize('variant', ['x', 'grover'])
def test_each_program_circuit(variant):
    pr = programs_for('small', variant)
    lay, wires, gamma = pr.layout, all_wires(pr), 0.37
    Z = lay.all_registers()
    expected = block_values(pr, Z)
    dev = qml.device('default.qubit', wires=wires)
    for text, _, fn in phase_blocks(pr):
        @qml.qnode(dev)
        def circuit():
            for w in lay.data_wires:
                qml.Hadamard(w)
            fn(gamma)
            return qml.state()
        state = np.asarray(circuit()).reshape(1 << lay.n_data, -1)
        assert np.linalg.norm(state[:, 1:]) < 1e-9, f'{text}: ancilla not clean'
        want = np.exp(-1j * gamma * expected[text] / pr.scale) / np.sqrt(len(Z))
        overlap = abs(np.vdot(want, state[:, 0]))
        assert overlap > 1 - 1e-9, f'{text}: wrong phase'


def test_feasible_initial_state():
    pr = programs_for('small', 'grover')
    lay = pr.layout
    psi = feasible_state(lay)
    feas = is_ramp_feasible(lay.all_registers(), lay)
    _, _, records = exact_objective(pr.inst, lay, WEIGHTS)
    assert feas.sum() == len(records) == 49
    assert np.allclose(np.abs(psi[feas]), 1 / np.sqrt(len(records)))
    assert np.allclose(psi[~feas], 0)
    dev = qml.device('default.qubit', wires=lay.data_wires)

    @qml.qnode(dev)
    def circuit():
        feasible_prep(lay)
        return qml.state()
    assert np.allclose(circuit(), psi, atol=1e-9)


@pytest.mark.parametrize('variant', ['x', 'grover'])
def test_full_circuit_matches_simulator(variant):
    pr = programs_for('small', variant)
    params = np.array([0.4, 0.9, 0.7, 0.2])
    ancilla_norm, overlap = verify(pr, params)
    assert ancilla_norm < 1e-9
    assert overlap > 1 - 1e-9


def test_grover_stays_feasible():
    pr = programs_for('three_steps', 'grover')
    sim = Simulator(pr)
    psi = sim.state(np.array([0.3, 1.1, 0.8, 0.5]))
    feas = is_ramp_feasible(pr.layout.all_registers(), pr.layout)
    assert np.sum(np.abs(psi[~feas]) ** 2) < 1e-20


def test_time_to_solution():
    assert shots_to_solution(0.0) == np.inf
    assert shots_to_solution(1.0) == 1.0
    assert shots_to_solution(0.995) == 1.0          # clipped at one shot
    # 1 - (1 - P)^shots = 0.99 by definition
    for p_opt in (0.001, 0.1, 0.5):
        shots = shots_to_solution(p_opt)
        assert np.isclose(1 - (1 - p_opt) ** shots, 0.99)
    assert np.isclose(time_to_solution(0.1, 1000), 1000 * np.log(0.01) / np.log(0.9))


def test_interpolate_warm_start():
    params = np.array([0.2, 0.6, 0.9, 0.5])         # p = 2: gammas, betas
    x = interpolate(params, 4)
    assert x.shape == (8,)
    assert np.allclose(x[[0, 3]], [0.2, 0.6]) and np.allclose(x[[4, 7]], [0.9, 0.5])
    assert np.allclose(interpolate(params, 2), params)
    assert np.allclose(interpolate(np.array([0.3, 0.7]), 3), [0.3] * 3 + [0.7] * 3)


@pytest.mark.parametrize('variant', ['x', 'grover'])
def test_depth_model_matches_full_circuit(variant):
    """Exactly counted L(p) == depth of qaoa_circuit; extrapolation (p > 2
    here) within 1 % of the exact depth."""
    pr = programs_for('small', variant)
    model = prog_depth_model(pr, exact_max=2)

    def exact(p):
        return count(lambda: qaoa_circuit(pr, [0.3] * p, [0.2] * p, boxed=False),
                     all_wires(pr))['depth']
    assert model(2) == exact(2)
    assert abs(model(3) - exact(3)) <= 0.01 * exact(3)
    assert model(0) < model(1) < model(2) < model(3)


def test_qubo_depth_model_matches_full_circuit():
    """QUBO increments alternate; extrapolation stays within 3 %."""
    inst, _ = load_json(INSTANCES / 'small.json')
    model = qubo_depth_model(inst, WEIGHTS)
    N, wires, layer, _ = _qubo_layer(inst, WEIGHTS)

    def exact(p):
        def circuit():
            for w in wires:
                qml.Hadamard(w)
            for _ in range(p):
                layer(0.3)
        return count(circuit, wires)['depth']
    assert model(0) == 1
    assert model(3) == exact(3)
    for p in (5, 6, 8):
        assert abs(model(p) - exact(p)) <= 0.03 * exact(p)


def test_accumulator_wires_cover_all_sums():
    pr = programs_for('simbench_seed7_T2', 'x')
    m = pr.acc_bits
    assert len(acc_wires(m)) == m
    assert all(f.m <= m for f in list(pr.overload.values()) + list(pr.demand.values()))
    assert FLAG not in pr.layout.data_wires
