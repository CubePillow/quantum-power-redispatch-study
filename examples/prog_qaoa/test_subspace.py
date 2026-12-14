"""Tests of subspace.py (run: pytest examples/prog_qaoa -q).

GroverSubspace must reproduce prog_qaoa.Simulator (variant grover, full
2^N statevector) exactly: same feasible set and objective, same state,
same expectation, and its adjoint gradient must match finite differences.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from encoding import exact_objective, load_json  # noqa: E402
from prog_qaoa import Simulator, metrics, optimize  # noqa: E402
from programs import RedispatchPrograms  # noqa: E402
from subspace import GroverSubspace, ramp_paths  # noqa: E402

WEIGHTS = (1.0, 0.0, 100.0, 100.0)
CASES = [HERE.parent / 'legacy' / 'instances' / 'small.json',
         HERE / 'instances' / 'benchmarks' / 'n3_k3_T2' / 'seed_001.json',
         HERE / 'instances' / 'benchmarks' / 'n2_k5_T2' / 'seed_002.json',
         HERE / 'instances' / 'benchmarks' / 'n2_k3_T3' / 'seed_004.json']


@pytest.fixture(scope='module', params=CASES, ids=lambda p: f'{p.parent.name}/{p.stem}')
def pair(request):
    inst, _ = load_json(request.param)
    full = Simulator(RedispatchPrograms(inst, WEIGHTS, 'grover'))
    return inst, full, GroverSubspace(inst, WEIGHTS)


def test_ramp_paths_counts():
    # k = 3: 3, 7, 17, 41 paths for T = 1..4 (Pell-type recursion)
    assert [len(ramp_paths(3, T)) for T in range(1, 5)] == [3, 7, 17, 41]
    paths = ramp_paths(5, 3)
    assert np.all(np.abs(np.diff(paths, axis=1)) <= 1) and paths.max() == 4


def test_support_and_objective(pair):
    inst, full, sub = pair
    feasible, objective, _ = exact_objective(inst, full.programs.layout, WEIGHTS)
    assert np.array_equal(np.flatnonzero(feasible), sub.index)
    assert np.array_equal(np.flatnonzero(np.abs(full.psi0) > 0), sub.index)
    # Python 3.12 sum() is compensated, numpy is not: equal up to rounding
    assert np.allclose(objective[sub.index], sub.objective, rtol=1e-13, atol=0)
    assert np.isclose(full.programs.scale, sub.programs.scale)
    assert np.allclose(full.f[sub.index], sub.f)


def test_state_and_expectation(pair):
    _, full, sub = pair
    rng = np.random.default_rng(1)
    for p in (1, 3):
        params = rng.uniform(-1, 1, 2 * p)
        assert np.allclose(full.state(params), sub.full_state(params), atol=1e-12)
        assert np.isclose(full.expectation(params), sub.expectation(params), atol=1e-12)


def test_gradient_matches_finite_differences(pair):
    _, _, sub = pair
    rng = np.random.default_rng(2)
    params = rng.uniform(-1, 1, 6)
    energy, grad = sub.gradient(params)
    assert np.isclose(energy, sub.expectation(params))
    h = 1e-6
    fd = np.array([(sub.expectation(params + h * e) - sub.expectation(params - h * e)) / (2 * h)
                   for e in np.eye(len(params))])
    assert np.allclose(grad, fd, atol=1e-7)


def test_metrics_match_full(pair):
    inst, full, sub = pair
    feasible, objective, _ = exact_objective(inst, full.programs.layout, WEIGHTS)
    params = np.array([0.4, 0.9, 0.7, 0.2])
    m_full = metrics(full.state(params), feasible, objective, shots=1)
    m_sub = sub.metrics(sub.state(params))
    for key in ('P_opt', 'P_feasible', 'approx_ratio'):
        assert np.isclose(m_full[key], m_sub[key], atol=1e-12)


def test_optimize_improves(pair):
    _, _, sub = pair
    start = sub.expectation(np.array([0.375, 0.375]))
    params, value, evals = optimize(sub, 1, starts=2, maxiter=100)
    assert value <= start + 1e-12 and evals > 0
