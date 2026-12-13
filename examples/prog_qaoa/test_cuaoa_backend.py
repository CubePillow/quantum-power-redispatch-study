"""Tests of cuaoa_backend.py without a GPU (run: pytest examples/prog_qaoa -q).

FakeCuaoa reimplements the parts of the pycuaoa API that the backend uses,
in NumPy and with CUAOA's conventions as read from its CUDA kernels:
cost layer exp(+i gamma h), RX = exp(-i beta X) per qubit, |+>^n start,
basis bit q = qubit q. The tests check the backend's conversions (sign of
gamma, bit order, gradient, optimizer result) against prog_qaoa.Simulator.
On a GPU, check_cuaoa.py runs the same comparison with the real fork.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cuaoa_backend import CuaoaSimulator  # noqa: E402
from encoding import load_json  # noqa: E402
from programs import RedispatchPrograms  # noqa: E402
from prog_qaoa import Simulator, optimize  # noqa: E402

INSTANCES = Path(__file__).resolve().parents[1] / 'legacy' / 'instances'


class FakeCuaoa:
    """NumPy stand-in for pycuaoa (only what cuaoa_backend uses)."""

    class Parameters:
        def __init__(self, betas, gammas):
            self.betas, self.gammas = list(betas), list(gammas)

    class LBFGSParameters:
        def __init__(self, max_iterations=None):
            self.max_iterations = max_iterations

    class Handle:
        def __init__(self, n):
            self.n, self.diag, self.alive = n, None, True

        def destroy(self):
            self.alive = False

    @staticmethod
    def create_handle(max_nodes, device=None, exact=None):
        return FakeCuaoa.Handle(max_nodes)

    @staticmethod
    def set_cost_diagonal(handle, diagonal):
        n = int(np.log2(len(diagonal)))
        assert n <= handle.n and diagonal.dtype == np.float64 and diagonal.flags.c_contiguous
        handle.diag = diagonal.copy()
        return n

    class CUAOA:
        def __init__(self, n, depth, parameters):
            self.n, self.depth = n, depth
            self.betas = np.array(parameters.betas, float)
            self.gammas = np.array(parameters.gammas, float)

        @classmethod
        def from_map(cls, num_qubits, dictionary, depth=None, parameters=None):
            assert dictionary == {}
            return cls(num_qubits, depth, parameters)

        def _state(self, handle, betas, gammas):
            psi = np.full(1 << self.n, 2 ** (-self.n / 2), complex)
            for g, b in zip(gammas, betas):
                psi = psi * np.exp(1j * g * handle.diag)          # exp(+i gamma h)
                c, s = np.cos(b), -1j * np.sin(b)
                for q in range(self.n):                          # bit q = qubit q
                    v = psi.reshape(-1, 2, 1 << q)
                    a0, a1 = v[:, 0].copy(), v[:, 1].copy()
                    v[:, 0], v[:, 1] = c * a0 + s * a1, s * a0 + c * a1
            return psi

        def _energy(self, handle, x):
            psi = self._state(handle, x[:self.depth], x[self.depth:])
            return float(np.sum(np.abs(psi) ** 2 * handle.diag))

        def statevector(self, handle):
            return self._state(handle, self.betas, self.gammas)

        def expectation_value(self, handle):
            return self._energy(handle, np.concatenate([self.betas, self.gammas]))

        def gradients(self, handle):
            x, eps = np.concatenate([self.betas, self.gammas]), 1e-6
            g = np.array([(self._energy(handle, x + eps * e) - self._energy(handle, x - eps * e))
                          / (2 * eps) for e in np.eye(len(x))])
            return (FakeCuaoa.Parameters(g[:self.depth], g[self.depth:]),
                    self._energy(handle, x))

        def optimize(self, handle, lbfgs_parameters=None):
            x0 = np.concatenate([self.betas, self.gammas])
            res = minimize(lambda x: self._energy(handle, x), x0, method='L-BFGS-B',
                           options={'maxiter': lbfgs_parameters.max_iterations})
            self.betas, self.gammas = res.x[:self.depth], res.x[self.depth:]
            return SimpleNamespace(parameters=FakeCuaoa.Parameters(self.betas, self.gammas),
                                   n_evals=res.nfev, iteration=res.nit)


def programs_for(name, variant='x'):
    inst, _ = load_json(INSTANCES / f'{name}.json')
    return RedispatchPrograms(inst, [1, 2, 100, 100], variant)


@pytest.fixture
def sims():
    pr = programs_for('small')
    return Simulator(pr), CuaoaSimulator(pr, pycuaoa=FakeCuaoa)


def test_state_matches_simulator(sims):
    cpu, gpu = sims
    rng = np.random.default_rng(1)
    for p in (1, 3):
        params = rng.uniform(-1, 1, 2 * p)
        assert np.allclose(gpu.state(params), cpu.state(params), atol=1e-12)
        assert np.isclose(gpu.expectation(params), cpu.expectation(params))


def test_gradient_in_simulator_convention(sims):
    cpu, gpu = sims
    params, eps = np.array([0.4, -0.2, 0.9, 0.3]), 1e-6
    value, grad = gpu.gradient(params)
    fd = [(cpu.expectation(params + eps * e) - cpu.expectation(params - eps * e)) / (2 * eps)
          for e in np.eye(4)]
    assert np.isclose(value, cpu.expectation(params))
    assert np.allclose(grad, fd, atol=1e-6)


def test_optimize_uses_backend_optimizer(sims):
    cpu, gpu = sims
    params, energy, evals = optimize(gpu, 2, starts=2, maxiter=50, seed=0)
    assert evals > 0
    assert np.isclose(energy, cpu.expectation(params))
    assert energy <= cpu.expectation(np.array([0.3, 0.2, 0.5, 0.4]))


def test_grover_variant_is_rejected():
    with pytest.raises(ValueError):
        CuaoaSimulator(programs_for('small', 'grover'), pycuaoa=FakeCuaoa)


def test_close_destroys_handle(sims):
    _, gpu = sims
    handle = gpu.handle
    gpu.close()
    assert not handle.alive and gpu.handle is None
