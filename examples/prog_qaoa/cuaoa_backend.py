"""GPU backend for Prog-QAOA on the CUAOA fork (external/cuaoa, see FORK.md).

Every Prog-QAOA program uncomputes its ancillas, so the phase operator acts
on the data qubits as diag(exp(-i gamma f(z)/scale)). The diagonal is
computed once on the CPU (programs.phase), copied once to the GPU with
pycuaoa.set_cost_diagonal, and CUAOA runs the whole QAOA there:
statevector, expectation value, adjoint gradients and L-BFGS (CUAOA paper,
Stein et al.). Only the X variant: CUAOA has no Grover mixer.

Conventions (CUAOA kernels.cu): cost layer exp(+i gamma h), mixer
RX = exp(-i beta X) on every qubit, start |+>^n, basis bit q = qubit q.
prog_qaoa.Simulator: exp(-i gamma f), the same mixer and start, wires in
reverse order. Hence gamma_cuaoa = -gamma. The bit order does not matter:
the diagonal is indexed by the basis index and the mixer acts on every
qubit alike, so both give the same amplitude for every index.

CuaoaSimulator has the interface of prog_qaoa.Simulator (programs, psi0,
state, expectation) plus gradient and local_optimize, which
prog_qaoa.optimize uses instead of COBYLA.
"""
import importlib

import numpy as np


class CuaoaSimulator:
    def __init__(self, programs, device=0, pycuaoa=None, diagonal=None):
        """diagonal: f/scale of all basis states, precomputed elsewhere (e.g.
        by gpu_scan.py prepare), so the GPU node does not compute it; then
        programs only needs .variant."""
        if programs.variant != 'x':
            raise ValueError('CUAOA backend: only variant x (CUAOA has no Grover mixer)')
        self.cu = pycuaoa or importlib.import_module('pycuaoa')
        self.programs = programs
        if diagonal is None:
            lay = programs.layout
            diagonal = programs.phase(lay.all_registers()) / programs.scale
        self.f = np.ascontiguousarray(diagonal, dtype=np.float64)
        self.N = int(np.log2(len(self.f)))
        if len(self.f) != 1 << self.N:
            raise ValueError(f'diagonal length {len(self.f)} is no power of two')
        self.psi0 = np.full(1 << self.N, 2 ** (-self.N / 2), complex)
        self.handle = self.cu.create_handle(self.N, device=device)
        n = self.cu.set_cost_diagonal(self.handle, self.f)
        if n != self.N:
            raise RuntimeError(f'CUAOA took the diagonal as {n} qubits, expected {self.N}')

    # -- conversion between (gammas, betas) here and CUAOA's Parameters ----
    def _qaoa(self, params):
        p = len(params) // 2
        gammas, betas = np.asarray(params[:p], float), np.asarray(params[p:], float)
        par = self.cu.Parameters(np.ascontiguousarray(betas), np.ascontiguousarray(-gammas))
        return self.cu.CUAOA.from_map(self.N, {}, depth=p, parameters=par)

    @staticmethod
    def _from_cuaoa(parameters):
        return np.concatenate([-np.asarray(parameters.gammas, float),
                               np.asarray(parameters.betas, float)])

    # -- interface of prog_qaoa.Simulator --------------------------------
    def state(self, params):
        return np.asarray(self._qaoa(params).statevector(self.handle), dtype=complex)

    def expectation(self, params):
        return float(self._qaoa(params).expectation_value(self.handle))

    def gradient(self, params):
        """(<f>/scale, d<f>/d(gammas, betas)) by adjoint differentiation."""
        grads, value = self._qaoa(params).gradients(self.handle)
        return float(value), self._from_cuaoa(grads)

    def local_optimize(self, x0, maxiter):
        """L-BFGS on the GPU from x0; returns (params, <f>/scale, evaluations)."""
        qaoa = self._qaoa(x0)
        res = qaoa.optimize(self.handle, self.cu.LBFGSParameters(max_iterations=maxiter))
        x = self._from_cuaoa(res.parameters)
        return x, self.expectation(x), int(res.n_evals)

    def close(self):
        if self.handle is not None:
            self.handle.destroy()
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_simulator(programs, backend='numpy', device=0):
    """prog_qaoa.Simulator (CPU) or CuaoaSimulator (GPU)."""
    if backend == 'cuaoa':
        return CuaoaSimulator(programs, device=device)
    if __package__:
        from .prog_qaoa import Simulator
    else:
        from prog_qaoa import Simulator
    return Simulator(programs)
