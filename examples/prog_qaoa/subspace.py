"""Grover-mixer Prog-QAOA simulated on the feasible subspace only.

The Grover variant starts in |psi0> = uniform superposition of the
feasible schedules (ramp |z[t+1,a] - z[t,a]| <= 1 and z < k). Its phase
operator is diagonal and its mixer exp(-i beta |psi0><psi0|) only adds
multiples of |psi0>, so the state never leaves span{|z> : z feasible}.
prog_qaoa.Simulator still works on all 2^N basis states (almost all of
them zero); here the state is a vector over the F feasible schedules:
  F = (number of ramp paths of one generator)^n, e.g. 83 521 instead of
  2^24 = 16 777 216 for n = 4, k = 3, T = 3.

GroverSubspace
  - enumerates the feasible schedules per generator (ramp paths) and
    their Cartesian product, without touching the 2^N basis,
  - phase f/scale on them (RedispatchPrograms(..., support_only=True),
    scale = std of the phase over the feasible states, the same
    normalization as RedispatchPrograms uses for N <= 24),
  - exact objective, vectorized in the summation order of
    RedispatchInstance.evaluate and classical_solver.weighted_score,
  - state, expectation, exact gradient (adjoint method) and
    local_optimize (L-BFGS-B with this gradient, or COBYLA), with the
    interface prog_qaoa.optimize expects.

Layer: psi <- exp(-i gamma f) psi, then psi <- psi + (exp(-i beta) - 1)
psi0 <psi0|psi>. Both are exp(-i theta G) with G = diag(f) and
G = |psi0><psi0| (a projector), so dU/dtheta = -i G U, and the gradient
of E = <psi|f|psi> follows from one forward and one backward sweep:
dE/dtheta_j = 2 Im <lambda_j| G_j |psi_j>.
"""
from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

if __package__:
    from .encoding import Layout
    from .programs import RedispatchPrograms
else:
    from encoding import Layout
    from programs import RedispatchPrograms


def ramp_paths(k, T):
    """All value sequences (T,) with values < k and steps |d| <= 1."""
    paths = [(v,) for v in range(k)]
    for _ in range(T - 1):
        paths = [p + (v,) for p in paths for v in (p[-1] - 1, p[-1], p[-1] + 1) if 0 <= v < k]
    return np.array(paths, dtype=np.int64)


def feasible_registers(layout):
    """Register values Z (F, R) of all feasible schedules, register t*n + a,
    and their basis indices (little-endian layout as Layout.index)."""
    n, T = layout.n, layout.T
    paths = ramp_paths(layout.k, T)                       # (P, T)
    choice = np.array(list(product(range(len(paths)), repeat=n)), dtype=np.int64).reshape(-1, n)
    Z = np.empty((len(choice), T * n), dtype=np.int64)
    for a in range(n):
        Z[:, a::n] = paths[choice[:, a]]                  # columns t*n + a
    shift = layout.b * (layout.R - 1 - np.arange(layout.R))
    index = (Z << shift).sum(axis=1)
    order = np.argsort(index)
    return Z[order], index[order]


def exact_objective(inst, Z, weights):
    """Weighted C, W, O, D of RedispatchInstance.evaluate for register rows
    Z (feasible), summed in the same order as evaluate / weighted_score."""
    n, T = inst.n, inst.T
    out = [np.asarray(inst.outputs[a], dtype=float) for a in range(n)]
    power = [[out[a][Z[:, t * n + a]] for a in range(n)] for t in range(T)]
    c = 0.0
    for t in range(T):
        for a in range(n):
            c = c + inst.unit_costs[a] * power[t][a]
    w = 0.0
    for t in range(T - 1):
        for a in range(n):
            w = w + np.abs(power[t + 1][a] - power[t][a])
    w = inst.switch_factor * w
    o = 0
    for l in range(inst.L):
        for t in range(T):
            flow = 0.0
            for a in range(n):
                flow = flow + inst.sensitivity[l][a] * power[t][a]
            o = o + (flow >= inst.limits[l][t])
    d = 0.0
    for t in range(T):
        total = 0.0
        for a in range(n):
            total = total + power[t][a]
        d = d + (total - inst.demand[t]) ** 2
    score = 0.0
    for weight, value in zip(weights, (c, w, o, d)):
        score = score + weight * value
    return np.broadcast_to(np.asarray(score, dtype=float), (len(Z),)).copy()


class GroverSubspace:
    """Prog-QAOA with Grover mixer on the F feasible schedules."""

    def __init__(self, inst, weights, method='L-BFGS-B'):
        self.inst = inst
        self.weights = tuple(float(w) for w in weights)
        self.method = method
        self.layout = Layout(inst.T, inst.n, inst.k)
        self.N = self.layout.n_data
        self.Z, self.index = feasible_registers(self.layout)
        self.F = len(self.index)
        progs = RedispatchPrograms(inst, self.weights, 'grover', support_only=True)
        phase = progs.phase(self.Z)
        progs.scale = float(np.std(phase)) or 1.0
        self.full_programs = progs
        self.f = phase / progs.scale
        # only what prog_qaoa.optimize / start_points read
        self.programs = SimpleNamespace(variant='grover', layout=self.layout,
                                        scale=progs.scale)
        self.objective = exact_objective(inst, self.Z, self.weights)
        best = self.objective.min()
        self.optimal = self.objective <= best + 1e-9 * max(1.0, abs(best))
        self.psi0 = np.full(self.F, self.F ** -0.5, dtype=complex)

    # -- simulation -----------------------------------------------------------
    def _layers(self, params):
        p = len(params) // 2
        return np.asarray(params[:p], float), np.asarray(params[p:], float)

    def state(self, params):
        gammas, betas = self._layers(params)
        psi = self.psi0.copy()
        for gamma, beta in zip(gammas, betas):
            psi *= np.exp(-1j * gamma * self.f)
            psi += (np.exp(-1j * beta) - 1) * np.vdot(self.psi0, psi) * self.psi0
        return psi

    def full_state(self, params):
        """State over all 2^N basis states (only for tests, small N)."""
        psi = np.zeros(1 << self.N, dtype=complex)
        psi[self.index] = self.state(params)
        return psi

    def expectation(self, params):
        psi = self.state(params)
        return float(np.sum(np.abs(psi) ** 2 * self.f))

    def gradient(self, params):
        """(<f>/scale, d<f>/d(gammas, betas)) by the adjoint method."""
        gammas, betas = self._layers(params)
        p = len(gammas)
        psi = self.state(params)
        energy = float(np.sum(np.abs(psi) ** 2 * self.f))
        lam = self.f * psi
        g_gamma, g_beta = np.zeros(p), np.zeros(p)
        for j in reversed(range(p)):
            # mixer of layer j: G = |psi0><psi0|
            g_beta[j] = 2 * np.imag(np.vdot(lam, self.psi0) * np.vdot(self.psi0, psi))
            back = np.exp(1j * betas[j]) - 1                       # M^dagger
            psi = psi + back * np.vdot(self.psi0, psi) * self.psi0
            lam = lam + back * np.vdot(self.psi0, lam) * self.psi0
            # phase of layer j: G = diag(f)
            g_gamma[j] = 2 * np.imag(np.vdot(lam, self.f * psi))
            undo = np.exp(1j * gammas[j] * self.f)                 # P^dagger
            psi *= undo
            lam *= undo
        return energy, np.concatenate([g_gamma, g_beta])

    def local_optimize(self, x0, maxiter):
        """Local optimum from x0; returns (params, <f>/scale, evaluations)."""
        if self.method == 'COBYLA':
            res = minimize(self.expectation, x0, method='COBYLA',
                           options={'maxiter': maxiter, 'rhobeg': 0.3})
        else:
            res = minimize(self.gradient, x0, jac=True, method=self.method,
                           options={'maxiter': maxiter})
        return res.x, float(res.fun), int(res.nfev)

    # -- metrics ----------------------------------------------------------------
    def metrics(self, psi):
        """P_opt, P_feasible and approximation ratio (as prog_qaoa.metrics)."""
        probs = np.abs(psi) ** 2
        p_feas = float(probs.sum())
        probs = probs / p_feas
        best, worst = self.objective.min(), self.objective.max()
        cond = float(np.sum(probs * self.objective))
        ratio = (worst - cond) / (worst - best) if worst > best else 1.0
        return {'P_opt': float(probs[self.optimal].sum()), 'P_feasible': p_feas,
                'approx_ratio': ratio}
