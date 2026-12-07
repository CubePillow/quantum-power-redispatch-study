"""Compare X mixer + penalty, GM-QAOA and IF-QAOA with the protocol of the
IF-QAOA paper (Bucher et al., Sec. V and App. C).

Per instance and method:
  * depths p in P_LIST, optimised one after another with L-BFGS and exact
    (adjoint) gradients, start gamma = beta = 0.1, linear interpolation of
    the angles to the next p, at most 100 iterations per p;
  * cost scaled so that its range equals the range of the mixer spectrum
    (paper: max - min of the cost = 2N for the X mixer);
  * X mixer: penalty weight chosen as in the paper, so that the lowest
    infeasible QUBO energy equals the second-lowest feasible one;
  * metrics: P* (probability of an optimal schedule), P(feasible), RAAR
    (random-adjusted approximation ratio on the indicator cost
    h = 1(z) (F - F_ub) / (F_ub - F_min), random = uniform over all 2^N
    bit strings), shots = log 0.01 / log(1 - P*), and
    TTS_p = L(p) * shots with L(p) = CNOTs of the circuit
    (paper: circuit layer operations; here CNOT count, see `resources`).

All three methods use the one-hot encoding, so N = n*k*T qubits for all.
The statevector runs on the GPU when cupy is installed (xp = cupy).

Usage (from examples/benchmarks/):
    python paper_compare.py n2_k3_T2 n2_k3_T3 n3_k3_T2 n2_k5_T2
    python paper_compare.py n2_k3_T2 --limit 3 --p-list 1 2 3      # quick test
Results are appended to paper_results.csv; finished (instance, method)
pairs are skipped, so an interrupted run can simply be restarted.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent
sys.path.insert(0, str(EXAMPLES))
sys.path.insert(0, str(EXAMPLES / 'qaoa_xmixer'))

from redispatch_instance import RedispatchInstance  # noqa: E402
from qubo_adapter import build_qubo  # noqa: E402
import qaoa_baseline as xm  # noqa: E402
import if_qaoa as ifq  # noqa: E402

try:
    import cupy as xp
    float(xp.full(4, 0.5j).sum().real)          # compiles a kernel: fails without CUDA headers
    to_np = xp.asnumpy
    BACKEND = 'GPU (cupy)'
except Exception:
    xp = np
    to_np = np.asarray
    BACKEND = 'CPU (numpy)'

P_LIST = [1, 2, 3, 4, 6, 8, 12, 16]
METHODS = ['X mixer + penalty', 'GM-QAOA', 'IF-QAOA']
FIELDS = ['size', 'N', 'instance', 'method', 'p', 'P_opt', 'P_feasible', 'RAAR',
          'shots', 'L_init', 'L_layer', 'L', 'TTS', 'iterations', 'seconds']


# ---------------------------------------------------------------------------
# Simulators: psi0, cost phase, mixer and its generator (for adjoint gradients)
# ---------------------------------------------------------------------------
class XMixerSim:
    """|+>^N, diagonal cost, exp(-i b sum_q X_q)."""

    def __init__(self, cost, N):
        self.N, self.c = N, xp.asarray(cost)
        self.psi0 = xp.full(2 ** N, 2 ** (-N / 2), dtype=complex)

    def mix(self, psi, b):
        c, s = np.cos(b), -1j * np.sin(b)
        psi = psi.copy()
        for q in range(self.N):
            v = psi.reshape(-1, 2, 1 << q)
            a0, a1 = v[:, 0, :].copy(), v[:, 1, :].copy()
            v[:, 0, :] = c * a0 + s * a1
            v[:, 1, :] = s * a0 + c * a1
        return psi

    def gen(self, psi):                              # sum_q X_q |psi>
        out = xp.zeros_like(psi)
        for q in range(self.N):
            out += psi.reshape(-1, 2, 1 << q)[:, ::-1, :].reshape(-1)
        return out


class OneHotSim:
    """IF-QAOA: W state per block, XY ring mixer per block (k^m amplitudes)."""

    def __init__(self, cost, k, m):
        self.k, self.m, self.c = k, m, xp.asarray(cost)
        self.A = ifq.ring_xy_generator(k)
        self.Ax = xp.asarray(self.A)
        self.psi0 = xp.full(k ** m, k ** (-m / 2), dtype=complex)

    def _apply(self, M, psi):
        psi = psi.reshape((self.k,) * self.m)
        for ax in range(self.m):
            psi = xp.moveaxis(xp.tensordot(M, psi, axes=([1], [ax])), 0, ax)
        return psi.reshape(-1)

    def mix(self, psi, b):
        return self._apply(xp.asarray(expm(-1j * b * self.A)), psi)

    def gen(self, psi):                              # sum over blocks of A
        out = xp.zeros_like(psi)
        for ax in range(self.m):
            t = psi.reshape((self.k,) * self.m)
            out += xp.moveaxis(xp.tensordot(self.Ax, t, axes=([1], [ax])), 0, ax).reshape(-1)
        return out


class GroverSim:
    """GM-QAOA: |F> on the feasible set, exp(-i b |F><F|)."""

    def __init__(self, cost):
        self.c = xp.asarray(cost)
        self.size = len(cost)
        self.psi0 = xp.full(self.size, self.size ** -0.5, dtype=complex)

    def mix(self, psi, b):
        return psi - (1 - np.exp(-1j * b)) * psi.sum() / self.size

    def gen(self, psi):
        return xp.full_like(psi, psi.sum() / self.size)


def state(sim, angles):
    p = len(angles) // 2
    psi = sim.psi0.copy()
    for g, b in zip(angles[:p], angles[p:]):
        psi = sim.mix(psi * xp.exp(-1j * g * sim.c), b)
    return psi


def energy_and_grad(angles, sim):
    """<psi|C|psi> and its exact gradient (adjoint method)."""
    p = len(angles) // 2
    gam, bet = angles[:p], angles[p:]
    phi = state(sim, angles)
    lam = sim.c * phi
    E = float(xp.vdot(phi, lam).real)
    dg, db = np.zeros(p), np.zeros(p)
    for j in range(p - 1, -1, -1):
        db[j] = 2 * float(xp.vdot(lam, sim.gen(phi)).imag)
        phi, lam = sim.mix(phi, -bet[j]), sim.mix(lam, -bet[j])
        dg[j] = 2 * float(xp.vdot(lam, sim.c * phi).imag)
        u = xp.exp(1j * gam[j] * sim.c)
        phi, lam = phi * u, lam * u
    return E, np.concatenate([dg, db])


def optimise(sim, p_list, maxiter=100):
    """Paper protocol: p in p_list one after another, start 0.1, linear interpolation."""
    x, prev = None, None
    for p in p_list:
        if prev is None:
            x0 = np.full(2 * p, 0.1)
        else:
            q = len(prev) // 2
            old = np.linspace(0, 1, q) if q > 1 else np.array([0.0])
            new = np.linspace(0, 1, p)
            g = np.interp(new, old, prev[:q]) if q > 1 else np.full(p, prev[0])
            b = np.interp(new, old, prev[q:]) if q > 1 else np.full(p, prev[q])
            x0 = np.concatenate([g, b])
        t = time.time()
        res = minimize(energy_and_grad, x0, args=(sim,), jac=True, method='L-BFGS-B',
                       options={'maxiter': maxiter})
        prev = res.x
        yield p, res.x, res.nit, time.time() - t


# ---------------------------------------------------------------------------
# Instance data shared by all methods
# ---------------------------------------------------------------------------
def load(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    return RedispatchInstance(**data['instance']), list(next(iter(data['weights'].values())))


def reference(inst, w):
    """Indicator cost h on all k^m schedules, optimum mask, random average over 2^N."""
    d = ifq.build_if_diagonal(inst, w)
    opt = d.feasible & np.isclose(d.F, d.F_min, rtol=1e-9, atol=1e-9)
    N = inst.n * inst.k * inst.T
    h_rand = d.h[d.feasible].sum() / 2 ** N         # infeasible bit strings have h = 0
    return d, opt, h_rand


def metrics(probs_sched, p_feasible, d, opt, h_rand):
    p_opt = float(probs_sched[opt].sum())
    exp_h = float(probs_sched[d.feasible] @ d.h[d.feasible])
    raar = (h_rand - exp_h) / (h_rand - d.h[d.feasible].min())
    shots = 1.0 if p_opt >= 1 - 1e-12 else (np.inf if p_opt <= 0 else
                                             np.log(0.01) / np.log(1 - p_opt))
    return dict(P_opt=p_opt, P_feasible=p_feasible, RAAR=raar, shots=shots)


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------
def penalty_qubo(inst, w, iters=60):
    """QUBO with lambda as in the paper: lowest infeasible energy = second-lowest feasible."""
    N = inst.n * inst.k * inst.T
    bits = xm.all_bits(N)
    feasible, _ = xm.exact_reference(inst, w)
    Q0, Q_obj, rq = build_qubo(inst, w, 1.0)
    a_min = rq.qubo_adjacent[rq.qubo_adjacent > 0]
    ratio = 1.0 / a_min.min() if a_min.size else 0.0
    e_obj = xm.energies(Q_obj, bits)
    e_pen = xm.energies(rq.qubo_one_hot + ratio * rq.qubo_adjacent, bits)
    # the QUBO drops the constant of (sum x - 1)^2: shift so that feasible strings have 0
    shift = e_pen[feasible]
    assert np.ptp(shift) < 1e-9 * max(1.0, abs(shift).max()), 'penalty not constant on feasible set'
    e_pen = e_pen - shift[0]
    assert e_pen[~feasible].min() > 0, 'an infeasible bit string has no penalty'
    feas_e = np.unique(np.round(e_obj[feasible], 9))
    target = feas_e[1] if len(feas_e) > 1 else feas_e[0] + 1.0
    lo, hi = 0.0, 1.0
    while (e_obj[~feasible] + hi * e_pen[~feasible]).min() < target:
        hi *= 2
    for _ in range(iters):                            # bisection on lambda
        mid = (lo + hi) / 2
        if (e_obj[~feasible] + mid * e_pen[~feasible]).min() < target:
            lo = mid
        else:
            hi = mid
    lam = hi
    Q = Q_obj + lam * (rq.qubo_one_hot + ratio * rq.qubo_adjacent)
    return Q, e_obj + lam * e_pen, feasible, bits


def scale_to(cost, width):
    """Shift/scale so that max - min = width (paper: matches the mixer spectrum)."""
    span = cost.max() - cost.min()
    return (cost - cost.min()) * (width / span if span > 0 else 1.0)


def ring_width(k):
    ev = np.linalg.eigvalsh(ifq.ring_xy_generator(k))
    return ev.max() - ev.min()


def run_xmixer(inst, w, d, opt, h_rand, p_list):
    N = inst.n * inst.k * inst.T
    Q, energies, feasible, bits = penalty_qubo(inst, w)
    sim = XMixerSim(scale_to(energies, 2 * N), N)
    # bit string s -> schedule index (only for one-hot strings)
    powers = 1 << np.arange(N)
    sched_of = np.full(2 ** N, -1)
    for idx, z in enumerate(d.states):
        x = np.eye(inst.k, dtype=int)[z].ravel()
        sched_of[int(x @ powers)] = idx
    valid = sched_of >= 0
    for p, angles, nit, sec in optimise(sim, p_list):
        pr = to_np(xp.abs(state(sim, angles)) ** 2)
        ps = np.bincount(sched_of[valid], weights=pr[valid], minlength=len(d.F))
        yield p, metrics(ps, float(ps[d.feasible].sum()), d, opt, h_rand), nit, sec


def run_if(inst, w, d, opt, h_rand, p_list):
    m = inst.n * inst.T
    sim = OneHotSim(scale_to(d.h, m * ring_width(inst.k)), inst.k, m)
    for p, angles, nit, sec in optimise(sim, p_list):
        ps = to_np(xp.abs(state(sim, angles)) ** 2)
        yield p, metrics(ps, float(ps[d.feasible].sum()), d, opt, h_rand), nit, sec


def run_gm(inst, w, d, opt, h_rand, p_list):
    idx = np.flatnonzero(d.feasible)
    sim = GroverSim(scale_to(d.h[idx], 1.0))
    for p, angles, nit, sec in optimise(sim, p_list):
        ps = np.zeros(len(d.F))
        ps[idx] = to_np(xp.abs(state(sim, angles)) ** 2)
        yield p, metrics(ps, float(ps[d.feasible].sum()), d, opt, h_rand), nit, sec


RUNNERS = {'X mixer + penalty': run_xmixer, 'GM-QAOA': run_gm, 'IF-QAOA': run_if}


# ---------------------------------------------------------------------------
# Resources: CNOTs of the initial state and of one layer (cost + mixer)
# ---------------------------------------------------------------------------
_GM_CACHE = {}


def resources(method, inst, w, d, Q=None):
    """(L_init, L_layer) in CNOTs, MultiRZ as a CNOT ladder (2(|S|-1) CNOT).
    X mixer: ZZ terms of the QUBO, RX mixer (no CNOT), |+> (no CNOT).
    IF-QAOA: Pauli-Z terms of the masked diagonal on one-hot strings, XY ring
             mixer as one Trotter step (IsingXY = 2 CNOT per ring edge),
             W state per block (k-1 CRY + k-1 CNOT = 3(k-1) CNOT).
    GM-QAOA: gm_state_prep.py (path-counting state preparation A, Grover mixer
             2A + multi-controlled phase, local cost terms without indicator)."""
    n, k, T = inst.n, inst.k, inst.T
    m, N = n * T, n * k * T
    if method == 'X mixer + penalty':
        Qs = np.triu(Q + Q.T, 1)
        zz = int((np.abs(Qs) > 1e-12 * np.abs(Qs).max()).sum())
        return 0, 2 * zz
    if method == 'IF-QAOA':
        from if_qaoa_pennylane import onehot_z_terms, cost_cnot_estimate, ring_pairs
        _, terms = onehot_z_terms(d.h, k, m)
        return m * 3 * (k - 1), cost_cnot_estimate(terms) + m * 2 * len(ring_pairs(k))
    import gm_state_prep as gsp
    key = (n, k, T)
    if key not in _GM_CACHE:
        prep = lambda: gsp.prep_onehot_path(n, k, T)
        a = gsp.count(gsp.decompose(prep))[0]
        mix = gsp.count(gsp.decompose(lambda: gsp.grover_mixer(0.7, prep, list(range(N)))))[0]
        _GM_CACHE[key] = (a, mix)
    a, mix = _GM_CACHE[key]
    terms, _ = gsp.gm_cost_terms(gsp.local_pieces(inst, w, d), k)
    return a, gsp.z_cnots(terms) + mix


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sizes', nargs='+', help='benchmark folders, e.g. n2_k3_T2')
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    ap.add_argument('--p-list', type=int, nargs='+', default=P_LIST)
    ap.add_argument('--limit', type=int, help='first instances per size only')
    ap.add_argument('--output', type=Path, default=HERE / 'paper_results.csv')
    args = ap.parse_args()
    print('backend:', BACKEND, flush=True)

    done = set()
    if args.output.exists():
        with args.output.open(encoding='utf-8') as f:
            done = {(r['instance'], r['method']) for r in csv.DictReader(f)}
    new = not args.output.exists()
    with args.output.open('a', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for size in args.sizes:
            files = sorted((HERE / size).glob('seed_*.json'))[:args.limit]
            for path in files:
                inst, w = load(path)
                N = inst.n * inst.k * inst.T
                d, opt, h_rand = reference(inst, w)
                name = f'{size}/{path.stem}'
                for method in args.methods:
                    if (name, method) in done:
                        continue
                    Q = penalty_qubo(inst, w)[0] if method == 'X mixer + penalty' else None
                    L0, Ll = resources(method, inst, w, d, Q)
                    rows = []
                    for p, met, nit, sec in RUNNERS[method](inst, w, d, opt, h_rand, args.p_list):
                        L = L0 + p * Ll
                        rows.append(dict(size=size, N=N, instance=name, method=method, p=p,
                                         L_init=L0, L_layer=Ll, L=L, TTS=L * met['shots'],
                                         iterations=nit, seconds=round(sec, 3), **met))
                    wr.writerows(rows)                  # whole method at once: resumable
                    f.flush()
                    best = min(rows, key=lambda r: r['TTS'])
                    print(f'{name:22s} {method:18s} P*(p={args.p_list[-1]})={rows[-1]["P_opt"]:.3f} '
                          f'RAAR={rows[-1]["RAAR"]:.3f} TTS*={best["TTS"]:.3g} (p={best["p"]})',
                          flush=True)


if __name__ == '__main__':
    main()
