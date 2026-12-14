"""Compare X mixer + penalty, GM-QAOA, IF-QAOA and Prog-QAOA (X / Grover) with the protocol of the
IF-QAOA paper (Bucher et al., Sec. V and App. C), plus GM-QAOA and IF-QAOA with the
log-transformed objective ('(log)', docs/if-qaoa.md section 11).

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

X mixer, GM-QAOA and IF-QAOA use the one-hot encoding (n*k*T qubits);
Prog-QAOA (examples/prog_qaoa) the binary encoding, n*T*ceil(log2 k) data
qubits plus ancillas for the programs. N in the results is always the
problem size n*k*T, the column `qubits` the data qubits of the circuit.
Prog-QAOA (X): |+>, X mixer, ramp/domain violations as penalty programs
(lambda by the same rule); Prog-QAOA (Grover): uniform superposition of
the ramp-feasible schedules and Grover mixer.
The statevector runs on the GPU when cupy is installed (xp = cupy).

Usage (from examples/benchmarks/):
    python paper_compare.py n2_k3_T2 n2_k3_T3 n2_k5_T2
    python paper_compare.py n2_k3_T2 --limit 3 --p-list 1 2 3      # quick test
    python paper_compare.py n2_k3_T2 n2_k3_T3 n2_k5_T2 --sample 5  # 5 random instances per size
Results are appended to paper_results.csv; finished (instance, method)
pairs are skipped, so an interrupted run can simply be restarted.
"""
import argparse
import random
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
sys.path.insert(0, str(EXAMPLES / 'prog_qaoa'))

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
METHODS = ['X mixer + penalty', 'GM-QAOA', 'IF-QAOA', 'Prog-QAOA (X)', 'Prog-QAOA (Grover)',
           'GM-QAOA (log)', 'IF-QAOA (log)']
# (log): the angles are optimised on the log-transformed objective
# log(F - F_lb + eps), F_lb = 0 (if_qaoa.build_if_diagonal(norm='log0'); docs/if-qaoa.md
# section 11). Same optimum, so P*, P(feasible) and RAAR are evaluated on the raw h
# like for every other method.
FIELDS = ['size', 'N', 'qubits', 'instance', 'method', 'p', 'P_opt', 'P_feasible', 'RAAR',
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
def paper_lambda(e_obj, e_pen, feasible, iters=60):
    """Smallest lambda with min over infeasible of e_obj + lambda e_pen = second-lowest feasible e_obj."""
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
    return hi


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
    lam = paper_lambda(e_obj, e_pen, feasible, iters)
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


def log_diagonal(inst, w, d):
    """IF diagonal of log(F - 0 + eps); checks that the optimum is the same as for d."""
    dl = ifq.build_if_diagonal(inst, w, norm='log0')
    assert np.array_equal(dl.feasible, d.feasible)
    assert np.array_equal(dl.feasible & np.isclose(dl.F, dl.F_min, rtol=1e-9, atol=1e-9),
                          d.feasible & np.isclose(d.F, d.F_min, rtol=1e-9, atol=1e-9))
    return dl


def run_if(inst, w, d, opt, h_rand, p_list, cost_d=None):
    """cost_d: diagonal used for the optimisation (default d; log variant: log_diagonal)."""
    m = inst.n * inst.T
    c = (d if cost_d is None else cost_d).h
    sim = OneHotSim(scale_to(c, m * ring_width(inst.k)), inst.k, m)
    for p, angles, nit, sec in optimise(sim, p_list):
        ps = to_np(xp.abs(state(sim, angles)) ** 2)
        yield p, metrics(ps, float(ps[d.feasible].sum()), d, opt, h_rand), nit, sec


def run_gm(inst, w, d, opt, h_rand, p_list, cost_d=None):
    idx = np.flatnonzero(d.feasible)
    c = (d if cost_d is None else cost_d).h
    sim = GroverSim(scale_to(c[idx], 1.0))
    for p, angles, nit, sec in optimise(sim, p_list):
        ps = np.zeros(len(d.F))
        ps[idx] = to_np(xp.abs(state(sim, angles)) ** 2)
        yield p, metrics(ps, float(ps[d.feasible].sum()), d, opt, h_rand), nit, sec


def prog_setup(inst, w, variant):
    """Prog-QAOA programs (binary encoding, examples/prog_qaoa) and, for every
    data basis state, its schedule index in d (-1 if a register holds z >= k)."""
    from programs import RedispatchPrograms
    progs = RedispatchPrograms(inst, w, variant)
    Z = progs.layout.all_registers()
    valid = np.all(Z < inst.k, axis=1)
    powers = inst.k ** np.arange(Z.shape[1] - 1, -1, -1)
    sched_of = np.where(valid, np.where(valid[:, None], Z, 0) @ powers, -1)
    return progs, Z, sched_of


def run_prog_x(inst, w, d, opt, h_rand, p_list):
    """|+> on the binary data qubits, X mixer, ramp/domain violations as penalty programs."""
    progs, Z, sched_of = prog_setup(inst, w, 'x')
    t = progs.terms(Z)
    e_obj, viol = progs.objective(Z), t['ramp'] + t['domain']
    feasible = viol == 0
    assert np.array_equal(feasible, (sched_of >= 0) & d.feasible[np.maximum(sched_of, 0)])
    lam = paper_lambda(e_obj, viol, feasible)
    Nb = progs.layout.n_data
    sim = XMixerSim(scale_to(e_obj + lam * viol, 2 * Nb), Nb)
    valid = sched_of >= 0
    for p, angles, nit, sec in optimise(sim, p_list):
        pr = to_np(xp.abs(state(sim, angles)) ** 2)
        ps = np.bincount(sched_of[valid], weights=pr[valid], minlength=len(d.F))
        yield p, metrics(ps, float(ps[d.feasible].sum()), d, opt, h_rand), nit, sec


def run_prog_grover(inst, w, d, opt, h_rand, p_list):
    """Uniform superposition of ramp-feasible schedules (binary), Grover mixer."""
    from mixers import feasible_state
    progs, Z, sched_of = prog_setup(inst, w, 'grover')
    idx = np.flatnonzero(np.abs(feasible_state(progs.layout)) > 1e-12)
    assert np.array_equal(np.sort(sched_of[idx]), np.flatnonzero(d.feasible))
    sim = GroverSim(scale_to(progs.objective(Z[idx]), 1.0))
    for p, angles, nit, sec in optimise(sim, p_list):
        ps = np.zeros(len(d.F))
        ps[sched_of[idx]] = to_np(xp.abs(state(sim, angles)) ** 2)
        yield p, metrics(ps, float(ps[d.feasible].sum()), d, opt, h_rand), nit, sec


def run_if_log(inst, w, d, opt, h_rand, p_list):
    yield from run_if(inst, w, d, opt, h_rand, p_list, log_diagonal(inst, w, d))


def run_gm_log(inst, w, d, opt, h_rand, p_list):
    yield from run_gm(inst, w, d, opt, h_rand, p_list, log_diagonal(inst, w, d))


RUNNERS = {'X mixer + penalty': run_xmixer, 'GM-QAOA': run_gm, 'IF-QAOA': run_if,
           'Prog-QAOA (X)': run_prog_x, 'Prog-QAOA (Grover)': run_prog_grover,
           'GM-QAOA (log)': run_gm_log, 'IF-QAOA (log)': run_if_log}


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
             2A + multi-controlled phase, local cost terms without indicator).
    Prog-QAOA: examples/prog_qaoa/resources.py, full circuit incl. ancillas
             (programs compute / phase / uncompute) decomposed by PennyLane.
    IF-QAOA (log): as IF-QAOA, Pauli-Z terms of the masked log diagonal (the
             masked diagonal couples all blocks anyway, so the log costs little extra).
    GM-QAOA (log): as GM-QAOA, but log F does not split into local pieces: the
             cost layer is the Pauli-Z expansion of log F on all one-hot strings
             (onehot_z_terms, up to (k+1)^(nT) terms), no indicator."""
    n, k, T = inst.n, inst.k, inst.T
    m, N = n * T, n * k * T
    if method == 'X mixer + penalty':
        Qs = np.triu(Q + Q.T, 1)
        zz = int((np.abs(Qs) > 1e-12 * np.abs(Qs).max()).sum())
        return 0, 2 * zz
    if method.startswith('Prog-QAOA'):
        from programs import RedispatchPrograms
        from resources import prog_resources
        rows, _, _ = prog_resources(RedispatchPrograms(inst, w, 'x' if '(X)' in method else 'grover'))
        return rows[0][2]['cnot'], rows[-1][2]['cnot']
    if method in ('IF-QAOA', 'IF-QAOA (log)'):
        from if_qaoa_pennylane import onehot_z_terms, cost_cnot_estimate, ring_pairs
        dd = d if method == 'IF-QAOA' else log_diagonal(inst, w, d)
        _, terms = onehot_z_terms(dd.h, k, m)
        return m * 3 * (k - 1), cost_cnot_estimate(terms) + m * 2 * len(ring_pairs(k))
    import gm_state_prep as gsp
    key = (n, k, T)
    if key not in _GM_CACHE:
        prep = lambda: gsp.prep_onehot_path(n, k, T)
        a = gsp.count(gsp.decompose(prep))[0]
        mix = gsp.count(gsp.decompose(lambda: gsp.grover_mixer(0.7, prep, list(range(N)))))[0]
        _GM_CACHE[key] = (a, mix)
    a, mix = _GM_CACHE[key]
    if method == 'GM-QAOA (log)':
        from if_qaoa_pennylane import onehot_z_terms, cost_cnot_estimate
        dl = log_diagonal(inst, w, d)
        _, terms = onehot_z_terms(dl.F, k, m)        # log F on all one-hot strings, unmasked
        return a, cost_cnot_estimate(terms) + mix
    terms, _ = gsp.gm_cost_terms(gsp.local_pieces(inst, w, d), k)
    return a, gsp.z_cnots(terms) + mix


def qubits(method, inst):
    """Qubits of the circuit: one-hot n k T, or binary n T ceil(log2 k) data qubits (Prog-QAOA)."""
    if method.startswith('Prog-QAOA'):
        return inst.n * inst.T * max(1, int(np.ceil(np.log2(inst.k))))
    return inst.n * inst.k * inst.T


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sizes', nargs='+', help='benchmark folders, e.g. n2_k3_T2')
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    ap.add_argument('--p-list', type=int, nargs='+', default=P_LIST)
    ap.add_argument('--limit', type=int, help='first instances per size only')
    ap.add_argument('--sample', type=int, help='random instances per size (quick sample)')
    ap.add_argument('--sample-seed', type=int, default=0, help='seed for --sample')
    ap.add_argument('--output', type=Path, default=HERE / 'paper_results.csv')
    args = ap.parse_args()
    print('backend:', BACKEND, flush=True)

    done = set()
    if args.output.exists():
        with args.output.open(encoding='utf-8') as f:
            old = list(csv.DictReader(f))
        done = {(r['instance'], r['method']) for r in old}
        if old and set(old[0]) != set(FIELDS):       # file from an older version: add columns
            with args.output.open('w', newline='', encoding='utf-8') as f:
                wr = csv.DictWriter(f, fieldnames=FIELDS, restval='')
                wr.writeheader()
                wr.writerows({**{k: r.get(k, '') for k in FIELDS},       # old files: one-hot only
                              'qubits': r.get('qubits') or r['N']} for r in old)
    new = not args.output.exists()
    with args.output.open('a', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for size in args.sizes:
            files = sorted((HERE / size).glob('seed_*.json'))[:args.limit]
            if args.sample:
                files = sorted(random.Random(args.sample_seed).sample(files, min(args.sample, len(files))))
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
                        rows.append(dict(size=size, N=N, qubits=qubits(method, inst), instance=name, method=method, p=p,
                                         L_init=L0, L_layer=Ll, L=L, TTS=L * met['shots'],
                                         iterations=nit, seconds=round(sec, 3), **met))
                    wr.writerows(rows)                  # whole method at once: resumable
                    f.flush()
                    best = min(rows, key=lambda r: r['TTS'])
                    print(f'{name:22s} {method:19s} P*(p={args.p_list[-1]})={rows[-1]["P_opt"]:.3f} '
                          f'RAAR={rows[-1]["RAAR"]:.3f} TTS*={best["TTS"]:.3g} (p={best["p"]}) '
                          f'{sum(r["seconds"] for r in rows):.0f}s',
                          flush=True)


if __name__ == '__main__':
    main()
