"""Compare X mixer + penalty, GM-QAOA, IF-QAOA and Prog-QAOA (X / Grover) with the protocol of the
IF-QAOA paper (Bucher et al., Sec. V and App. C).

Per instance and method:
  * depths p in P_LIST, optimised one after another with L-BFGS and exact
    (adjoint) gradients, start gamma = beta = 0.1, linear interpolation of
    the angles to the next p, at most 100 iterations per p;
  * weights: every objective min-max normalised over the feasible schedules,
    mu = (1/3, 1/3, 1/3) for C, W, O and lambda_D = 1 for D, i.e. raw weights
    w = (mu, lambda_D) / span (`--weights file`: the fixed weights 1/0/100/100
    stored in the instance files, as in the earlier runs);
  * cost scaled so that its range equals the range of the mixer spectrum
    (paper: max - min of the cost = 2N for the X mixer);
  * X mixer: penalty weight chosen as in the paper, so that the lowest
    infeasible QUBO energy equals the second-lowest feasible one;
  * metrics: P* (probability of an optimal schedule), P(feasible), RAAR
    (random-adjusted approximation ratio on the indicator cost
    h = 1(z) (F - F_ub) / (F_ub - F_min), random = uniform over all 2^N
    bit strings), shots = log 0.01 / log(1 - P*), and
    TTS_p = L(p) * shots with L(p) = L_init + p L_layer the cost of the
    circuit (see `resources`), in three variants:
      TTS_depth  circuit layers (depth), as in the paper (circuit layer operations),
      TTS        CNOT count,
      TTS_gates  all gates (CNOT + single-qubit).

X mixer, GM-QAOA and IF-QAOA use the one-hot encoding (n*k*T qubits);
Prog-QAOA (examples/prog_qaoa) the binary encoding, n*T*ceil(log2 k) data
qubits plus ancillas for the programs. N in the results is always the
problem size n*k*T, the column `qubits` the data qubits of the circuit.
Prog-QAOA (X): |+>, X mixer, ramp/domain violations as penalty programs
(lambda by the same rule); Prog-QAOA (Grover): uniform superposition of
the ramp-feasible schedules and Grover mixer.
The statevector runs on the GPU when cupy is installed (xp = cupy).

Usage (from examples/benchmarks/):
    python paper_compare.py n2_k3_T2 n2_k4_T2 n2_k5_T2 n2_k6_T2
    python paper_compare.py n2_k3_T2 --limit 3 --p-list 1 2 3      # quick test
    python paper_compare.py n2_k3_T2 n2_k4_T2 n2_k5_T2 --sample 15  # 15 random instances per size
    python paper_compare.py n2_k6_T2 --sample 3 --methods "X mixer + penalty" --shard 0/3 --output part0.csv
                         # one of 3 processes for the slow X mixer, each with its own file
    python paper_compare.py --update-resources --weights file --output paper_results.csv
                         # recompute depth / CNOT / gate counts and all TTS of an existing file
Results are appended to paper_results_norm.csv (paper_results.csv with --weights file); finished (instance, method)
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
MU = (1 / 3, 1 / 3, 1 / 3)          # C, W, O on the normalised scale
LAMBDA_D = 1.0                      # D on the normalised scale
WEIGHTS = 'norm'                    # 'norm' or 'file' (set from --weights)
METHODS = ['X mixer + penalty', 'GM-QAOA', 'IF-QAOA', 'Prog-QAOA (X)', 'Prog-QAOA (Grover)']
FIELDS = ['size', 'N', 'qubits', 'instance', 'method', 'p', 'P_opt', 'P_feasible', 'RAAR',
          'shots', 'L_init', 'L_layer', 'L', 'TTS', 'D_init', 'D_layer', 'D', 'TTS_depth',
          'G_init', 'G_layer', 'G', 'TTS_gates', 'iterations', 'seconds']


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
def normalised_weights(inst, mu=MU, lambda_d=LAMBDA_D):
    """Raw weights of mu_C C~ + mu_W W~ + mu_O O~ + lambda_D D~, every term
    min-max normalised over the feasible schedules: w = (mu, lambda_D) / span."""
    d = ifq.build_if_diagonal(inst, [1, 1, 1, 1])
    span = d.term_hi - d.term_lo
    w = np.where(span > 0, np.r_[mu, lambda_d] / np.where(span > 0, span, 1), 0.0)
    return [float(x) for x in w]


def load(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    inst = RedispatchInstance(**data['instance'])
    if WEIGHTS == 'file':
        return inst, list(next(iter(data['weights'].values())))
    return inst, normalised_weights(inst)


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


RUNNERS = {'X mixer + penalty': run_xmixer, 'GM-QAOA': run_gm, 'IF-QAOA': run_if,
           'Prog-QAOA (X)': run_prog_x, 'Prog-QAOA (Grover)': run_prog_grover}


# ---------------------------------------------------------------------------
# Resources: CNOTs of the initial state and of one layer (cost + mixer)
# ---------------------------------------------------------------------------
_GM_CACHE = {}


def _measure(fn):
    """CNOTs, all gates and depth of fn() decomposed into CNOT + single-qubit gates.
    Depth = circuit layers: gates on disjoint qubits share a layer (all-to-all
    connectivity, as in App. C of the paper)."""
    import gm_state_prep as gsp
    cnot, single, depth = gsp.count(gsp.decompose(fn))
    return dict(cnot=cnot, gates=cnot + single, depth=depth)


def _add(*parts):
    """Blocks executed one after another: counts and depths add up."""
    return {k: sum(p[k] for p in parts) for k in ('cnot', 'gates', 'depth')}


def _diagonal(terms):
    """exp(-i gamma sum_S c_S Z_S) as RZ / MultiRZ gates. The terms commute, so they
    are ordered in rounds of disjoint supports (greedy, longest first); terms of one
    round then run in parallel."""
    import pennylane as qml
    rounds = []
    for wires in sorted((tuple(s) for s in terms), key=len, reverse=True):
        for r in rounds:
            if r[0].isdisjoint(wires):
                r[0].update(wires)
                r[1].append(wires)
                break
        else:
            rounds.append([set(wires), [wires]])

    def fn():
        for _, ws in rounds:
            for wires in ws:
                if len(wires) == 1:
                    qml.RZ(0.3, wires=wires[0])
                else:
                    qml.MultiRZ(0.3, wires=list(wires))
    return fn


def resources(method, inst, w, d, Q=None):
    """Initial state and one layer (cost + mixer), each as dict(cnot, gates, depth),
    decomposed into CNOT + single-qubit gates (MultiRZ: CNOT ladder, 2(|S|-1) CNOTs).
    X mixer: |+>, RZ / ZZ terms of the QUBO, RX mixer.
    IF-QAOA: W state per block (CRY + CNOT cascade), Pauli-Z terms of the masked
             diagonal on one-hot strings, XY ring mixer as one Trotter step (IsingXY).
    GM-QAOA: gm_state_prep.py (path-counting state preparation A, Grover mixer
             A^dagger, multi-controlled phase, A; local cost terms without indicator).
    Prog-QAOA: examples/prog_qaoa/resources.py, full circuit incl. ancillas
             (programs compute / phase / uncompute) decomposed by PennyLane."""
    import pennylane as qml
    n, k, T = inst.n, inst.k, inst.T
    m, N = n * T, n * k * T
    if method == 'X mixer + penalty':
        Qs = np.triu(Q + Q.T, 1)
        tol = 1e-12 * np.abs(Qs).max()
        terms = [(i,) for i in range(N)] + [(i, j) for i, j in zip(*np.nonzero(np.abs(Qs) > tol))]
        init = _measure(lambda: [qml.Hadamard(q) for q in range(N)])
        mix = _measure(lambda: [qml.RX(0.3, wires=q) for q in range(N)])
        return init, _add(_measure(_diagonal(terms)), mix)
    if method.startswith('Prog-QAOA'):
        from programs import RedispatchPrograms
        from resources import prog_resources
        rows, _, _ = prog_resources(RedispatchPrograms(inst, w, 'x' if '(X)' in method else 'grover'))
        pick = lambda c: dict(cnot=c['cnot'], gates=c['gates'], depth=c['depth'])
        return pick(rows[0][2]), pick(rows[-1][2])
    if method == 'IF-QAOA':
        from if_qaoa_pennylane import onehot_z_terms, w_state, xy_ring_mixer
        _, terms = onehot_z_terms(d.h, k, m)
        blocks = [list(range(b * k, (b + 1) * k)) for b in range(m)]
        init = _measure(lambda: [w_state(b) for b in blocks])
        mix = _measure(lambda: [xy_ring_mixer(0.3, b, mixer='trotter') for b in blocks])
        return init, _add(_measure(_diagonal([wires for wires, _ in terms])), mix)
    import gm_state_prep as gsp
    key = (n, k, T)
    if key not in _GM_CACHE:
        prep = lambda: gsp.prep_onehot_path(n, k, T)
        _GM_CACHE[key] = (_measure(prep),
                          _measure(lambda: gsp.grover_mixer(0.7, prep, list(range(N)))))
    init, mix = _GM_CACHE[key]
    terms, _ = gsp.gm_cost_terms(gsp.local_pieces(inst, w, d), k)
    return init, _add(_measure(_diagonal(terms)), mix)


def qubits(method, inst):
    """Qubits of the circuit: one-hot n k T, or binary n T ceil(log2 k) data qubits (Prog-QAOA)."""
    if method.startswith('Prog-QAOA'):
        return inst.n * inst.T * max(1, int(np.ceil(np.log2(inst.k))))
    return inst.n * inst.k * inst.T


def sample_files(files, k, seed=0):
    """k random instance files: the first k of one fixed shuffle (seeded), so the
    sample of 5 is part of the sample of 15. Also used by the notebook."""
    order = sorted(files)
    random.Random(seed).shuffle(order)
    return sorted(order[:k])


def cost_columns(init, layer, p, shots):
    """L (CNOT), D (depth) and G (all gates) at depth p, and the TTS of each."""
    out = {}
    for pre, key, tts in (('L', 'cnot', 'TTS'), ('D', 'depth', 'TTS_depth'), ('G', 'gates', 'TTS_gates')):
        total = init[key] + p * layer[key]
        out.update({f'{pre}_init': init[key], f'{pre}_layer': layer[key], pre: total, tts: total * shots})
    return out


def update_resources(output):
    """Recompute the resource columns and all TTS of an existing result file
    (needs the instance files of benchmarks/; P*, RAAR and shots are kept)."""
    with output.open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    cache = {}
    for r in rows:
        key = (r['instance'], r['method'])
        if key not in cache:
            inst, w = load(HERE / f"{r['instance']}.json")
            d = reference(inst, w)[0]
            Q = penalty_qubo(inst, w)[0] if r['method'] == 'X mixer + penalty' else None
            cache[key] = resources(r['method'], inst, w, d, Q)
            print(f"{r['instance']:22s} {r['method']:19s} depth {cache[key][0]['depth']} + p * "
                  f"{cache[key][1]['depth']}", flush=True)
        r.update(cost_columns(*cache[key], int(r['p']), float(r['shots'])))
        r['qubits'] = r.get('qubits') or r['N']
    with output.open('w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, restval='', extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rows)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sizes', nargs='*', help='benchmark folders, e.g. n2_k3_T2')
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    ap.add_argument('--p-list', type=int, nargs='+', default=P_LIST)
    ap.add_argument('--limit', type=int, help='first instances per size only')
    ap.add_argument('--sample', type=int, help='random instances per size, same draw for every size count')
    ap.add_argument('--sample-seed', type=int, default=0, help='seed for --sample')
    ap.add_argument('--shard', help='I/K: only every K-th instance from the I-th on (K processes, I = 0..K-1)')
    ap.add_argument('--weights', choices=['norm', 'file'], default='norm',
                    help='norm: normalised, mu = 1/3 each, lambda_D = 1 (default); '
                         'file: fixed weights of the instance files (1/0/100/100)')
    ap.add_argument('--output', type=Path, help='result file (default paper_results_norm.csv, '
                                                 'paper_results.csv with --weights file)')
    ap.add_argument('--update-resources', action='store_true',
                    help='recompute depth / CNOT / gate counts and TTS of --output, then exit')
    args = ap.parse_args()
    global WEIGHTS
    WEIGHTS = args.weights
    if args.output is None:
        args.output = HERE / ('paper_results.csv' if WEIGHTS == 'file' else 'paper_results_norm.csv')
    if args.update_resources:
        update_resources(args.output)
        return
    print('backend:', BACKEND, flush=True)

    done = set()
    if args.output.exists():
        with args.output.open(encoding='utf-8') as f:
            old = list(csv.DictReader(f))
        done = {(r['instance'], r['method']) for r in old}
        if old and set(old[0]) != set(FIELDS):       # file from an older version: add columns
            print('older result file: computing depth / gate counts for its rows', flush=True)
            update_resources(args.output)
    new = not args.output.exists()
    with args.output.open('a', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for size in args.sizes:
            files = sorted((HERE / size).glob('seed_*.json'))[:args.limit]
            if args.sample:
                files = sample_files(files, args.sample, args.sample_seed)
            if args.shard:
                i, n_shards = map(int, args.shard.split('/'))
                files = files[i::n_shards]
            for path in files:
                inst, w = load(path)
                N = inst.n * inst.k * inst.T
                d, opt, h_rand = reference(inst, w)
                name = f'{size}/{path.stem}'
                for method in args.methods:
                    if (name, method) in done:
                        continue
                    Q = penalty_qubo(inst, w)[0] if method == 'X mixer + penalty' else None
                    res = resources(method, inst, w, d, Q)
                    rows = []
                    for p, met, nit, sec in RUNNERS[method](inst, w, d, opt, h_rand, args.p_list):
                        rows.append(dict(size=size, N=N, qubits=qubits(method, inst), instance=name, method=method, p=p,
                                         **cost_columns(*res, p, met['shots']),
                                         iterations=nit, seconds=round(sec, 3), **met))
                    wr.writerows(rows)                  # whole method at once: resumable
                    f.flush()
                    best = min(rows, key=lambda r: r['TTS_depth'])
                    print(f'{name:22s} {method:19s} P*(p={args.p_list[-1]})={rows[-1]["P_opt"]:.3f} '
                          f'RAAR={rows[-1]["RAAR"]:.3f} TTS*(depth)={best["TTS_depth"]:.3g} (p={best["p"]}) '
                          f'{sum(r["seconds"] for r in rows):.0f}s',
                          flush=True)


if __name__ == '__main__':
    main()
