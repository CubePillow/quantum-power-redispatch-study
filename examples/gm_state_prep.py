"""Feasible-state preparation A|0> = |F> for GM-QAOA, and its circuit cost (PennyLane).

GM-QAOA needs a circuit A that prepares |F>, the uniform superposition of all
feasible schedules (one level per (t, a), ramp |z_{t+1,a} - z_{t,a}| <= 1).
The Grover mixer then costs two copies of A plus one multi-controlled phase:

    U_M(beta) = A X^N C^{N-1}P(-beta) X^N A^dagger.

gm_qaoa_qiskit_check.py used a generic StatePreparation on all qubits, whose
cost grows exponentially. This script compares four constructions of A:

  onehot-path     one-hot encoding (n*k*T qubits, as gm_qaoa.py), path counting
  binary-path     binary encoding (n*T*ceil(log2 k) qubits), path counting,
                  same construction as feasible_prep in the prog-qaoa branch
  onehot-gen      generic StatePreparation per generator (T*k qubits each)
  onehot-full     generic StatePreparation on all n*k*T qubits (as the Qiskit check)

Path counting (exact, no approximation). Generators are independent, so
A = A_1 ... A_n. For one generator, N_t(i) = number of feasible completions
z_t .. z_{T-1} with z_t = i:

    N_{T-1}(i) = 1,   N_t(i) = sum_{|j - i| <= 1} N_{t+1}(j).

Time step 0 gets amplitude ~ sqrt(N_0(i)); time step t > 0, given z_{t-1} = i,
gets amplitude ~ sqrt(N_t(j)) on the (at most 3) levels j = i-1, i, i+1.
Every feasible path then has the same amplitude.

In one-hot encoding "z_{t-1} = i" is a single qubit, so each conditional step
is controlled by one qubit and loads at most 3 one-hot positions. The gate
count is linear in n*T*k. In binary encoding the control is a b-qubit value
and the target a b-qubit state preparation.

Modes:
  resources (default)  qubits, CNOT, single-qubit gates and depth of A and of
                       one Grover mixer, after decomposition into {CNOT,
                       single-qubit}; no ancillas are used.
  --check              simulate A and compare with the enumerated |F>
                       (feasible schedules, uniform amplitudes), up to 20 qubits.
  --qaoa INSTANCE      GM-QAOA with A and the Grover mixers as circuits (onehot-path)
                       vs GMSim of gm_qaoa.py; up to 22 qubits. With --cost pauli
                       U_C is a circuit too (MultiRZ gates, see below).
                       With --from-result, the angles of the deepest layer in a
                       gm_qaoa.py result file are used, so the circuit must
                       reproduce the reported P(optimum).
  --layer INSTANCE...  gate count of one full GM-QAOA layer in one-hot encoding:
                       U_C + Grover mixer, plus the initial A (CSV with --output).

Cost layer U_C in one-hot encoding (--layer, --qaoa --cost pauli). GM-QAOA
never puts amplitude on infeasible schedules, so U_C may take any value there.
It therefore does not need the indicator 1(z) of IF-QAOA: H_C = (F - F_ub) /
(F_ub - F_min) on all one-hot schedules is a sum of local pieces,
    C: 1 site, W: 2 sites (t, a), (t+1, a), D: 1-2 sites at the same t,
    O: the n sites at the same t (one piece per line and time step),
and each piece is expanded in Pauli Z only over its own sites. The largest
term acts on n qubits (one level of each generator at one time step), and the
number of terms grows linearly in T. For comparison --layer also counts the
IF-style expansion of the masked diagonal 1(z)(F - F_ub) (onehot_z_terms of
if_qaoa_pennylane.py), up to (k+1)^(nT) terms on up to nT qubits. Each term
exp(-i g c Z_S) is one MultiRZ gate, 2(|S| - 1) CNOTs. For the binary encoding
the compiled U_C of Prog-QAOA (prog-qaoa branch, prog_qaoa.py --resources)
is the counterpart.

Requires: pip install pennylane

Usage (from examples/):
    python gm_state_prep.py --check
    python gm_state_prep.py --sizes 2x3x2 3x3x2 2x3x3 2x5x2 3x5x2
    python gm_state_prep.py --sizes 3x3x2 3x3x4 3x3x6 3x3x8 --methods onehot-path binary-path
    python gm_state_prep.py --qaoa benchmarks/n3_k3_T2/seed_001.json --p 2
    python gm_state_prep.py --qaoa benchmarks/n3_k3_T2/seed_001.json \\
        --from-result ../docs/results/gm_qaoa/n3_k3_T2/seed_001.json --cost pauli
    python gm_state_prep.py --layer benchmarks/n3_k3_T2/seed_001.json \\
        benchmarks/n2_k3_T3/seed_001.json benchmarks/n2_k5_T2/seed_001.json
"""
import argparse
import csv
import itertools
import json
from pathlib import Path
import time

import numpy as np
import pennylane as qml

METHODS = ['onehot-path', 'binary-path', 'onehot-gen', 'onehot-full']
DEFAULT_SIZES = ['2x3x2', '3x3x2', '2x3x3', '2x5x2', '3x5x2']


# ---------------------------------------------------------------------------
# Path counting and the target state (classical reference)
# ---------------------------------------------------------------------------
def path_counts(k, T):
    """N[t, i]: number of ramp-feasible completions z_t .. z_{T-1} with z_t = i."""
    N = np.zeros((T, k), dtype=np.int64)
    N[T - 1] = 1
    for t in range(T - 2, -1, -1):
        for i in range(k):
            N[t, i] = sum(N[t + 1, j] for j in (i - 1, i, i + 1) if 0 <= j < k)
    return N


def feasible_schedules(n, k, T):
    """All feasible schedules as tuples in (time, generator) order, as in gm_qaoa.py."""
    out = []
    for z in itertools.product(range(k), repeat=n * T):
        Z = np.reshape(z, (T, n))
        if T == 1 or np.all(np.abs(np.diff(Z, axis=0)) <= 1):
            out.append(z)
    return out


def b_of(k):
    return max(1, int(np.ceil(np.log2(k))))


def index_onehot(z, k):
    """Basis index of a schedule; wire (t*n + a)*k + i, wire 0 most significant
    (the same mapping as schedule_to_index in gm_qaoa_qiskit_check.py)."""
    N = len(z) * k
    return sum(1 << (N - 1 - (blk * k + lvl)) for blk, lvl in enumerate(z))


def index_binary(z, k):
    """Basis index of a schedule in binary encoding; register (t*n + a) has b
    wires, most significant bit first."""
    b, s = b_of(k), 0
    for v in z:
        s = (s << b) | int(v)
    return s


# ---------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------
def onehot_load(wires, amps, control=None):
    """|0..0> -> sum_j amps[j] |e_j> on `wires` (amps > 0, sum amps^2 = 1).
    Cascade: X on the first wire, then move the remaining amplitude one wire
    further with CRY + CNOT. With `control`, every gate is controlled by that
    qubit (needed because other branches already populated these wires)."""
    def c(op):
        return op if control is None else qml.ctrl(op, control=control)

    if control is None:
        qml.PauliX(wires[0])
    else:
        qml.CNOT([control, wires[0]])
    rest = 1.0
    for j in range(len(wires) - 1):
        theta = 2 * np.arccos(np.clip(amps[j] / np.sqrt(rest), -1, 1))
        if control is None:
            qml.CRY(theta, wires=[wires[j], wires[j + 1]])
            qml.CNOT([wires[j + 1], wires[j]])
        else:
            qml.ctrl(qml.RY(theta, wires=wires[j + 1]), control=[control, wires[j]])
            qml.Toffoli([control, wires[j + 1], wires[j]])
        rest -= amps[j] ** 2


def prep_onehot_path(n, k, T):
    Ncnt = path_counts(k, T)

    def w(t, a, i):
        return (t * n + a) * k + i

    for a in range(n):
        amps = np.sqrt(Ncnt[0] / Ncnt[0].sum())
        onehot_load([w(0, a, i) for i in range(k)], amps)
        for t in range(1, T):
            for i in range(k):
                js = [j for j in (i - 1, i, i + 1) if 0 <= j < k]
                cnt = np.array([Ncnt[t, j] for j in js], dtype=float)
                onehot_load([w(t, a, j) for j in js], np.sqrt(cnt / cnt.sum()),
                            control=w(t - 1, a, i))


def prep_binary_path(n, k, T):
    b, Ncnt = b_of(k), path_counts(k, T)

    def reg(t, a):
        r = t * n + a
        return list(range(r * b, (r + 1) * b))

    def vec(weights):
        v = np.zeros(1 << b)
        v[:k] = np.sqrt(weights)
        return v / np.linalg.norm(v)

    bits = lambda v: [(v >> j) & 1 for j in reversed(range(b))]
    for a in range(n):
        qml.MottonenStatePreparation(vec(Ncnt[0].astype(float)), wires=reg(0, a))
        for t in range(1, T):
            for i in range(k):
                wts = np.array([Ncnt[t, j] if abs(j - i) <= 1 else 0 for j in range(k)], float)
                qml.ctrl(qml.MottonenStatePreparation(vec(wts), wires=reg(t, a)),
                         control=reg(t - 1, a), control_values=bits(i))


def prep_onehot_gen(n, k, T):
    """Generic state preparation of the one-hot path state, one generator at a time."""
    vec = np.zeros(2 ** (T * k))
    for z in feasible_schedules(1, k, T):
        vec[index_onehot(z, k)] = 1
    vec /= np.linalg.norm(vec)
    for a in range(n):
        wires = [(t * n + a) * k + i for t in range(T) for i in range(k)]
        qml.MottonenStatePreparation(vec, wires=wires)


def prep_onehot_full(n, k, T):
    N = n * k * T
    vec = np.zeros(2 ** N)
    for z in feasible_schedules(n, k, T):
        vec[index_onehot(z, k)] = 1
    vec /= np.linalg.norm(vec)
    qml.MottonenStatePreparation(vec, wires=range(N))


PREP = {'onehot-path': prep_onehot_path, 'binary-path': prep_binary_path,
        'onehot-gen': prep_onehot_gen, 'onehot-full': prep_onehot_full}


def n_qubits(method, n, k, T):
    return n * T * (b_of(k) if method == 'binary-path' else k)


def zero_phase(beta, wires):
    """exp(-i beta) on |0...0>, identity elsewhere."""
    for q in wires:
        qml.PauliX(q)
    qml.ctrl(qml.PhaseShift(-beta, wires=wires[-1]), control=wires[:-1])
    for q in wires:
        qml.PauliX(q)


def grover_mixer(beta, prep, wires):
    qml.adjoint(prep)()
    zero_phase(beta, wires)
    prep()


# ---------------------------------------------------------------------------
# Resource counting (version-independent: own depth count)
# ---------------------------------------------------------------------------
def two_qubit_gates(op):
    return len(op.wires) == 1 or op.name == 'CNOT'


def decompose(fn, keep=two_qubit_gates):
    """Tape of fn, decomposed until keep(op) holds for every operation."""
    with qml.queuing.AnnotatedQueue() as q:
        fn()
    tape = qml.tape.QuantumScript.from_queue(q)
    try:   # PennyLane >= 0.42: stopping_condition; older versions: gate_set as a function
        [tape], _ = qml.transforms.decompose(tape, gate_set={'CNOT'}, stopping_condition=keep)
    except TypeError:
        [tape], _ = qml.transforms.decompose(tape, gate_set=keep)
    bad = sorted({op.name for op in tape.operations if not keep(op)})
    if bad:
        raise RuntimeError(f'not fully decomposed: {bad}')
    return tape


def count(tape):
    cnot = single = depth = 0
    level = {}
    for op in tape.operations:
        if op.name == 'GlobalPhase':
            continue
        if len(op.wires) == 2:
            cnot += 1
        else:
            single += 1
        d = 1 + max((level.get(w, 0) for w in op.wires), default=0)
        for w in op.wires:
            level[w] = d
        depth = max(depth, d)
    return cnot, single, depth


# ---------------------------------------------------------------------------
# Cost layer U_C = exp(-i gamma H_C) as Pauli-Z rotations (one-hot encoding)
# ---------------------------------------------------------------------------
def _imports():
    if __package__:
        from .gm_qaoa import GMSim
        from .if_qaoa import build_if_diagonal
        from .if_qaoa_pennylane import onehot_z_terms
        from .redispatch_instance import RedispatchInstance
    else:
        from gm_qaoa import GMSim
        from if_qaoa import build_if_diagonal
        from if_qaoa_pennylane import onehot_z_terms
        from redispatch_instance import RedispatchInstance
    return GMSim, build_if_diagonal, onehot_z_terms, RedispatchInstance


def load_instance(path, weights=None):
    _, _, _, RedispatchInstance = _imports()
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    inst = RedispatchInstance(**data['instance'])
    if weights is None:
        weights = list(data.get('weights', {'Default': [1, 0, 100, 100]}).values())[0]
    return inst, list(weights)


def local_pieces(inst, weights, d=None, norm='none'):
    """F(z) - const as a sum of local functions, one per term of the model:

        C   one site (t, a)                     mu_C c_a p_{a,z}
        W   two sites (t, a), (t+1, a)          mu_W sf |p_{a,z'} - p_{a,z}|
        D   one or two sites at the same t      lambda_D (P_t - tau_t)^2 expanded
        O   the n sites at the same t, per line mu_O 1[sum_a S_la p_a >= M_lt]

    Returns [(term, sites, table)], table of shape (k,)*len(sites), divided by
    the GM/IF scale F_ub - F_min, so that sum of pieces = h(z) + const on every
    one-hot schedule (feasible or not). Only for norm 'none' and 'terms', where
    F is a weighted sum of the raw terms (rank/log transforms are not local).
    d (from build_if_diagonal) gives the scale and, for 'terms', the term ranges;
    without d (too many schedules to enumerate) the scale is 1 and norm must be
    'none': the Z strings and the gate count are the same, only the angles scale."""
    if norm not in ('none', 'terms'):
        raise SystemExit(f'--norm {norm}: not a sum of local terms; use none or terms')
    if d is None and norm != 'none':
        raise SystemExit('--norm terms needs the enumeration of all schedules')
    n, k, T = inst.n, inst.k, inst.T
    w = np.asarray(weights, float)
    if norm == 'terms':
        span = d.term_hi - d.term_lo
        w = np.where(span > 0, w / np.where(span > 0, span, 1), 0.0)
    if d is not None:
        w = w / max(d.F_ub - d.F_min, 1e-12)
    wC, wW, wO, wD = w
    p = np.asarray(inst.outputs, float)                   # (n, k)
    st = lambda t, a: t * n + a
    pieces = []
    for t in range(T):
        for a in range(n):
            single = wC * inst.unit_costs[a] * p[a] + wD * (p[a] ** 2 - 2 * inst.demand[t] * p[a])
            pieces.append(('C' if wD == 0 else 'C+D', [st(t, a)], single))
        for a in range(n):
            for b in range(a + 1, n):
                if wD:
                    pieces.append(('D', [st(t, a), st(t, b)], 2 * wD * np.outer(p[a], p[b])))
        if wO:
            grids = np.meshgrid(*[np.arange(k)] * n, indexing='ij')
            for l in range(inst.L):
                load = sum(inst.sensitivity[l][a] * p[a][grids[a]] for a in range(n))
                over = (load >= inst.limits[l][t]).astype(float)
                if over.min() != over.max():              # constant -> global phase only
                    pieces.append(('O', [st(t, a) for a in range(n)], wO * over))
        if t + 1 < T and wW:
            for a in range(n):
                pieces.append(('W', [st(t, a), st(t + 1, a)],
                               wW * inst.switch_factor * np.abs(p[a][None, :] - p[a][:, None])))
    return pieces


def gm_cost_terms(pieces, k, tol=1e-10):
    """Pauli-Z terms of the local pieces: each piece is expanded only over its
    own sites (onehot_z_terms of if_qaoa_pennylane.py), equal Z strings are
    merged. Returns {wires tuple: coefficient}, {term: CNOTs before merging}."""
    _, _, onehot_z_terms, _ = _imports()
    acc, cnot_by_term = {}, {}
    for term, sites, table in pieces:
        _, terms = onehot_z_terms(np.ravel(table), k, len(sites))
        for wires, c in terms:
            key = tuple(sorted(sites[wl // k] * k + wl % k for wl in wires))
            acc[key] = acc.get(key, 0.0) + c
            cnot_by_term[term] = cnot_by_term.get(term, 0) + 2 * (len(key) - 1)
    big = max((abs(c) for c in acc.values()), default=0.0)
    return {w: c for w, c in acc.items() if abs(c) > tol * big}, cnot_by_term


def check_pieces(pieces, d, k):
    """sum of pieces must equal h + const on all one-hot schedules."""
    total = np.zeros(len(d.states))
    for _, sites, table in pieces:
        total += table[tuple(d.states[:, s] for s in sites)]
    F_lin = (d.F - d.F_ub) / max(d.F_ub - d.F_min, 1e-12)   # h without the indicator
    r = total - F_lin
    return float(r.max() - r.min())


def cost_layer(gamma, terms):
    """exp(-i gamma sum_S c_S Z_S) = prod_S MultiRZ(2 gamma c_S) (global phase dropped)."""
    for wires, c in terms.items():
        if len(wires) == 1:
            qml.RZ(2 * gamma * c, wires=wires[0])
        else:
            qml.MultiRZ(2 * gamma * c, wires=list(wires))


def z_cnots(terms):
    return int(sum(2 * (len(w) - 1) for w in terms))


def run_layer(paths, args):
    """Gate count of one full GM-QAOA layer in one-hot encoding:
    U_C (Pauli rotations) + Grover mixer (2 A + multi-controlled phase), and
    the initial A. U_C with the local GM expansion and, for comparison, with
    the IF-style expansion of the masked diagonal 1(z)(F - F_ub)."""
    _, build_if_diagonal, onehot_z_terms, _ = _imports()
    rows = []
    hdr = (f'{"instance":32s} {"size":7s} {"qbits":>5s} | {"A":>5s} | {"U_C GM: terms":>13s} '
           f'{"wmax":>4s} {"CNOT":>6s} {"(C+D/W/O)":>16s} | {"U_C IF-mask: terms":>18s} '
           f'{"wmax":>4s} {"CNOT":>8s} | {"mixer":>6s} | {"layer GM":>8s}')
    print(hdr)
    for path in paths:
        inst, weights = load_instance(path, args.weights)
        n, k, T = inst.n, inst.k, inst.T
        N, m = n * k * T, n * T
        enumerate_all = k ** m <= args.max_schedules
        d = build_if_diagonal(inst, weights, norm=args.norm) if enumerate_all else None
        pieces = local_pieces(inst, weights, d, args.norm)
        err = check_pieces(pieces, d, k) if enumerate_all else None
        if err is not None and err > 1e-8:
            raise SystemExit(f'{path}: local pieces do not reproduce F (residual {err:.1e})')
        terms, by_term = gm_cost_terms(pieces, k)
        uc = count(decompose(lambda: cost_layer(0.3, terms)))
        prep = lambda: prep_onehot_path(n, k, T)
        a = count(decompose(prep))
        mix = count(decompose(lambda: grover_mixer(0.7, prep, list(range(N)))))
        if args.no_mask or not enumerate_all or (k + 1) ** m > 4 ** 12:
            mask_terms, mask_w, mask_cnot = None, None, None
        else:
            _, mt = onehot_z_terms(d.h, k, m)
            mask_terms, mask_w = len(mt), max((len(w) for w, _ in mt), default=0)
            mask_cnot = int(sum(2 * (len(w) - 1) for w, _ in mt))
        wmax = max((len(w) for w in terms), default=0)
        cd = by_term.get('C', 0) + by_term.get('C+D', 0) + by_term.get('D', 0)
        parts = f"{cd}/{by_term.get('W', 0)}/{by_term.get('O', 0)}"
        row = dict(instance=str(path), size=f'{n}x{k}x{T}', qubits=N, weights=weights,
                   norm=args.norm, prep_cnot=a[0], prep_depth=a[2],
                   cost_terms=len(terms), cost_max_weight=wmax, cost_cnot=uc[0],
                   cost_depth=uc[2], cost_cnot_C_D=cd, cost_cnot_W=by_term.get('W', 0),
                   cost_cnot_O=by_term.get('O', 0), mask_terms=mask_terms,
                   mask_max_weight=mask_w, mask_cnot=mask_cnot, mixer_cnot=mix[0],
                   mixer_depth=mix[2], layer_cnot=uc[0] + mix[0], piece_residual=err)
        rows.append(row)
        fmt = lambda v: '-' if v is None else str(v)
        print(f'{str(path)[-32:]:32s} {row["size"]:7s} {N:5d} | {a[0]:5d} | {len(terms):13d} '
              f'{wmax:4d} {uc[0]:6d} {parts:>16s} | {fmt(mask_terms):>18s} {fmt(mask_w):>4s} '
              f'{fmt(mask_cnot):>8s} | {mix[0]:6d} | {uc[0] + mix[0]:8d}')
    print('(C+D/W/O: CNOTs of the Z terms of each part before equal Z strings are merged;'
          ' one-site terms are RZ gates without CNOT)')
    if args.output:
        with args.output.open('x', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print('Saved:', args.output)


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
def parse_size(s):
    n, k, T = (int(v) for v in s.lower().split('x'))
    return n, k, T


def run_check(sizes, methods, max_qubits=20):
    print('Check: state of A|0> vs enumerated |F> (uniform over feasible schedules)')
    ok_all = True
    for n, k, T in sizes:
        feas = feasible_schedules(n, k, T)
        for m in methods:
            N = n_qubits(m, n, k, T)
            if N > max_qubits or (m == 'onehot-full' and N > 14):
                print(f'  {n}x{k}x{T} {m:12s} {N:3d} qubits: skipped (too large to simulate)')
                continue
            dev = qml.device('default.qubit', wires=N)
            prep = PREP[m]
            state = qml.QNode(lambda: (prep(n, k, T), qml.state())[1], dev)()
            target = np.zeros(2 ** N, dtype=complex)
            idx = index_binary if m == 'binary-path' else index_onehot
            target[[idx(z, k) for z in feas]] = 1 / np.sqrt(len(feas))
            err = float(np.max(np.abs(state - target)))
            ok = err < 1e-9
            ok_all &= ok
            print(f'  {n}x{k}x{T} {m:12s} {N:3d} qubits, |F| = {len(feas):5d}: '
                  f'max |amplitude error| = {err:.1e}  {"OK" if ok else "MISMATCH"}')
    print('-> all OK' if ok_all else '-> MISMATCH')


def run_resources(sizes, methods, full_max, output):
    rows = []
    print(f'{"size":8s} {"method":12s} {"qubits":>6s} {"|F|":>10s} | '
          f'{"A: CNOT":>9s} {"1q":>8s} {"depth":>8s} | {"mixer: CNOT":>11s} {"depth":>8s} '
          f'{"of which MCP":>12s} {"time":>6s}')
    for n, k, T in sizes:
        nF = int(path_counts(k, T)[0].sum()) ** n          # |F| = (paths per generator)^n
        for m in methods:
            N = n_qubits(m, n, k, T)
            if m == 'onehot-full' and N > full_max:
                print(f'{n}x{k}x{T:<4d} {m:12s} {N:6d} {"":>10s} |  skipped (> --full-max {full_max} qubits)')
                continue
            t0 = time.perf_counter()
            prep = lambda: PREP[m](n, k, T)
            a = count(decompose(prep))
            mix = count(decompose(lambda: grover_mixer(0.7, prep, list(range(N)))))
            mcp = count(decompose(lambda: zero_phase(0.7, list(range(N)))))
            dt = time.perf_counter() - t0
            row = dict(size=f'{n}x{k}x{T}', n=n, k=k, T=T, method=m, qubits=N,
                       n_feasible=nF, ancillas=0, prep_cnot=a[0], prep_1q=a[1],
                       prep_depth=a[2], mixer_cnot=mix[0], mixer_1q=mix[1],
                       mixer_depth=mix[2], zero_phase_cnot=mcp[0], seconds=round(dt, 2))
            rows.append(row)
            print(f'{row["size"]:8s} {m:12s} {N:6d} {nF:>10d} | '
                  f'{a[0]:9d} {a[1]:8d} {a[2]:8d} | {mix[0]:11d} {mix[2]:8d} {mcp[0]:12d} {dt:6.1f}')
    if output:
        with output.open('x', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print('Saved:', output)


def run_qaoa(args):
    GMSim, build_if_diagonal, _, _ = _imports()
    inst, weights = load_instance(args.qaoa, args.weights)
    n, k, T = inst.n, inst.k, inst.T
    N = n * k * T
    if N > 22:
        raise SystemExit(f'{N} qubits: too large for a statevector check')
    p_opt_reported = None
    if args.from_result:
        res = json.loads(args.from_result.read_text())
        case = res['cases'][0]
        weights = case['weights']
        last = case['results'][-1]
        angles = np.array(last['gammas'] + last['betas'])
        p_opt_reported = last['P_optimum']
    elif args.angles:
        angles = np.array(args.angles)
    else:
        rng = np.random.default_rng(args.seed)
        angles = np.concatenate([rng.uniform(0, 2 * np.pi, args.p), rng.uniform(0, np.pi, args.p)])
    p = len(angles) // 2
    gammas, betas = angles[:p], angles[p:]

    d = build_if_diagonal(inst, weights, norm=args.norm)
    feas_idx = np.flatnonzero(d.feasible)
    full_idx = np.array([index_onehot(d.states[i], k) for i in feas_idx])
    h_full = np.zeros(2 ** N)
    h_full[full_idx] = d.h[feas_idx]
    opt = np.isclose(d.F[feas_idx], d.F_min)

    wires = list(range(N))
    prep = lambda: prep_onehot_path(n, k, T)
    dev = qml.device(args.device, wires=N)

    # A and the Grover mixers run as PennyLane circuits. U_C is either applied to the
    # state vector (--cost diag: exactly what a DiagonalQubitUnitary does, without
    # building a 2^N x 2^N matrix in default.qubit) or built from MultiRZ gates of
    # the local GM expansion (--cost pauli; no indicator, see local_pieces).
    terms = None
    if args.cost == 'pauli':
        pieces = local_pieces(inst, weights, d, args.norm)
        terms, _ = gm_cost_terms(pieces, k)
        err = check_pieces(pieces, d, k)
        if err > 1e-8:
            raise SystemExit(f'local pieces do not reproduce F (residual {err:.1e})')
    @qml.qnode(dev)
    def prepare():
        prep()
        return qml.state()

    def layer(psi, gamma, beta):
        # decompose gates on more than 3 qubits first: default.qubit would build the
        # dense 2^N x 2^N matrix of the N-qubit controlled phase
        if terms is None:
            psi = psi * np.exp(-1j * gamma * h_full)    # U_C on the state vector

        def fn():
            qml.StatePrep(psi, wires=wires)
            if terms is not None:
                cost_layer(gamma, terms)                # U_C as gates
            grover_mixer(beta, prep, wires)
        tape = decompose(fn, keep=lambda op: len(op.wires) <= 3 or op.name == 'StatePrep')
        tape = qml.tape.QuantumScript(tape.operations, [qml.state()])
        return qml.execute([tape], dev)[0]

    def circuit():
        psi = np.asarray(prepare())
        for g, b in zip(gammas, betas):
            psi = np.asarray(layer(psi, g, b))
        return np.abs(psi) ** 2

    print(f'{args.qaoa}: {n}x{k}x{T}, {N} qubits, {len(feas_idx)} feasible, weights {weights}, '
          f'p={p}, device {args.device}, cost {args.cost}'
          + (f' ({len(terms)} Z terms)' if terms is not None else ''))
    t0 = time.perf_counter()
    probs_c = np.asarray(circuit())
    dt = time.perf_counter() - t0
    probs_s = np.abs(GMSim(d.h[feas_idx]).state(angles)) ** 2
    leak = 1 - probs_c[full_idx].sum()
    diff = np.abs(probs_c[full_idx] - probs_s).max()
    print(f'  probability outside the feasible set (circuit): {leak:.1e}')
    print(f'  max |P_circuit - P_GMSim| over feasible schedules: {diff:.1e}')
    print(f'  <H>       circuit {probs_c @ h_full:.10f}   GMSim {probs_s @ d.h[feas_idx]:.10f}')
    print(f'  P(optimum) circuit {probs_c[full_idx][opt].sum():.6f}   GMSim {probs_s[opt].sum():.6f}'
          + (f'   result file {p_opt_reported:.6f}' if p_opt_reported is not None else ''))
    print(f'  circuit simulation: {dt:.1f} s')
    ok = diff < 1e-8 and abs(leak) < 1e-8
    print('-> circuit and GMSim agree' if ok else '-> MISMATCH')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sizes', nargs='+', default=DEFAULT_SIZES,
                    help='instance sizes n x k x T (generators x levels x time steps)')
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    ap.add_argument('--check', action='store_true', help='simulate A and compare with |F>')
    ap.add_argument('--full-max', type=int, default=14,
                    help='largest qubit count for onehot-full (default 14)')
    ap.add_argument('--output', type=Path, help='resources as CSV (no overwrite)')
    ap.add_argument('--qaoa', type=Path, help='JSON instance: full GM-QAOA circuit vs GMSim')
    ap.add_argument('--from-result', type=Path, help='gm_qaoa.py result JSON: use its deepest angles')
    ap.add_argument('--p', type=int, default=2, help='layers for random angles (default 2)')
    ap.add_argument('--angles', type=float, nargs='+', help='gamma_1..gamma_p beta_1..beta_p')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='default.qubit',
                    help='PennyLane device, e.g. default.qubit, lightning.qubit, lightning.gpu')
    ap.add_argument('--cost', choices=['diag', 'pauli'], default='diag',
                    help='--qaoa: U_C on the state vector (diag) or as MultiRZ gates (pauli)')
    ap.add_argument('--layer', type=Path, nargs='+',
                    help='JSON instances: gate count of one full GM-QAOA layer (one-hot)')
    ap.add_argument('--weights', type=float, nargs=4, metavar=('C', 'W', 'O', 'D'),
                    help='objective weights (default: first case in the JSON)')
    ap.add_argument('--norm', choices=['none', 'terms'], default='none',
                    help='as in if_qaoa.py / gm_qaoa.py (default none)')
    ap.add_argument('--no-mask', action='store_true',
                    help='--layer: skip the IF-style expansion of the masked diagonal')
    ap.add_argument('--max-schedules', type=int, default=2 ** 20,
                    help='--layer: enumerate all k^(nT) schedules (check, scale, IF-mask) '
                         'only up to this many (default 2^20)')
    args = ap.parse_args()
    if args.output and args.output.exists():
        ap.error('Output already exists; choose a new path')

    if args.qaoa:
        run_qaoa(args)
        return
    if args.layer:
        run_layer(args.layer, args)
        return
    sizes = [parse_size(s) for s in args.sizes]
    if args.check:
        check_sizes = sizes if '--sizes' in __import__('sys').argv else \
            [(1, 3, 2), (2, 3, 2), (2, 3, 3), (1, 5, 3), (2, 4, 2), (3, 3, 2)]
        run_check(check_sizes, args.methods)
    else:
        run_resources(sizes, args.methods, args.full_max, args.output)


if __name__ == '__main__':
    main()
