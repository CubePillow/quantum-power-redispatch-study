"""Parallel Prog-QAOA phase operator (Bako et al., Sec. 4.1).

Same diagonal exp(-i gamma f(z)/scale) as examples/prog_qaoa/circuits.py,
but with less depth, following the three ideas of the paper:

1 Flag-free lookup adder ('separate flags' taken to the end). The original
  weighted_sum adds term[a][i] to the accumulator once per value i:
  flag <- [z_a = i], flag-controlled Draper addition, flag uncompute. Here
  the whole function g_a(z_a) = term[a][z_a] of the b register bits is
  written as a Boolean polynomial g_a(x) = sum_S alpha_S prod_(q in S) x_q
  (Moebius transform). In the Fourier basis of the accumulator, adding
  g_a(z_a) is a phase 2 pi g_a(x) 2^i / 2^m on accumulator wire i, i.e. one
  multi-controlled phase per monomial S and wire i. No flag qubit, and all
  these gates are diagonal, so they commute.
2 Round-robin order. Gates of register a and accumulator wire i touch only
  those wires; in round r every register a works on wire (a + r) mod m,
  so up to min(n, m) of them run at the same time.
3 Decomposition f = sum of programs, one accumulator per group. With
  acc_mode='slice' every time step t has its own accumulator (used by its
  O and D programs one after the other), so the time steps run in
  parallel; 'program' gives every O/D program its own accumulator; 'shared'
  keeps one accumulator (only ideas 1 and 2).

The QFT has no final swaps (the swaps cancel between QFT and its inverse):
after qft(acc) wire i (most significant first) carries exp(2 pi i x 2^i/2^m).
C, W, ramp and domain programs are reused unchanged from circuits.py.
"""
import sys
from pathlib import Path

import numpy as np
import pennylane as qml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'prog_qaoa'))

from circuits import (cost_fn, domain_fn, ramp_fn, sign_phase,  # noqa: E402
                      square_phase, switch_fn, time_slice_wires)
from programs import ramp_pairs  # noqa: E402

ACC_MODES = ('slice', 'program', 'shared')


# ---------------------------------------------------------------------------
# Fourier-space arithmetic
# ---------------------------------------------------------------------------
def qft(wires):
    """QFT without final swaps: wire i (MSB first) ends in
    (|0> + exp(2 pi i x 2^i / 2^m)|1>)/sqrt(2)."""
    m = len(wires)
    for i in range(m):
        qml.Hadamard(wires[i])
        for j in range(i + 1, m):
            qml.ControlledPhaseShift(np.pi / 2 ** (j - i), wires=[wires[j], wires[i]])


def moebius(table, b):
    """Coefficients alpha[S] (S = bit mask over the b register wires, wire 0
    = most significant) with table[v] = sum_(S subset of bits(v)) alpha[S]."""
    def value(mask):
        return sum(1 << (b - 1 - q) for q in range(b) if mask >> q & 1)
    alpha = {}
    for S in range(1 << b):
        total, T = 0, S
        while True:                       # all subsets T of S
            sign = -1 if bin(S ^ T).count('1') % 2 else 1
            total += sign * int(table[value(T)])
            if T == 0:
                break
            T = (T - 1) & S
        alpha[S] = total
    return alpha


def controlled_phase(phi, controls, target):
    if not controls:
        qml.PhaseShift(phi, wires=target)
    elif len(controls) == 1:
        qml.ControlledPhaseShift(phi, wires=[controls[0], target])
    else:
        qml.ctrl(qml.PhaseShift(phi, wires=target), control=controls)


def fourier_add(fps, reg_wires, acc):
    """acc (in the Fourier basis of qft) += offset + sum_a term[a][z_a],
    flag-free, gates in round-robin order."""
    m, b = len(acc), len(reg_wires[0])
    mod = 1 << m
    table = fps.lookup(b)
    alphas = [moebius(table[a], b) for a in range(len(reg_wires))]
    const = fps.offset + sum(al[0] for al in alphas)

    def angle(coef, i):                   # wire i holds weight 2^i / 2^m
        c = (coef << i) % mod
        return 2 * np.pi * c / mod

    for i, w in enumerate(acc):
        if angle(const, i):
            qml.PhaseShift(angle(const, i), wires=w)
    n = len(reg_wires)
    for r in range(m):                    # round r: register a <-> wire (a + r) mod m
        for a in range(n):
            i = (a + r) % m
            for S, coef in alphas[a].items():
                phi = angle(coef, i) if S else 0.0
                if phi:
                    controls = [reg_wires[a][q] for q in range(b) if S >> q & 1]
                    controlled_phase(phi, controls, acc[i])


def compute_sum(fps, reg_wires, acc):
    """acc |0> -> |offset + sum_a term[a][z_a] mod 2^m>."""
    qft(acc)
    fourier_add(fps, reg_wires, acc)
    qml.adjoint(qft)(acc)


# ---------------------------------------------------------------------------
# Accumulator layout
# ---------------------------------------------------------------------------
def _uses_acc(programs):
    _, _, mu_o, lam_d = programs.weights
    return mu_o != 0 or lam_d != 0


def acc_groups(programs, mode='slice'):
    """{program key: accumulator wires (MSB first)} for every O/D program
    of the phase operator. Keys: ('O', t, l) and ('D', t)."""
    if mode not in ACC_MODES:
        raise ValueError(f'acc_mode must be one of {ACC_MODES}')
    _, _, mu_o, lam_d = programs.weights
    keys = []
    for t in range(programs.inst.T):
        if mu_o:
            keys += [(('O', t, l), programs.overload[(t, l)].m) for l in range(programs.inst.L)]
        if lam_d:
            keys.append((('D', t), programs.demand[t].m))
    if mode == 'shared':
        m = max((mm for _, mm in keys), default=0)
        return {k: [f'acc[{j}]' for j in reversed(range(m))][-mm:] for k, mm in keys}
    if mode == 'slice':
        size = {}
        for k, mm in keys:
            size[k[1]] = max(size.get(k[1], 0), mm)
        return {k: [f'acc{k[1]}[{j}]' for j in reversed(range(size[k[1]]))][-mm:]
                for k, mm in keys}
    names = {k: 'acc_' + ''.join(map(str, k)) for k, _ in keys}
    return {k: [f'{names[k]}[{j}]' for j in reversed(range(mm))] for k, mm in keys}


def all_wires(programs, mode='slice'):
    """Data wires, then all accumulator wires (no flag qubit)."""
    wires = list(programs.layout.data_wires)
    seen = set()
    for acc in acc_groups(programs, mode).values():
        for w in acc:
            if w not in seen:
                seen.add(w)
                wires.append(w)
    return wires


def ancilla_count(programs, mode='slice'):
    return len(all_wires(programs, mode)) - programs.layout.n_data


# ---------------------------------------------------------------------------
# Programs
# ---------------------------------------------------------------------------
def overload_fn(programs, t, l, acc):
    fps = programs.overload[(t, l)]
    regs = time_slice_wires(programs.layout, t)
    w = programs.weights[2] / programs.scale

    def fn(gamma):
        compute_sum(fps, regs, acc)
        sign_phase(-gamma * w, acc)
        qml.adjoint(compute_sum)(fps, regs, acc)
    return fn


def demand_fn(programs, t, acc):
    fps = programs.demand[t]
    regs = time_slice_wires(programs.layout, t)
    w = programs.weights[3] / programs.scale

    def fn(gamma):
        compute_sum(fps, regs, acc)
        square_phase(gamma * w * fps.delta ** 2, acc)
        qml.adjoint(compute_sum)(fps, regs, acc)
    return fn


def phase_blocks(programs, mode='slice'):
    """(label, wires, fn) of every program, same labels as circuits.py.
    O/D programs are listed time step by time step, so that programs on
    different accumulators can overlap."""
    inst, lay = programs.inst, programs.layout
    mu_c, mu_w, mu_o, lam_d = programs.weights
    data = lay.data_wires
    groups = acc_groups(programs, mode) if _uses_acc(programs) else {}
    blocks = []
    for t in range(inst.T):
        slice_wires = sum(time_slice_wires(lay, t), [])
        if mu_o:
            for l in range(inst.L):
                acc = groups[('O', t, l)]
                blocks.append((f'O t{t} l{l}', slice_wires + acc, overload_fn(programs, t, l, acc)))
        if lam_d:
            acc = groups[('D', t)]
            blocks.append((f'D t{t}', slice_wires + acc, demand_fn(programs, t, acc)))
    if mu_c:
        blocks.append(('C', data, cost_fn(programs)))
    if mu_w and inst.T > 1:
        blocks.append(('W', data, switch_fn(programs)))
    if programs.variant == 'x' and programs.A:
        if inst.T > 1 and ramp_pairs(inst.k):
            blocks.append(('Ramp', data, ramp_fn(programs)))
        if lay.k < 1 << lay.b:
            blocks.append(('Domain', data, domain_fn(programs)))
    return blocks


def phase_operator(programs, gamma, mode='slice'):
    """exp(-i gamma phase(z)/scale) on the data register, ancillas back to |0>."""
    for _, _, fn in phase_blocks(programs, mode):
        fn(gamma)
