"""Prog-QAOA step 3 - circuit implementation (PennyLane).

Every program of programs.py becomes a sub-circuit in the scheme of
Bako et al.: compute the program's value into a register, apply
exp(-i gamma A value) as a Z phase, uncompute (inverse of the compute
part). Ancillas: one accumulator register acc (m bits, two's complement,
shared and reused sequentially by all O and D programs) and one flag
qubit.

Building blocks (paper, App. C):
  mc_phase            phase on one basis pattern of some wires ('yield'
                      of a lookup value): multi-controlled PhaseShift with
                      open/closed controls
  eq_flag             flag ^= [register = i]  (MultiControlledX, C.1)
  weighted_sum        acc <- offset + sum_a terms[a][z_a]: QFT(acc),
                      Fourier-space constant additions (PhaseAdder)
                      controlled by eq_flag, inverse QFT
  unweighted_sum      uncompute: same gates reversed, subtractions
  sign_phase          phase if acc >= 0 (most significant bit = 0)
  square_phase        exp(-i theta acc^2): acc = sum_j c_j b_j with
                      c_(m-1) = -2^(m-1) gives PhaseShift + controlled
                      PhaseShift, O(m^2) gates, exact

Each program is wrapped in a Block (one box in circuit drawings,
decomposes into the gates above).
"""
import numpy as np
import pennylane as qml
from pennylane.operation import Operation

if __package__:
    from .encoding import Layout
    from .programs import ramp_pairs, switch_pairs
else:
    from encoding import Layout
    from programs import ramp_pairs, switch_pairs


# ---------------------------------------------------------------------------
# A named sub-circuit (drawn as one box)
# ---------------------------------------------------------------------------
class Block(Operation):
    """Sub-circuit with one parameter (gamma or beta). The decomposition
    is the gate sequence that fn(param) queues; the label is shown in
    circuit drawings."""
    num_params = 1
    grad_method = None

    def __init__(self, param, wires, fn, text, id=None):
        self._hyperparameters = {'fn': fn, 'text': text}
        super().__init__(param, wires=wires, id=id)

    def label(self, decimals=None, base_label=None, cache=None):
        return self.hyperparameters['text']

    @staticmethod
    def compute_decomposition(param, wires, fn, text):  # noqa: ARG004
        return qml.tape.make_qscript(fn)(param).operations


# ---------------------------------------------------------------------------
# Wires
# ---------------------------------------------------------------------------
def acc_wires(m):
    """Accumulator wires, most significant (sign) bit first."""
    return [f'acc[{j}]' for j in reversed(range(m))]


FLAG = 'flag'


def all_wires(programs):
    """Data wires, then accumulator and flag (only if needed)."""
    wires = list(programs.layout.data_wires)
    if uses_accumulator(programs):
        wires += acc_wires(programs.acc_bits) + [FLAG]
    return wires


def uses_accumulator(programs):
    _, _, mu_o, lam_d = programs.weights
    return mu_o != 0 or lam_d != 0


# ---------------------------------------------------------------------------
# Primitive gates
# ---------------------------------------------------------------------------
def mc_phase(phi, wires, value):
    """|value> -> exp(i phi)|value> on wires (MSB first), else identity."""
    if phi == 0:
        return
    bits = Layout.bits(value, len(wires))
    target = wires[-1]
    if bits[-1] == 0:
        qml.PauliX(target)
    if len(wires) == 1:
        qml.PhaseShift(phi, wires=target)
    else:
        qml.ctrl(qml.PhaseShift(phi, wires=target), control=wires[:-1],
                 control_values=bits[:-1])
    if bits[-1] == 0:
        qml.PauliX(target)


def eq_flag(wires, value, flag):
    """flag ^= [wires hold value] (paper App. C.1)."""
    qml.MultiControlledX(wires=list(wires) + [flag],
                         control_values=Layout.bits(value, len(wires)))


def weighted_sum(fps, reg_wires, acc, flag):
    """acc (|0>) <- offset + sum_a terms[a][z_a] mod 2^m, using the Draper
    adder: constants are added as phases in the Fourier basis, each one
    controlled by the flag 'z_a = i' (one control instead of b)."""
    mod = 1 << len(acc)
    qml.QFT(wires=acc)
    if fps.offset % mod:
        qml.PhaseAdder(fps.offset % mod, x_wires=acc)
    for wires, row in zip(reg_wires, fps.terms):
        for i, term in enumerate(row):
            if term % mod == 0:
                continue
            eq_flag(wires, i, flag)
            qml.ctrl(qml.PhaseAdder(term % mod, x_wires=acc), control=flag)
            eq_flag(wires, i, flag)
    qml.adjoint(qml.QFT)(wires=acc)


def unweighted_sum(fps, reg_wires, acc, flag):
    """Uncompute of weighted_sum, written out: the same gates in reverse
    order with every addition replaced by the subtraction (eq_flag is
    its own inverse). Equal to qml.adjoint(weighted_sum)."""
    mod = 1 << len(acc)
    qml.QFT(wires=acc)
    for wires, row in reversed(list(zip(reg_wires, fps.terms))):
        for i, term in reversed(list(enumerate(row))):
            if term % mod == 0:
                continue
            eq_flag(wires, i, flag)
            qml.ctrl(qml.PhaseAdder(-term % mod, x_wires=acc), control=flag)
            eq_flag(wires, i, flag)
    if fps.offset % mod:
        qml.PhaseAdder(-fps.offset % mod, x_wires=acc)
    qml.adjoint(qml.QFT)(wires=acc)


def sign_phase(phi, acc):
    """exp(i phi) if acc >= 0, i.e. if the sign bit acc[0] is 0."""
    qml.PauliX(acc[0])
    qml.PhaseShift(phi, wires=acc[0])
    qml.PauliX(acc[0])


def square_coefficients(m):
    """acc = sum_j c_j b_j for MSB-first wires (two's complement)."""
    return [-(1 << (m - 1))] + [1 << (m - 1 - j) for j in range(1, m)]


def square_phase(theta, acc):
    """exp(-i theta acc^2) with acc^2 = sum_j c_j^2 b_j
    + 2 sum_{j<l} c_j c_l b_j b_l (b_j^2 = b_j)."""
    c = square_coefficients(len(acc))
    for j, w in enumerate(acc):
        qml.PhaseShift(-theta * c[j] ** 2, wires=w)
    for j in range(len(acc)):
        for l in range(j + 1, len(acc)):
            qml.ControlledPhaseShift(-2 * theta * c[j] * c[l],
                                     wires=[acc[j], acc[l]])


# ---------------------------------------------------------------------------
# Programs as sub-circuits
# ---------------------------------------------------------------------------
def cost_fn(programs):
    """C: lookup phase c_a p[a,i] on every register (yield, no ancilla)."""
    inst, lay = programs.inst, programs.layout
    w = programs.weights[0] / programs.scale

    def fn(gamma):
        for t in range(inst.T):
            for a in range(inst.n):
                wires = lay.reg_wires(lay.reg(t, a))
                for i, p in enumerate(inst.outputs[a]):
                    mc_phase(-gamma * w * inst.unit_costs[a] * p, wires, i)
    return fn


def switch_fn(programs):
    """W: phase sf|p_j - p_i| on the register pair (z_t, z_t+1) = (i, j)."""
    inst, lay = programs.inst, programs.layout
    w = programs.weights[1] / programs.scale
    adjacent = programs.variant == 'grover'

    def fn(gamma):
        for t in range(inst.T - 1):
            for a in range(inst.n):
                wires = (lay.reg_wires(lay.reg(t, a))
                         + lay.reg_wires(lay.reg(t + 1, a)))
                for i, j, cost in switch_pairs(inst, a, adjacent):
                    mc_phase(-gamma * w * cost, wires, (i << lay.b) | j)
    return fn


def time_slice_wires(lay, t):
    return [lay.reg_wires(lay.reg(t, a)) for a in range(lay.n)]


def overload_fn(programs, t, l):
    """O for (t, l): acc <- L - M; phase mu_O if acc >= 0; uncompute."""
    fps = programs.overload[(t, l)]
    regs = time_slice_wires(programs.layout, t)
    acc = acc_wires(programs.acc_bits)[-fps.m:]
    w = programs.weights[2] / programs.scale

    def fn(gamma):
        weighted_sum(fps, regs, acc, FLAG)
        sign_phase(-gamma * w, acc)
        unweighted_sum(fps, regs, acc, FLAG)
    return fn


def demand_fn(programs, t):
    """D for t: acc <- P_t - tau_t; phase lambda_D (acc delta)^2; uncompute."""
    fps = programs.demand[t]
    regs = time_slice_wires(programs.layout, t)
    acc = acc_wires(programs.acc_bits)[-fps.m:]
    w = programs.weights[3] / programs.scale

    def fn(gamma):
        weighted_sum(fps, regs, acc, FLAG)
        square_phase(gamma * w * fps.delta ** 2, acc)
        unweighted_sum(fps, regs, acc, FLAG)
    return fn


def ramp_fn(programs):
    """Ramp penalty A on every pair (i, j), |i - j| > 1 (X variant)."""
    inst, lay = programs.inst, programs.layout
    w = programs.A / programs.scale

    def fn(gamma):
        for t in range(inst.T - 1):
            for a in range(inst.n):
                wires = (lay.reg_wires(lay.reg(t, a))
                         + lay.reg_wires(lay.reg(t + 1, a)))
                for i, j in ramp_pairs(inst.k):
                    mc_phase(-gamma * w, wires, (i << lay.b) | j)
    return fn


def domain_fn(programs):
    """Domain penalty A on register values k..2^b-1 (X variant)."""
    lay = programs.layout
    w = programs.A / programs.scale

    def fn(gamma):
        for r in range(lay.R):
            for i in range(lay.k, 1 << lay.b):
                mc_phase(-gamma * w, lay.reg_wires(r), i)
    return fn


def phase_blocks(programs):
    """(label, wires, fn) of every program in the phase operator."""
    inst, lay = programs.inst, programs.layout
    mu_c, mu_w, mu_o, lam_d = programs.weights
    data = lay.data_wires
    acc = acc_wires(programs.acc_bits) if uses_accumulator(programs) else []
    blocks = []
    if mu_c:
        blocks.append(('C', data, cost_fn(programs)))
    if mu_w and inst.T > 1:
        blocks.append(('W', data, switch_fn(programs)))
    if mu_o:
        for t in range(inst.T):
            slice_wires = sum(time_slice_wires(lay, t), [])
            for l in range(inst.L):
                blocks.append((f'O t{t} l{l}', slice_wires + acc + [FLAG],
                               overload_fn(programs, t, l)))
    if lam_d:
        for t in range(inst.T):
            slice_wires = sum(time_slice_wires(lay, t), [])
            blocks.append((f'D t{t}', slice_wires + acc + [FLAG],
                           demand_fn(programs, t)))
    if programs.variant == 'x' and programs.A:
        if inst.T > 1 and ramp_pairs(inst.k):
            blocks.append(('Ramp', data, ramp_fn(programs)))
        if lay.k < 1 << lay.b:
            blocks.append(('Domain', data, domain_fn(programs)))
    return blocks


def phase_operator(programs, gamma, boxed=True):
    """exp(-i gamma phase(z)/scale) on the data register, ancillas
    returned to |0>. boxed=True queues one Block per program."""
    for text, wires, fn in phase_blocks(programs):
        if boxed:
            Block(gamma, wires=wires, fn=fn, text=text)
        else:
            fn(gamma)
