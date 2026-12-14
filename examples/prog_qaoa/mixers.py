"""Prog-QAOA step 4 - mixer and initial state (PennyLane).

Variant 'x' (constraints as programs):
  initial state |+>^N on the data qubits (all 2^(b n T) register values,
  including invalid values >= k), mixer exp(-i beta sum_q X_q). Ramp and
  domain violations are penalized by the ramp/domain programs.

Variant 'grover' (constraints in the initial state and mixer):
  U prepares the uniform superposition of all ramp-feasible schedules.
  Generators are independent, so U = prod_a U_a. U_a prepares the
  uniform superposition over the paths z_0 ... z_(T-1) of generator a
  with |z_(t+1) - z_t| <= 1 by path counting:
      N_(T-1)(i) = 1,  N_t(i) = sum_(|j-i|<=1, 0<=j<k) N_(t+1)(j)
  register t=0:  amplitude of i      ~ sqrt(N_0(i))
  register t>0:  given z_(t-1) = i, amplitude of j ~ sqrt(N_t(j)) for
                 |j - i| <= 1 (controlled state preparation)
  Every path then has amplitude 1/sqrt(sum_i N_0(i)).
  Grover mixer (Baertschi & Eidenbenz): exp(-i beta |psi0><psi0|)
      = U (I - (1 - e^(-i beta)) |0><0|) U^dagger,
  so the state never leaves span{feasible schedules} and the ramp and
  domain programs are not needed in the phase operator.
"""
import numpy as np
import pennylane as qml

if __package__:
    from .circuits import Block, phase_operator
    from .encoding import Layout
else:
    from circuits import Block, phase_operator
    from encoding import Layout


# ---------------------------------------------------------------------------
# X variant
# ---------------------------------------------------------------------------
def x_init(layout):
    for w in layout.data_wires:
        qml.Hadamard(w)


def x_mixer(beta, layout):
    """exp(-i beta X) = RX(2 beta) on every data qubit."""
    for w in layout.data_wires:
        qml.RX(2 * beta, wires=w)


# ---------------------------------------------------------------------------
# Grover variant
# ---------------------------------------------------------------------------
def path_counts(k, T):
    """N[t][i]: number of ramp-feasible completions z_t..z_(T-1) with z_t = i."""
    N = np.zeros((T, k), dtype=np.int64)
    N[T - 1] = 1
    for t in range(T - 2, -1, -1):
        for i in range(k):
            N[t, i] = sum(N[t + 1, j] for j in (i - 1, i, i + 1) if 0 <= j < k)
    return N


def path_amplitudes(k, T, b):
    """Amplitude vectors (length 2^b) of the state preparation:
    first[t=0] and cond[t][i] (register t given register t-1 = i)."""
    N = path_counts(k, T)

    def vec(weights):
        v = np.zeros(1 << b)
        v[:k] = np.sqrt(weights)
        return v / np.linalg.norm(v)

    first = vec(N[0].astype(float))
    cond = {}
    for t in range(1, T):
        for i in range(k):
            w = np.array([N[t, j] if abs(j - i) <= 1 else 0
                          for j in range(k)], dtype=float)
            cond[(t, i)] = vec(w)
    return first, cond, N


def feasible_prep(layout):
    """U: |0> -> uniform superposition of all ramp-feasible schedules."""
    first, cond, _ = path_amplitudes(layout.k, layout.T, layout.b)
    for a in range(layout.n):
        wires0 = layout.reg_wires(layout.reg(0, a))
        qml.MottonenStatePreparation(first, wires=wires0)
        for t in range(1, layout.T):
            prev = layout.reg_wires(layout.reg(t - 1, a))
            cur = layout.reg_wires(layout.reg(t, a))
            for i in range(layout.k):
                qml.ctrl(qml.MottonenStatePreparation(cond[(t, i)], wires=cur),
                         control=prev, control_values=Layout.bits(i, layout.b))


def zero_phase(beta, wires):
    """exp(-i beta) on |0...0>, identity elsewhere."""
    for w in wires:
        qml.PauliX(w)
    if len(wires) == 1:
        qml.PhaseShift(-beta, wires=wires[0])
    else:
        qml.ctrl(qml.PhaseShift(-beta, wires=wires[-1]), control=wires[:-1])
    for w in wires:
        qml.PauliX(w)


def grover_mixer(beta, layout):
    """U exp(-i beta |0><0|) U^dagger = exp(-i beta |psi0><psi0|)."""
    qml.adjoint(feasible_prep)(layout)
    zero_phase(beta, layout.data_wires)
    feasible_prep(layout)


def feasible_state(layout):
    """|psi0> as a vector over data basis states (classical counterpart
    of feasible_prep, used by the simulator)."""
    first, cond, _ = path_amplitudes(layout.k, layout.T, layout.b)
    # registers in order r = t*n + a; amplitudes factorize per register
    Z = layout.all_registers()
    psi = np.ones(len(Z))
    for a in range(layout.n):
        psi = psi * first[Z[:, layout.reg(0, a)]]
        for t in range(1, layout.T):
            prev, cur = Z[:, layout.reg(t - 1, a)], Z[:, layout.reg(t, a)]
            table = np.zeros((1 << layout.b, 1 << layout.b))
            for i in range(layout.k):
                table[i] = cond[(t, i)]
            psi = psi * table[prev, cur]
    return psi.astype(complex)


# ---------------------------------------------------------------------------
# Full QAOA circuit
# ---------------------------------------------------------------------------
def init_fn(programs):
    lay = programs.layout
    return (lambda _p: x_init(lay)) if programs.variant == 'x' else \
        (lambda _p: feasible_prep(lay))


def mixer_fn(programs):
    lay = programs.layout
    return (lambda beta: x_mixer(beta, lay)) if programs.variant == 'x' else \
        (lambda beta: grover_mixer(beta, lay))


def qaoa_circuit(programs, gammas, betas, boxed=True):
    """Initial state, then p layers of phase operator and mixer."""
    lay = programs.layout
    init_label = 'H' if programs.variant == 'x' else 'U_feas'
    mixer_label = 'X mixer' if programs.variant == 'x' else 'Grover mixer'
    if boxed:
        Block(0.0, wires=lay.data_wires, fn=init_fn(programs), text=init_label)
    else:
        init_fn(programs)(0.0)
    for gamma, beta in zip(gammas, betas):
        phase_operator(programs, gamma, boxed=boxed)
        if boxed:
            Block(beta, wires=lay.data_wires, fn=mixer_fn(programs),
                  text=mixer_label)
        else:
            mixer_fn(programs)(beta)
