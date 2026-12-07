"""Shared helper: binary encoding of the variables (no Prog-QAOA step).

The problem description itself (Prog-QAOA step 1: variables, objective,
constraints) is text in docs/prog-qaoa.md, section 1. This module only
holds what the other steps share:

  * Layout: one integer register z[t,a] in {0, ..., k-1} per time step
    t and generator a, stored in b = ceil(log2 k) qubits (binary
    encoding, not one-hot). Register r = t*n + a, i.e. the same
    (time, generator) order as the state tuples of RedispatchInstance.
  * is_valid / is_ramp_feasible: the constraints z < k and
    |z[t+1,a] - z[t,a]| <= 1 as checks over basis states.
  * exact_objective / load_instance / load_json: reference optimum and
    instance loading (JSON or SimBench, as in qubo_adapter.py).

Qubit / basis-state convention used everywhere in examples/prog_qaoa:
  * register r has wires z_{t},{a}[j], j = 0 (least significant bit)
    ... b-1; data_wires lists them register by register, most
    significant bit first,
  * a data basis index s is read big-endian over data_wires (the
    PennyLane convention for qml.state()), so register r holds
    (s >> (b*(R-1-r))) & (2^b - 1) with R = n*T registers.
"""
from dataclasses import dataclass
import json
import sys
from pathlib import Path

import numpy as np

EXAMPLES = Path(__file__).resolve().parents[1]
ROOT = EXAMPLES.parent
for _path in (EXAMPLES, ROOT / 'package'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from classical_solver import enumerate_feasible, weighted_score  # noqa: E402
from redispatch_instance import RedispatchInstance  # noqa: E402

DEFAULT_WEIGHTS = [1, 0, 100, 100]   # as in qubo_adapter.py (C, W, O, D)


@dataclass(frozen=True)
class Layout:
    """Wires and basis-state decoding for T x n integer registers."""
    T: int
    n: int
    k: int

    @property
    def b(self):
        """Qubits per register: ceil(log2 k), at least 1."""
        return max(1, int(np.ceil(np.log2(self.k))))

    @property
    def R(self):
        return self.T * self.n

    @property
    def n_data(self):
        return self.R * self.b

    def reg(self, t, a):
        return t * self.n + a

    def reg_wires(self, r):
        """Wires of register r, most significant bit first."""
        t, a = divmod(r, self.n)
        return [f'z_{t},{a}[{j}]' for j in reversed(range(self.b))]

    @property
    def data_wires(self):
        return [w for r in range(self.R) for w in self.reg_wires(r)]

    @staticmethod
    def bits(value, width):
        """Bits of value, most significant first (matches reg_wires)."""
        return [(value >> j) & 1 for j in reversed(range(width))]

    def registers(self, index):
        """Register values for basis index/indices s -> (..., R) array."""
        s = np.asarray(index, dtype=np.int64)[..., None]
        shift = self.b * (self.R - 1 - np.arange(self.R))
        return (s >> shift) & ((1 << self.b) - 1)

    def index(self, states):
        """Basis index of a state tuple (t, a order)."""
        s = 0
        for v in states:
            s = (s << self.b) | int(v)
        return s

    def all_registers(self):
        """Register values of all 2^n_data basis states."""
        return self.registers(np.arange(1 << self.n_data))


def is_valid(Z, layout):
    """Domain z < k for every register (array over basis states)."""
    return np.all(Z < layout.k, axis=-1)


def is_ramp_feasible(Z, layout):
    """Domain and ramp |z[t+1,a] - z[t,a]| <= 1 for every (t, a)."""
    Z = np.asarray(Z)
    ok = is_valid(Z, layout)
    n = layout.n
    for t in range(layout.T - 1):
        d = Z[..., (t + 1) * n:(t + 2) * n] - Z[..., t * n:(t + 1) * n]
        ok &= np.all(np.abs(d) <= 1, axis=-1)
    return ok


def exact_objective(inst, layout, weights):
    """Feasibility mask and exact weighted objective (NaN if infeasible)
    for all basis states, from RedispatchInstance.evaluate via the
    enumeration of classical_solver.py."""
    N = layout.n_data
    feasible = np.zeros(1 << N, dtype=bool)
    objective = np.full(1 << N, np.nan)
    records = enumerate_feasible(inst.T, inst.n, inst.k,
                                 inst.evaluate, inst.is_feasible)
    for states, terms in records:
        s = layout.index(states)
        feasible[s] = True
        objective[s] = weighted_score(terms, weights)
    return feasible, objective, records


def load_instance(args):
    """JSON file or SimBench, as in qubo_adapter.py. Returns
    (instance, {case name: weights}, metadata or None)."""
    if args.simbench:
        print('SimBench power flow + S.npy (as in Lee et al.)...', flush=True)
        inst, meta = RedispatchInstance.from_simbench(
            seed=args.seed, time_steps=[8 * t for t in range(args.T)],
            grid=args.grid, gens=args.gens, states=args.states)
        cases = {'Illustrative fixed weights': DEFAULT_WEIGHTS}
    else:
        data = json.loads(Path(args.input).read_text(encoding='utf-8-sig'))
        inst = RedispatchInstance(**data['instance'])
        cases = data.get('weights', {'Default': DEFAULT_WEIGHTS})
        meta = None
    if getattr(args, 'case', None):
        if args.case not in cases:
            raise SystemExit(f'error: unknown --case {args.case!r}; '
                             f'choose from {list(cases)}')
        cases = {args.case: cases[args.case]}
    if getattr(args, 'weights', None) is not None:
        cases = {'Custom weights': list(args.weights)}
    return inst, cases, meta


def load_json(path):
    """Instance from a JSON file (helper for tests and draw_circuits)."""
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    return RedispatchInstance(**data['instance']), data.get('weights', {})
