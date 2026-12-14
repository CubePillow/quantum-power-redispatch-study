"""Prog-QAOA step 2 - program preparation.

For the objective and for every constraint we write a small classical
program (Bako et al., Sec. 2). The circuit of step 3 (circuits.py)
implements exactly these programs: it computes the value into a
register, applies a Z phase proportional to it and uncomputes. The
explicit pseudo-Boolean (QUBO) form of the functions is never needed.

All programs are vectorized: Z is an array (..., R) of register values
(see encoding.Layout), so one call evaluates one schedule or all 2^N
basis states. A register value >= k (possible with the X mixer when k is
not a power of two) contributes nothing to C, W, O, D; it is penalized
by the domain program instead.

Programs (pseudocode in docs/prog-qaoa.md):

  Cost C            for t, a: for i: flag <- [z[t,a] = i]; yield c_a p[a,i]
  Switching W       for t<T-1, a: for i != j: flag <- [z[t,a]=i and
                    z[t+1,a]=j]; yield sf |p[a,j] - p[a,i]|
  Overload O        for t, l: acc <- -M[l,t] + sum_a S[l,a] p[a,z[t,a]]
                    (fixed point); yield [acc >= 0]; uncompute acc
  Demand D          for t: acc <- -tau[t] + sum_a p[a,z[t,a]];
                    yield acc^2; uncompute acc
  Ramp (penalty)    for t<T-1, a: for i, j < k, |i-j| > 1:
                    flag <- [z[t,a]=i and z[t+1,a]=j]; yield A
  Domain (penalty)  for t, a: for i in k..2^b-1: flag <- [z[t,a]=i]; yield A

O and D share one subroutine, the fixed-point weighted sum
(FixedPointSum): it is the only place where the programs approximate
the real-valued model, and choose_sum() picks the resolution so that the
overload indicator is exact on every configuration (checked).
"""
from dataclasses import dataclass, field, replace
from itertools import product
from math import gcd
import warnings

import numpy as np

if __package__:
    from .encoding import Layout, is_ramp_feasible, is_valid
else:
    from encoding import Layout, is_ramp_feasible, is_valid

VARIANTS = ('x', 'grover')


# ---------------------------------------------------------------------------
# Fixed-point weighted sum (shared by the overload and demand programs)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FixedPointSum:
    """acc = offset + sum_a terms[a][z_a]  (integers, unit delta),
    kept in an m-bit two's complement register, so the real value is
    acc * delta and wraps modulo 2^m exactly like the quantum adder.
    terms[a][i] is defined for i < k; other register values add 0."""
    delta: float
    m: int
    offset: int
    terms: tuple
    exact: bool          # integers represent the real values exactly
    checked: bool        # criterion verified on all configurations
    max_error: float     # largest |quantized - exact| of the program value
    valid: bool = True   # criterion met (checked) or accuracy bound met

    def lookup(self, width):
        """terms padded to 2^width entries (invalid values add 0)."""
        table = np.zeros((len(self.terms), 1 << width), dtype=np.int64)
        for a, row in enumerate(self.terms):
            table[a, :len(row)] = row
        return table

    def value(self, Zt, width):
        """Signed register content for time-slice registers Zt (..., n)."""
        table = self.lookup(width)
        acc = self.offset + sum(table[a][Zt[..., a]]
                                for a in range(len(self.terms)))
        return wrap(acc, self.m)


def wrap(x, m):
    """Two's complement interpretation of x modulo 2^m."""
    x = np.asarray(x, dtype=np.int64) & ((1 << m) - 1)
    return np.where(x >= 1 << (m - 1), x - (1 << m), x)


def bits_for(lo, hi):
    """Smallest m such that [lo, hi] fits into m-bit two's complement."""
    m = 1
    while not (-(1 << (m - 1)) <= lo and hi <= (1 << (m - 1)) - 1):
        m += 1
    return m


def _configs(values, limit):
    """All sums sum_a values[a][i_a]; None if there are more than limit."""
    count = int(np.prod([len(v) for v in values]))
    if count > limit:
        return None
    sums = np.zeros(1)
    for row in values:
        sums = (sums[:, None] + np.asarray(row)[None, :]).ravel()
    return sums


def choose_sum(values, target, kind, m_max=24, tol=1e-3,
               limit=2_000_000):
    """Resolution for acc = -target + sum_a values[a][z_a].

    kind='sign'   (overload): the quantized sign test acc >= 0 must
                  equal the exact test sum >= target on every
                  configuration.
    kind='square' (demand): the largest error of acc^2 must be at most
                  tol * (largest exact square).

    First tries an exact integer grid (gcd of all values, e.g. 10 MW
    steps); otherwise increases m until the criterion holds.
    Configurations include the value 0 of an invalid register, so the
    register never overflows.
    """
    values = [list(map(float, row)) for row in values]
    padded = [row + [0.0] for row in values]
    exact_sums = _configs(values, limit)
    all_sums = _configs(padded, limit)
    span = np.abs(np.concatenate([
        exact_sums - target if exact_sums is not None else
        [sum(max(map(abs, r)) for r in values) + abs(target)]])).max()
    span = max(float(span), 1e-9)

    def build(delta, exact):
        terms = tuple(tuple(int(round(v / delta)) for v in row)
                      for row in values)
        offset = int(round(-target / delta))
        lo_hi = []
        if all_sums is not None:
            q = _configs([list(r) + [0] for r in terms], limit) + offset
            lo_hi = [q.min(), q.max()]
        else:   # bound without enumeration
            lo_hi = [offset + sum(min(r + (0,)) for r in terms),
                     offset + sum(max(r + (0,)) for r in terms)]
        m = bits_for(int(lo_hi[0]), int(lo_hi[1]))
        if exact_sums is None:
            # cannot enumerate: accept only an exact grid or a delta whose
            # total rounding error (n+1 rounded terms) is below tol * span
            ok = exact or delta * (len(values) + 1) <= tol * span
            return FixedPointSum(delta, m, offset, terms, exact, False,
                                 np.nan, ok), ok
        q = _configs([list(r) for r in terms], limit) + offset
        if kind == 'sign':
            ok = np.array_equal(q >= 0, exact_sums >= target)
            err = float(np.abs(q * delta - (exact_sums - target)).max())
        else:
            ex = (exact_sums - target) ** 2
            err = float(np.abs((q * delta) ** 2 - ex).max())
            ok = err <= tol * max(1.0, float(ex.max()))
        return FixedPointSum(delta, m, offset, terms, exact, True, err,
                             bool(ok)), ok

    # 1) exact integer grid
    scale = 1e6
    raw = [v for row in values for v in row] + [float(target)]
    ints = [round(v * scale) for v in raw]
    if all(abs(v * scale - i) < 1e-3 for v, i in zip(raw, ints)):
        g = 0
        for i in ints:
            g = gcd(g, abs(int(i)))
        if g > 0:
            fps, ok = build(g / scale, True)
            if ok and fps.m <= m_max:
                return fps
    # 2) grow the register until the criterion holds
    fps = None
    for m in range(2, m_max + 1):
        room = (1 << (m - 1)) - 1 - (len(values) + 1)
        if room <= 0:
            continue
        fps, ok = build(span / room, False)
        if ok and fps.m <= m_max:
            return fps
    warnings.warn(f'choose_sum ({kind}): no resolution up to m_max={m_max} '
                  'meets the criterion; the program value is approximate')
    return replace(fps, valid=False)


# ---------------------------------------------------------------------------
# The programs
# ---------------------------------------------------------------------------
def _lookup(row, width):
    table = np.zeros(1 << width)
    table[:len(row)] = row
    return table


def cost_program(inst, layout, Z):
    """C: for t, a, i: yield c_a * p[a,i] if z[t,a] = i (exact)."""
    total = np.zeros(Z.shape[:-1])
    for a in range(inst.n):
        table = _lookup([inst.unit_costs[a] * p for p in inst.outputs[a]],
                        layout.b)
        for t in range(inst.T):
            total += table[Z[..., layout.reg(t, a)]]
    return total


def switch_pairs(inst, a, adjacent_only):
    """(i, j, sf*|p[a,j]-p[a,i]|) for the pairs the program checks."""
    p = inst.outputs[a]
    return [(i, j, inst.switch_factor * abs(p[j] - p[i]))
            for i in range(inst.k) for j in range(inst.k)
            if i != j and (abs(i - j) == 1 or not adjacent_only)
            and p[i] != p[j]]


def switch_program(inst, layout, Z, adjacent_only=False):
    """W: for t<T-1, a, (i,j): yield sf|p_j - p_i| if (z_t, z_t+1) = (i, j).
    adjacent_only: only |i-j| = 1 (enough inside the ramp-feasible
    subspace, i.e. for the Grover variant)."""
    total = np.zeros(Z.shape[:-1])
    for a in range(inst.n):
        for t in range(inst.T - 1):
            z0, z1 = Z[..., layout.reg(t, a)], Z[..., layout.reg(t + 1, a)]
            for i, j, w in switch_pairs(inst, a, adjacent_only):
                total += w * ((z0 == i) & (z1 == j))
    return total


def overload_program(sums, layout, Z, n):
    """O: for (t, l): acc = L - M (fixed point); yield [acc >= 0]."""
    total = np.zeros(Z.shape[:-1])
    for (t, _l), fps in sums.items():
        total += fps.value(Z[..., t * n:(t + 1) * n], layout.b) >= 0
    return total


def demand_program(sums, layout, Z, n):
    """D: for t: acc = P_t - tau_t (fixed point); yield acc^2."""
    total = np.zeros(Z.shape[:-1])
    for t, fps in sums.items():
        total += (fps.value(Z[..., t * n:(t + 1) * n], layout.b)
                  * fps.delta) ** 2
    return total


def ramp_pairs(k):
    """(i, j) with i, j < k and |i - j| > 1: ramp violations."""
    return [(i, j) for i in range(k) for j in range(k) if abs(i - j) > 1]


def ramp_program(inst, layout, Z):
    """Ramp: number of (t, a) with valid z and |z[t+1,a] - z[t,a]| > 1."""
    total = np.zeros(Z.shape[:-1])
    for a in range(inst.n):
        for t in range(inst.T - 1):
            z0, z1 = Z[..., layout.reg(t, a)], Z[..., layout.reg(t + 1, a)]
            for i, j in ramp_pairs(inst.k):
                total += (z0 == i) & (z1 == j)
    return total


def domain_program(layout, Z):
    """Domain: number of registers holding a value >= k."""
    return (Z >= layout.k).sum(axis=-1).astype(float)


# ---------------------------------------------------------------------------
# All programs of one Prog-QAOA instance
# ---------------------------------------------------------------------------
@dataclass
class RedispatchPrograms:
    """Programs, their fixed-point resolution and the penalty A for one
    instance, weight vector and variant ('x' or 'grover').

    phase(Z) = mu_C C + mu_W W + mu_O O + lambda_D D (+ A * (ramp +
    domain) for the X variant) is the value the phase operator applies,
    exp(-i gamma phase(z) / scale)."""
    inst: object
    weights: tuple
    variant: str
    penalty: float = 1.0          # rho: A = rho * range of f on feasible
    d_tol: float = 1e-3
    support_only: bool = False    # grover: skip the 2^N scan for scale (subspace.py sets it)
    layout: Layout = field(init=False)
    overload: dict = field(init=False)   # (t, l) -> FixedPointSum
    demand: dict = field(init=False)     # t -> FixedPointSum
    A: float = field(init=False)
    scale: float = field(init=False)

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f'variant must be one of {VARIANTS}')
        inst = self.inst
        self.weights = tuple(float(w) for w in self.weights)
        self.layout = Layout(inst.T, inst.n, inst.k)
        self.overload = {
            (t, l): choose_sum([[inst.sensitivity[l][a] * p
                                 for p in inst.outputs[a]]
                                for a in range(inst.n)],
                               inst.limits[l][t], 'sign')
            for t in range(inst.T) for l in range(inst.L)}
        self.demand = {
            t: choose_sum([list(inst.outputs[a]) for a in range(inst.n)],
                          inst.demand[t], 'square', tol=self.d_tol)
            for t in range(inst.T)}
        self.A, self.scale = 0.0, 1.0
        if self.support_only:
            if self.variant != 'grover':
                raise ValueError('support_only is only for the grover variant')
            # scale is set by the caller from the feasible states alone
            # (subspace.GroverSubspace: std of phase over them, as below)
        elif self.layout.n_data <= 24:
            Z = self.layout.all_registers()
            obj = self.objective(Z)
            feas = is_ramp_feasible(Z, self.layout)
            rng = float(obj[feas].max() - obj[feas].min()) if feas.any() else 1.0
            self.A = self.penalty * max(rng, 1.0) if self.variant == 'x' else 0.0
            # normalization of the phase (absorbed into gamma): std over
            # the basis states the initial state covers
            support = np.ones(len(Z), bool) if self.variant == 'x' else feas
            self.scale = float(np.std(self.phase(Z)[support])) or 1.0
        else:
            self.A = self.penalty * self.bound() if self.variant == 'x' else 0.0
            self.scale = max(self.bound(), 1.0)

    # -- program values -----------------------------------------------------
    def terms(self, Z):
        """Program values C, W, O, D, ramp, domain for register array Z."""
        inst, lay = self.inst, self.layout
        adjacent = self.variant == 'grover'
        return {
            'C': cost_program(inst, lay, Z),
            'W': switch_program(inst, lay, Z, adjacent_only=adjacent),
            'O': overload_program(self.overload, lay, Z, inst.n),
            'D': demand_program(self.demand, lay, Z, inst.n),
            'ramp': ramp_program(inst, lay, Z),
            'domain': domain_program(lay, Z),
        }

    def objective(self, Z):
        t = self.terms(Z)
        mu_c, mu_w, mu_o, lam_d = self.weights
        return mu_c * t['C'] + mu_w * t['W'] + mu_o * t['O'] + lam_d * t['D']

    def phase(self, Z):
        """Value the phase operator applies (objective + penalties)."""
        value = self.objective(Z)
        if self.variant == 'x':
            t = self.terms(Z)
            value = value + self.A * (t['ramp'] + t['domain'])
        return value

    def bound(self):
        """Crude upper bound of |objective| (only for huge instances)."""
        inst = self.inst
        mu_c, mu_w, mu_o, lam_d = map(abs, self.weights)
        c = sum(inst.unit_costs[a] * max(inst.outputs[a])
                for a in range(inst.n)) * inst.T
        w = inst.switch_factor * sum(max(o) - min(o) for o in inst.outputs) * inst.T
        d = sum((sum(max(o) for o in inst.outputs) + abs(tau)) ** 2
                for tau in inst.demand)
        return mu_c * c + mu_w * w + mu_o * inst.L * inst.T + lam_d * d

    # -- quantization report -------------------------------------------------
    @property
    def acc_bits(self):
        """Accumulator size: the largest m of the fixed-point sums that
        the phase operator uses (O only if mu_O != 0, D only if
        lambda_D != 0)."""
        _, _, mu_o, lam_d = self.weights
        sizes = ([f.m for f in self.overload.values()] if mu_o else []) \
            + ([f.m for f in self.demand.values()] if lam_d else [])
        return max(sizes, default=0)

    def report(self):
        def status(f, what):
            if f.checked:
                return (f'{what} verified on all configurations' if f.valid
                        else f'{what} FAILED on some configurations (approximate)')
            return ('NOT checked (too many configurations), accuracy bound met'
                    if f.valid else 'NOT checked and accuracy bound NOT met')
        lines = []
        for (t, l), f in self.overload.items():
            lines.append(f'  O t={t} l={l}: m={f.m} bits, delta={f.delta:.6g}, '
                         f"{'exact grid' if f.exact else 'rounded'}, "
                         + status(f, 'sign test'))
        for t, f in self.demand.items():
            lines.append(f'  D t={t}: m={f.m} bits, delta={f.delta:.6g}, '
                         f"{'exact grid' if f.exact else 'rounded'}, max |error of (P-tau)^2| = {f.max_error:.4g}"
                         + ('' if f.valid else ', ' + status(f, 'tolerance')))
        return '\n'.join(lines)

    def check_against_evaluate(self, records):
        """Compare programs with RedispatchInstance.evaluate on feasible
        schedules. Returns max abs error of C, W, O, D."""
        Z = np.array([states for states, _ in records])
        t = self.terms(Z)
        exact = np.array([terms for _, terms in records], dtype=float)
        # W of the Grover variant only checks adjacent pairs, which is
        # complete on ramp-feasible schedules (all records are feasible)
        return {name: float(np.abs(t[name] - exact[:, i]).max())
                for i, name in enumerate('CWOD')}


def all_states_feasible(programs):
    """Mask of ramp-feasible basis states (helper for metrics)."""
    lay = programs.layout
    return is_ramp_feasible(lay.all_registers(), lay)


def valid_mask(programs):
    lay = programs.layout
    return is_valid(lay.all_registers(), lay)


def configurations(inst):
    """All k^n states of one time slice (for documentation/tests)."""
    return np.array(list(product(range(inst.k), repeat=inst.n)))
