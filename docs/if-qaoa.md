# IF-QAOA (Indicator-Function QAOA) for the Redispatch Problem

Status: first implementation and first experiments (2026-11-28).
Code: `examples/if_qaoa.py` · Raw results: `docs/results/if_qaoa/` · Branch: `IF-QAOA`.

This note documents *what* was built, *why* it is built this way, *how* the
experiments were run, and *what* was found, so that every step can be
reproduced and cited in the written report.

---

## 1. Problem

We minimise the weighted redispatch objective of Lee et al. (see
[objectives-and-qubo.md](objectives-and-qubo.md)):

$$
F(z) \;=\; \mu_C \underbrace{\sum_{t,a} c_a P_{t,a}}_{C}
\;+\; \mu_W \underbrace{\gamma \sum_{t,a} u_{t,a}}_{W}
\;+\; \mu_O \underbrace{\sum_{t,\ell} o_{t,\ell}}_{O}
\;+\; \lambda_D \underbrace{\sum_t \big(P_t - \tau_t\big)^2}_{D}
$$

A schedule $z = (s_{t,a})$ selects one of $k$ output levels for every
generator $a$ and time step $t$; $P_{t,a}$ is the output of that level.
In the binary encoding each pair $(t,a)$ is a block of $k$ qubits.

Constraints:

| Constraint | Type | Form |
|---|---|---|
| One-hot | equality | each $(t,a)$ block has exactly one 1 |
| Ramp | inequality | $\lvert s_{t+1,a} - s_{t,a}\rvert \le 1$ |
| Line limits (optional, `--hard-lines`) | inequality | $\sum_a S_{\ell a} P_{t,a} < M_{\ell t}$ for all $\ell, t$ (i.e. $O = 0$) |

By default line overloads are **not** a hard constraint: they are counted in
$O$ and penalised by $\mu_O$, exactly as in the original model.

## 2. Supervisor feedback that defined the approach

> IF-QAOA für alle Ungleichungs-Constraints. IF-QAOA kombiniert zum One-Hot-Ansatz
> (Vorteil: hard coden, indem man den Kostenoperator händisch verändert).
> Kostenoperator ist eigentlich Diagonalmatrix, kann aber klassisch beliebig
> manipuliert werden. Kostenfunktion nehmen, dann Indikatorfunktion davor
> ranmultiplizieren, die für alle invaliden Lösungen eine 0 dranmultipliziert
> (ansonsten, falls zulässig, = 1).

Translation into the design:

1. **Equality constraint (one-hot)** → handled by the *ansatz* (initial state + mixer), not by the cost operator.
2. **Inequality constraints (ramp, optionally lines)** → handled by an *indicator function* in the cost operator.
3. The cost operator is diagonal, so it is written down directly from classically computed values ("hard-coded").

## 3. How IF-QAOA works, and why

### 3.1 QAOA in one paragraph

QAOA prepares
$\lvert\psi(\boldsymbol\gamma,\boldsymbol\beta)\rangle = \prod_{l=1}^{p} e^{-i\beta_l H_M} e^{-i\gamma_l H_C}\,\lvert\psi_0\rangle$.
$H_C$ is diagonal in the computational basis, $H_C\lvert z\rangle = h(z)\lvert z\rangle$,
so $e^{-i\gamma H_C}$ only gives every basis state a *phase* $e^{-i\gamma h(z)}$.
The mixer $H_M$ lets amplitudes flow between basis states; through
interference, amplitude accumulates on states whose phases are favourable.
A classical optimiser tunes $(\boldsymbol\gamma,\boldsymbol\beta)$ to minimise
$\langle H_C\rangle$. Measuring the state then yields low-cost $z$ with high probability.

**Key point:** the algorithm only ever "sees" the numbers $h(z)$. Anything we
write onto the diagonal is the problem the circuit solves.

### 3.2 The indicator function

Standard (penalty) QAOA uses $h(z) = F(z) + \lambda\cdot\text{violation}(z)$,
where inequalities need slack qubits and $\lambda$ must be tuned.
IF-QAOA instead multiplies by an indicator:

$$
\mathbb 1(z) = \begin{cases}1 & z \text{ satisfies all inequality constraints}\\ 0 & \text{otherwise}\end{cases}
$$

Infeasible states thus get a *constant* value: no matter what $\gamma$ is,
they all receive the same phase, carry no information about the objective,
and do not interfere constructively with good solutions.
There are no slack qubits and no penalty weight.

### 3.3 Why we shift the objective first (important for minimisation)

The feedback says "multiply by 0 for invalid solutions". Literally applied to
our objective, $h(z) = \mathbb 1(z)\,F(z)$ **would be wrong**: $F \ge 0$, so
every infeasible state would get $h = 0 \le F(\text{optimum})$ and become the
ground state. The original IF-QAOA (Bourreau, Fleury, Lacomme; knapsack)
*maximises*, where 0 is the worst value, so the issue does not arise there.

We therefore use the equivalent maximisation form, negated:

$$
h(z) \;=\; \frac{\mathbb 1(z)\,\big(F(z) - F_{ub}\big)}{F_{ub} - F_{\min}},
\qquad F_{ub} = \max_{z\ \text{feasible}} F(z),\quad F_{\min} = \min_{z\ \text{feasible}} F(z).
$$

* feasible $z$: $h(z) \in [-1, 0]$, the optimum has $h = -1$;
* infeasible $z$: $h(z) = 0$;
* $\arg\min_z h(z)$ is the true constrained optimum.

The division by $F_{ub}-F_{\min}$ only rescales $\gamma$ to a range of order $[0, 2\pi]$.
Limitation of this choice: the *worst* feasible state also has $h = 0$, i.e. it
is tied with the infeasible ones (it is irrelevant for the optimum).

### 3.4 One-hot ansatz (equality constraint by construction)

Instead of penalising one-hot violations, the state never leaves the one-hot subspace:

* **Initial state:** each $(t,a)$ block is in the W state
  $\tfrac1{\sqrt k}(\lvert 10\ldots0\rangle + \ldots + \lvert 0\ldots01\rangle)$,
  i.e. uniform over the $k$ levels.
* **Mixer:** XY ring mixer in every block,
  $H_M = \sum_{t,a}\sum_{i}\tfrac12\big(X_iX_{i+1} + Y_iY_{i+1}\big)$ (indices mod $k$).
  It swaps $\lvert e_i\rangle \leftrightarrow \lvert e_{i+1}\rangle$, so it preserves
  the number of ones per block. Restricted to the one-hot subspace it is the adjacency
  matrix of a ring on the $k$ levels.

Hence the dynamics live in a space of dimension $k^{nT}$ instead of $2^{nkT}$,
and the indicator only has to check the inequalities.
For comparison, `--ansatz x` uses the plain X mixer on all $nkT$ qubits from
$\lvert +\rangle^{\otimes N}$; then the indicator also has to check one-hot.

### 3.5 What "hard-coding the cost operator" means here

In the statevector simulation $h(z)$ is computed classically for all $k^{nT}$
schedules (exact $C, W, O, D$ via `RedispatchInstance.evaluate`, ramp via
`RedispatchInstance.is_feasible`) and applied as a phase vector. This is exact,
but it presupposes enumeration and is therefore a **simulation device, not a
scalable algorithm**: on hardware, $\mathbb 1(z)$ must be computed by a reversible
circuit (comparator / oracle into an ancilla) that controls the phase. The ramp
indicator is local (one generator, two neighbouring time steps) and thus cheap;
line limits involve all generators and need arithmetic (adders, comparators).

## 4. Implementation (`examples/if_qaoa.py`)

| Step | Function | Notes |
|---|---|---|
| Diagonal | `build_if_diagonal` | enumerates $k^{nT}$ schedules, order (time, generator); returns $F$, $\mathbb 1$, $h$, $F_{\min}$, $F_{ub}$ |
| Full space (X mixer) | `full_space_diagonal` | maps all $2^{nkT}$ bit strings; non-one-hot → $h=0$ |
| Mixer | `ring_xy_generator` | $k\times k$ ring adjacency (for $k=3$ = complete graph) |
| Simulation | `QAOASim` | statevector; mixer applied exactly as $e^{-i\beta B}$ on each block (no Trotter error) |
| Optimisation | `optimise` | $p = 1,\dots,P$; starts: interpolation of the $p-1$ optimum, a linear ramp, `--restarts` random; L-BFGS-B (finite-difference gradients); best $\langle H\rangle$ kept |
| Metrics | `report` | see 5.2 |

Reproducibility: the random generator is `numpy.random.default_rng(seed)`
(seed = `--seed`, default 0); with `--output` every run stores command, arguments,
library versions, instance, all metrics and the optimal angles $(\gamma, \beta)$ as JSON.

## 5. Experiments

### 5.1 Setup

Run from `examples/` (Python, numpy and scipy versions are stored in each JSON):

```bash
python if_qaoa.py legacy/instances/small.json --p 5 --output ../docs/results/if_qaoa/E1_small_onehot.json
python if_qaoa.py legacy/instances/small.json --ansatz x --p 5 --output ../docs/results/if_qaoa/E2_small_x.json
python if_qaoa.py legacy/instances/small.json --p 5 --hard-lines --output ../docs/results/if_qaoa/E3_small_onehot_hardlines.json
python if_qaoa.py legacy/instances/simbench_seed7_T2.json --p 4 --output ../docs/results/if_qaoa/E4_simbench7_onehot.json
```

Console output of each run is in the matching `.log` file.

| Instance | n | T | k | qubits $nkT$ | one-hot schedules $k^{nT}$ | ramp-feasible |
|---|---|---|---|---|---|---|
| `small.json` (hand-built) | 2 | 2 | 3 | 12 | 81 | 49 |
| `simbench_seed7_T2.json` (SimBench, Lee et al. pipeline) | 3 | 2 | 5 | 30 | 15 625 | 2 197 |

Weights $(\mu_C, \mu_W, \mu_O, \lambda_D)$ are those stored in the instance files:
`small.json`: (1,0,0,100), (1,0,100,100), (1,10,100,100); SimBench: (1,0,100,100).

### 5.2 Metrics

| Metric | Definition |
|---|---|
| $\langle H\rangle$ | $\sum_z P(z)\,h(z)$, the quantity the optimiser minimises ($-1$ = all mass on the optimum) |
| P(feasible) | probability of measuring a state with $\mathbb 1(z)=1$ (and one-hot) |
| P(optimum) | probability of measuring an optimal schedule |
| E[F \| feasible] | expected objective conditioned on a feasible outcome |
| ratio | $(F_{ub} - E[F\mid\text{feasible}])/(F_{ub}-F_{\min})$; 1 = optimum, 0 = worst feasible |
| best of shots | best feasible schedule among 1 000 simulated measurements, with its rank among all feasible schedules |

$p=0$ is the initial state (uniform over one-hot schedules, or over all bit
strings for the X mixer) and serves as the random-guessing baseline.

Correctness check: the optimum reported by `if_qaoa.py` (minimum of $h$) was
compared with the exact optimum from `classical_solver.py` (Z enumeration) for
all weight sets of both instances; they agree (`small`: (2,0,2,1) F=70;
(1,1,1,2) F=110; (1,1,1,2) F=210; SimBench: (3,4,1,3,3,0) F=156 932.06).

RESULTS_PLACEHOLDER
