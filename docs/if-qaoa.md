# IF-QAOA (Indicator-Function QAOA) for the Redispatch Problem

Status: first implementation and first experiments (2026-11-28). Python 3, numpy 2.5.3, scipy 1.18.1 (stored per run in the JSON files).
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

Console output of each run is in the matching `.log` file. Analysis A1:
`python docs/results/if_qaoa/near_optimal_mass.py > docs/results/if_qaoa/A1_near_optimal_mass.log` (from the repository root).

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

Run time (single thread, `OMP_NUM_THREADS=1`): E1 ≈ 17 s, E3 ≈ 16 s, E2 ≈ 102 s,
E4 ≈ 20 s. *Note:* running several jobs in parallel with multithreaded BLAS
oversubscribed the 4 cores and slowed the runs down by more than an order of
magnitude; the reported runs were therefore executed with one thread each.

### 5.3 Results

All numbers are copied from the `.log`/`.json` files in `docs/results/if_qaoa/`.

**E1 – `small.json`, one-hot ansatz, ramp in the indicator, O soft**

| weights | p | ⟨H⟩ | P(feasible) | P(optimum) | ratio |
|---|---|---|---|---|---|
| (1,0,0,100) | 0 | −0.452 | 0.605 | 0.012 | 0.747 |
| | 1 | −0.764 | 0.926 | 0.028 | 0.825 |
| | 3 | −0.909 | 0.990 | 0.042 | 0.918 |
| | 5 | −0.933 | 0.997 | 0.038 | 0.935 |
| (1,0,100,100) | 0 | −0.452 | 0.605 | 0.012 | 0.747 |
| | 1 | −0.764 | 0.926 | 0.030 | 0.825 |
| | 3 | −0.909 | 0.990 | 0.104 | 0.918 |
| | 5 | −0.945 | 0.998 | 0.192 | 0.946 |
| (1,10,100,100) | 5 | −0.945 | 0.998 | 0.192 | 0.946 |

In every case the best of 1 000 samples was the exact optimum (rank 1) for all $p \ge 0$.

**E2 – `small.json`, plain X mixer (indicator = one-hot ∧ ramp)**

| weights | p | P(feasible) | P(outside one-hot) | P(optimum) | ratio |
|---|---|---|---|---|---|
| (1,0,0,100) | 0 | 0.012 | 0.980 | 0.0002 | 0.747 |
| | 5 | 0.357 | 0.638 | 0.0096 | 0.854 |
| (1,0,100,100) | 0 | 0.012 | 0.980 | 0.0002 | 0.747 |
| | 5 | 0.324 | 0.671 | 0.0059 | 0.869 |
| (1,10,100,100) | 5 | 0.357 | 0.638 | 0.0080 | 0.854 |

Best of 1 000 samples: rank 1 from $p=1$ (first weights) or $p=2$ (others) on.

**E3 – `small.json`, one-hot ansatz, ramp *and* line limits in the indicator**

Only 28 of 81 schedules are feasible. Because $O=0$ for all of them, $\mu_O$ no
longer matters and the first two weight sets give the same problem. The optimum
for (1,0,0,100) changes from (2,0,2,1), F=70, to (1,1,1,2), F=110, because (2,0,2,1)
overloads the line (O = 2 in E1, allowed there because $\mu_O = 0$).

| weights | p | P(feasible) | P(optimum) | ratio |
|---|---|---|---|---|
| (1,0,0,100) and (1,0,100,100) | 0 | 0.346 | 0.012 | 0.681 |
| | 1 | 0.681 | 0.037 | 0.786 |
| | 3 | 0.974 | 0.102 | 0.865 |
| | 5 | 0.995 | 0.210 | 0.928 |
| (1,10,100,100) | 5 | 0.988 | 0.162 | 0.913 |

**E4 – SimBench seed 7 (30 qubits), one-hot ansatz, weights (1,0,100,100)**

| p | ⟨H⟩ | P(feasible) | P(optimum) | ratio | best of 1 000 (rank) |
|---|---|---|---|---|---|
| 0 | −0.118 | 0.141 | 0.00006 | 0.838 | 4 |
| 1 | −0.353 | 0.413 | 0.0002 | 0.853 | 9 |
| 2 | −0.573 | 0.655 | 0.0005 | 0.874 | 2 |
| 3 | −0.740 | 0.830 | 0.0008 | 0.891 | 1 |
| 4 | −0.839 | 0.930 | 0.0009 | 0.902 | 2 |

(p=0 value 0.00006 = 1/15 625; the log rounds it to 0.0001.)

**A1 – distribution over the best schedules** (`near_optimal_mass.py`,
`A1_near_optimal_mass.log`; recomputed from the stored angles of E1)

For (1,0,0,100) at p=5:

| schedule | F | h | P |
|---|---|---|---|
| (2,0,2,1) optimum | 70 | −1.00000 | 0.038 |
| (1,1,2,1) | 90 | −0.99985 | 0.151 |
| (1,1,1,2) | 110 | −0.99969 | 0.151 |
| (0,2,1,2) | 130 | −0.99954 | 0.038 |
| (2,0,2,0) | 10 040 | −0.92327 | 0.012 |

The same four schedules (all with $D=0$) form the cluster $h<-0.99$ for all three
weight sets; together they carry 0.38–0.47 of the probability at p=5. Within
the cluster the probabilities are 0.151/0.151/0.038/0.038 (or 0.192/0.191/0.045/0.045)
and follow the *schedules*, not their cost: (1,1,1,2) and (1,1,2,1) are always the
likely pair, whichever of the four is optimal.

### 5.4 Findings

**F1 – Correctness.** For every instance and weight set the minimum of the IF
diagonal equals the exact optimum from enumeration (§5.2). The shift by $F_{ub}$
(§3.3) is necessary; without it the ground state would be infeasible.

**F2 – Feasibility is learned quickly with the one-hot ansatz.** P(feasible)
rises from 0.61 to 0.99 at p=3 (E1) and from 0.14 to 0.93 at p=4 (E4).
Infeasible states have $h=0$, feasible states $h<0$, so minimising $\langle H\rangle$
moves probability out of the infeasible set first.

**F3 – The one-hot ansatz is the main gain; the X mixer is far worse.** With the
same indicator, the X mixer reaches only P(feasible) 0.32–0.36 at p=5 and
P(optimum) 0.006–0.010, below the *uniform* one-hot initial state of E1 (0.012).
With the X mixer 98 % of the initial state lies outside one-hot and, being
mapped to $h=0$, gives no signal. Cost: the one-hot ansatz needs W-state
preparation and XY mixers, which are harder to implement than X rotations.

**F4 – Near-degenerate costs: QAOA finds "D = 0", not the C/O optimum.**
With $\lambda_D = 100$ the demand term dominates $F$ (small: $\lambda_D D$ up to
1.3·10⁵ vs. $\mu_C C \le 160$, $\mu_O O \le 200$; SimBench: up to 4.8·10⁸ vs.
3.3·10⁵ and 200). After normalisation all schedules with $D=0$ lie within
$5\cdot10^{-4}$ of $h=-1$ (A1). With $\gamma = O(1)$ their phases are practically
equal, so QAOA cannot tell them apart. Probability concentrates on the cluster,
but inside it the split is fixed by the mixer and the instance structure
(A1), not by $C$ or $O$. Consequences:
* P(optimum) is not monotone in $p$ (E1, (1,0,0,100): 0.042 at p=3, 0.033 at p=4),
  although ⟨H⟩ decreases monotonically. The optimiser minimises ⟨H⟩, which
  hardly changes when mass moves inside the cluster.
* P(optimum) is high only when the optimum happens to be one of the favoured
  schedules (E1, (1,0,100,100): 0.19) and low otherwise (E1, (1,0,0,100): 0.04).
* In E4, 109 feasible schedules lie in $h<-0.99$ and 14 in $h<-0.999$.
  P(optimum) = 0.0009 at p=4 is 14× the uniform value but small in absolute terms;
  with 1 000 shots the optimum is sampled with probability $1-(1-0.0009)^{1000}\approx 0.6$,
  which explains why it was found at p=3 but not at p=4 (rank 2 instead).

**F5 – Hard line limits are easy to add.** Making the line limits hard (E3) only
changes the indicator. The feasible set shrinks from 49 to 28 schedules and P(optimum)
at p=5 is 0.21. This is the "IF-QAOA for all inequality constraints" variant from
the feedback; the soft variant (E1) keeps the original model of Lee et al.

### 5.5 Limitations

* **Enumeration:** $h(z)$ is computed for all $k^{nT}$ schedules. This is only
  possible for small instances and is a simulation device (§3.5).
* **Exact mixer:** the XY ring mixer is applied as an exact matrix exponential per
  block; a hardware implementation would Trotterise it (e.g. odd/even ring).
* **No noise**, ideal statevector; no gate counts or circuit depths yet.
* **Local optimiser:** L-BFGS-B with 7 starts per depth; better angles may exist.
* **One instance per size**, one SimBench instance; no statistics over instances.
* **Tie at the worst feasible schedule:** it has $h=0$ like infeasible states (§3.3).

### 5.6 Next steps (not done yet)

1. Make the near-degeneracy problem (F4) explicit: normalise C, W, O, D separately
   (as `get_qubo_obj_normed` of the original repository does) or use a rank/log
   transform of $F$ on the feasible set, and repeat E1/E4.
2. Run the penalty baseline and GM-QAOA on the same instances and metrics.
3. Count gates and depth for the indicator circuits (ramp comparator, line comparators).
4. More instances (several SimBench seeds), and report mean and spread.
