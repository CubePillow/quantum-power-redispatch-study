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

### 5.0 Experiment design (how E1–E4 were chosen)

The experiments were designed by us after the implementation, not fixed in
advance. Each one changes exactly **one** factor relative to E1, so a
difference can be attributed to that factor:

| Run | Question | Changed factor vs. E1 | Why this choice |
|---|---|---|---|
| E1 | Does IF-QAOA with one-hot ansatz work at all, and does it find the exact optimum? | – (reference) | `small.json` is the hand-built instance of the project (81 schedules, known optimum for three weight sets), so every number can be checked by hand. |
| E2 | How much does the one-hot ansatz contribute? | mixer: X instead of XY ring (indicator then also checks one-hot) | Ablation of the second element of the feedback ("IF-QAOA combined with the one-hot ansatz"). Same instance and weights so that only the ansatz differs. |
| E3 | What happens if *all* inequality constraints go into the indicator? | `--hard-lines` | The feedback asks for IF-QAOA "for all inequality constraints"; in the original model line overloads are soft (O), so both variants are reported. |
| E4 | Does the behaviour carry over to a realistic instance? | instance: SimBench seed 7 (30 qubits) | Only SimBench instance already stored in the repository (`legacy/instances/`), built with the Lee et al. pipeline; largest size that can still be enumerated quickly (15 625 schedules). |
| A1 | Why is P(optimum) small / not monotone in E1? | analysis only, no new run | Triggered by an observation in E1 (see F4). |

Further choices and their justification:

* **Weights:** taken unchanged from the instance files (not tuned by us).
* **Depth:** $p \le 5$ for `small.json`, $p \le 4$ for SimBench, chosen for run time
  (E2 is the slowest run, 4 096 amplitudes). Not a convergence study.
* **Optimiser:** L-BFGS-B, per depth 1 interpolation start + 1 linear-ramp start
  + 5 random starts (seed 0). Standard warm-start strategy for QAOA; the number
  of random starts was not tuned.
* **Shots:** 1 000 for the "best of shots" metric, a typical order of magnitude
  for hardware runs.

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

1. ~~Normalise C, W, O, D separately and repeat E1–E4~~ → done, §6 (does not remove F4).
   ~~Equal weights and rank transform~~ → done, §7 (rank removes F4 on `small.json`,
   partly on SimBench). Open: a pointwise transform (e.g. log) that could be built as a circuit.
2. Run the penalty baseline and GM-QAOA on the same instances and metrics.
3. Count gates and depth for the indicator circuits (ramp comparator, line comparators).
4. More instances (several SimBench seeds), and report mean and spread.

## 6. Per-term normalisation (E1n–E4n)

### 6.1 Motivation and method

Finding F4 suggested that the raw scales of the terms (D up to 10⁵–10⁸, C up to
10²–10⁵, O ≤ 2) hide the C/O differences. The original repository therefore
normalises every term before weighting (`RedispatchQUBO.get_qubo_obj_normed[_nt]`
in `package/quantum_energy/problem/qubo.py`: division by `ub - lb`). We implemented
the same idea as `--norm terms` in `build_if_diagonal`:

$$
\tilde X(z) = \frac{X(z) - X_{lo}}{X_{hi} - X_{lo}} \in [0,1],\quad X \in \{C, W, O, D\},
\qquad F(z) = \mu_C\tilde C + \mu_W\tilde W + \mu_O\tilde O + \lambda_D\tilde D .
$$

$X_{lo}, X_{hi}$ are the exact minimum and maximum over the **feasible** schedules
(known because we enumerate); a term that is constant there is set to 0.
Difference to the original repository: it uses analytic bounds, which are wider
than the feasible range. Everything else (instances, weights, $p$, optimiser,
seeds) is identical to E1–E4; the runs are named E1n–E4n.

```bash
python if_qaoa.py legacy/instances/small.json --p 5 --norm terms --output ../docs/results/if_qaoa/E1n_small_onehot_norm.json
python if_qaoa.py legacy/instances/small.json --ansatz x --p 5 --norm terms --output ../docs/results/if_qaoa/E2n_small_x_norm.json
python if_qaoa.py legacy/instances/small.json --p 5 --hard-lines --norm terms --output ../docs/results/if_qaoa/E3n_small_onehot_hardlines_norm.json
python if_qaoa.py legacy/instances/simbench_seed7_T2.json --p 4 --norm terms --output ../docs/results/if_qaoa/E4n_simbench7_onehot_norm.json
```

Regression check: after adding `--norm`, the default (`--norm none`) reproduced
the E1 values exactly (e.g. P(optimum) 0.0301 at p=1 and 0.0565 at p=2 for (1,0,100,100)).
Run time (single thread): E1n 11 s, E2n 75 s, E3n 13 s, E4n 17 s.

Term ranges over the feasible set (C, W, O, D):

| Instance | lo | hi |
|---|---|---|
| `small.json` (ramp only) | 0, 0, 0, 0 | 160, 20, 2, 1 300 |
| `small.json` (ramp + lines) | 0, 0, 0, 0 | 140, 20, 0, 1 300 |
| SimBench seed 7 | 0, 0, 0, 254.2 | 330 106, 778.8, 2, 4 829 138 |

### 6.2 Results

**The optimum is unchanged** in all 10 cases: the normalised objective has the same
minimiser as the raw objective (checked by the script, line "optimum is the same as …").
The values of $F$, E[F | feasible] and the ratio are on a different scale and are
**not** comparable between E and En; P(feasible), P(optimum) and the sample rank are.

P(optimum) and P(feasible) at the largest depth, raw (E) vs. normalised (En):

| Run | weights | P(optimum) E → En | P(feasible) E → En |
|---|---|---|---|
| E1 (p=5) | (1,0,0,100) | 0.038 → 0.046 | 0.997 → 0.998 |
| | (1,0,100,100) | 0.192 → 0.196 | 0.998 → 0.998 |
| | (1,10,100,100) | 0.192 → 0.165 | 0.998 → 0.991 |
| E2 (p=5) | (1,0,0,100) | 0.0096 → 0.0095 | 0.357 → 0.357 |
| | (1,0,100,100) | 0.0059 → 0.0061 | 0.324 → 0.205 |
| | (1,10,100,100) | 0.0080 → 0.0065 | 0.357 → 0.197 |
| E3 (p=5) | (1,0,0,100), (1,0,100,100) | 0.210 → 0.210 | 0.995 → 0.995 |
| | (1,10,100,100) | 0.162 → 0.164 | 0.988 → 0.986 |
| E4 (p=4) | (1,0,100,100) | 0.0009 → 0.0009 | 0.930 → 0.863 |

Further observations from the logs:
* E1n, (1,0,0,100): P(optimum) now rises almost monotonically
  (0.028, 0.035, 0.042, 0.047, 0.046 for p=1…5) instead of dropping at p=4.
* E4n: best of 1 000 samples is the optimum at p=1 and p=4, rank 6 at p=2, rank 2 at p=3
  (E4: rank 9, 2, 1, 2). With P(optimum) ≈ 0.001 this is sampling luck (§5.4, F4).
* Gap between optimum and second-best schedule on the $h$ scale (computed before the runs):
  `small.json` 0.0002 → 0.0009–0.0013; SimBench 0.0001 → 0.0001.
  Schedules with $h < -0.99$: `small.json` (1,0,100,100) 4 → 2; SimBench 109 → 90.

### 6.3 Finding F6 – normalisation alone does not remove the near-degeneracy

Normalising the terms separately changes P(optimum) by at most ±0.03 on
`small.json` and not at all on SimBench; with the X mixer it even lowers P(feasible)
(E2n). The reason is the weights: after normalisation every term lies in [0, 1],
but $\lambda_D = 100$ vs. $\mu_C = 1$ still lets $\tilde D$ span 0–100 in $F$ while
$\tilde C$ spans only 0–1. The schedules with small $D$ therefore stay within about
1 % of each other on the $h$ scale, and the mechanism of F4 (cluster that QAOA cannot
resolve at $\gamma = O(1)$) remains. The near-degeneracy is caused by the
**ratio of the weights**, not only by the raw units of the terms.

Consequence for the study: with weights of the form (1, ·, 100, 100), IF-QAOA mainly
optimises $D$ (and $O$) and treats $C$ as a tie-breaker it can barely see. Whether this
is acceptable is a modelling decision (priorities of the multi-objective problem,
task 3), not a property of IF-QAOA. Options to test next: weights of comparable size on
the normalised terms, or a rank/log transform of $F$ on the feasible set.

## 7. Equal weights and rank transform (E1w, E4w, E1r, E4r)

### 7.1 Motivation and method

F6 showed that the *weight ratio* causes the near-degeneracy. Two remedies were tested,
each on the reference instance (E1 setting) and on SimBench (E4 setting), with
everything else unchanged ($p$, optimiser, seed, one-hot ansatz, ramp in the indicator):

| Run | Change | What it tests |
|---|---|---|
| E1w, E4w | `--norm terms --weights 1 1 1 1` | weights of equal size on the normalised terms |
| E1r, E4r | `--norm rank` (instance weights) | replace $F$ by its rank among the feasible schedules |

**Rank transform** (new option, `dense_rank` in `if_qaoa.py`): the raw weighted
objective $F$ is replaced by its dense rank on the feasible set,
$r(z) \in \{0, 1, \dots, R\}$, 0 = optimum, equal values share a rank
(relative tolerance $10^{-9}$). Then $h(z) = \mathbb 1(z)\,(r(z) - R)/R$.
The transform is order-preserving, so the optimum and the whole ordering of feasible
schedules are unchanged; only the *distances* change: neighbouring values are
exactly $1/R$ apart on the $h$ scale, however close their raw values are.

New diagnostics printed and stored per case (all runs from now on):
number of feasible schedules with $h<-0.99$, and the gap on the $h$ scale between
the optimum and the next value.

Regression check after the code change: `--norm none` and `--norm terms` reproduced the
earlier values exactly (`small.json`, (1,0,100,100), p=2: P(optimum) 0.0565 and 0.0885).

```bash
python if_qaoa.py legacy/instances/small.json --p 5 --norm terms --weights 1 1 1 1 --output ../docs/results/if_qaoa/E1w_small_onehot_norm_equalw.json
python if_qaoa.py legacy/instances/simbench_seed7_T2.json --p 4 --norm terms --weights 1 1 1 1 --output ../docs/results/if_qaoa/E4w_simbench7_onehot_norm_equalw.json
python if_qaoa.py legacy/instances/small.json --p 5 --norm rank --output ../docs/results/if_qaoa/E1r_small_onehot_rank.json
python if_qaoa.py legacy/instances/simbench_seed7_T2.json --p 4 --norm rank --output ../docs/results/if_qaoa/E4r_simbench7_onehot_rank.json
```

Run time (single thread): E1w 4 s, E4w 17 s, E1r 13 s, E4r 15 s.

### 7.2 Results: rank transform (same problem, same optimum)

$h$-scale structure (gap optimum → next value; schedules with $h<-0.99$):

| Instance, weights | raw (E) | terms (En) | rank (Er) |
|---|---|---|---|
| small, (1,0,100,100) | 0.00015; 4 | 0.0009; 2 | 0.026; 1 |
| small, (1,0,0,100) | – ; 4 | 0.0013; 4 | 0.029; 1 |
| SimBench, (1,0,100,100) | 0.0001; 109 | 0.0001; 90 | 0.0005; 22 |

(E values from the pre-run check in §6.2 and A1; Er values from the logs.)

P(optimum) and P(feasible) at the largest depth:

| Run | weights | P(optimum) raw / terms / **rank** | P(feasible) raw / terms / **rank** |
|---|---|---|---|
| E1 (p=5) | (1,0,0,100) | 0.038 / 0.046 / **0.153** | 0.997 / 0.998 / **0.995** |
| | (1,0,100,100) | 0.192 / 0.196 / **0.352** | 0.998 / 0.998 / **0.996** |
| | (1,10,100,100) | 0.192 / 0.165 / **0.298** | 0.998 / 0.991 / **0.987** |
| E4 (p=4) | (1,0,100,100) | 0.0009 / 0.0009 / **0.0028** | 0.930 / 0.863 / **0.805** |

P(optimum) for E1r rises monotonically with $p$ in all three cases
(e.g. (1,0,100,100): 0.063, 0.125, 0.190, 0.284, 0.352 for p=1…5).
E4r: P(optimum) 0.0002, 0.0008, 0.0017, 0.0028 for p=1…4 (uniform: 0.000064, i.e. 44× at p=4);
best of 1 000 samples is the optimum at p=3 and p=4 (rank 19 and 4 at p=1 and p=2).

### 7.3 Results: equal weights (1,1,1,1) on normalised terms (different problem)

**The optimum changes**, so these runs solve a *different* problem and their
P(optimum) is not comparable with E1/E4:

| Instance | optimum with (1,1,1,1) | raw C, W, O, D | optimum with instance weights | raw C, W, O, D |
|---|---|---|---|---|
| small | (1,0,1,0) | 20, 0, 0, 500 | (1,1,1,2) | 110, 10, 0, 0 |
| SimBench | (1,4,0,1,4,0) | 61 284, 0, 0, 725 675 | (3,4,1,3,3,0) | 131 510, 545, 0, 254 |

With equal weights the cheapest schedule accepts a demand mismatch
(D = 500 on `small.json`, i.e. the demand is no longer met), while the
instance weights enforce $D \approx 0$.

| Run | gap; # $h<-0.99$ | P(optimum) at max p | P(feasible) at max p |
|---|---|---|---|
| E1w (p=5) | 0.032; 1 | 0.195 (0.203 at p=4) | 0.990 |
| E4w (p=4) | 0.0006; 6 | 0.0011 | 0.882 |

### 7.4 Findings

**F7 – The rank transform removes the near-degeneracy without changing the problem.**
On `small.json` it raises P(optimum) at p=5 by a factor 1.6–4 (0.038→0.153,
0.192→0.352, 0.192→0.298) and makes it monotone in $p$. On SimBench P(optimum)
triples (0.0009→0.0028) and the optimum is sampled at p=3 and p=4. The gain is
smaller there because 2 197 feasible schedules share the $h$ range: the gap per rank
is only $1/2183 \approx 0.0005$.

**F8 – Trade-off: less pressure towards feasibility.** With the rank transform
P(feasible) is slightly lower (SimBench 0.93 → 0.81 at p=4). Reason: under the raw
objective most feasible schedules have $h$ close to −1 (initial ratio 0.84), so
leaving the infeasible set ($h=0$) is strongly rewarded; under the rank transform
feasible values are spread uniformly over $[-1, 0]$ (initial ratio 0.50), so the
average reward for being feasible is smaller.

**F9 – Equal weights are a modelling decision, not a fix.** They spread the $h$
values on `small.json` (gap 0.032), but change the optimum to a schedule that does
not meet demand. On SimBench they still leave a narrow gap (0.0006). Which weights
are right belongs to the multi-objective part (task 3).

**Limitation of the rank transform.** Computing $r(z)$ requires the values of *all*
feasible schedules, i.e. full enumeration. It is therefore a diagnostic in simulation,
showing that the spacing of the cost values limits IF-QAOA here, and not a method that
can be compiled into a circuit for large instances. A pointwise monotone transform
(e.g. $\log(F - F_{lb} + \varepsilon)$ with an analytic lower bound $F_{lb}$) could be
computed per state and is the natural next candidate.
