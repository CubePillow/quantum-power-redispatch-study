# IF-QAOA (Indicator-Function QAOA) for the Redispatch Problem

Status: §1–7 first implementation and experiments (2026-11-28 to 2026-12-01); §8–13
PennyLane circuit, many instances, weight tuning, CVaR / log transform, runtime (2026-12-07).
Library versions are stored per run in the JSON files (numpy 2.5.3 for §5–7, numpy 2.4.6
for §8–13; E1, E1r and E2 were rerun with 2.4.6 and are bit-identical).
Code: `examples/if_qaoa*.py` · Raw results: `docs/results/if_qaoa/` · Branch: `IF-QAOA`.

**Version history.** Earlier sections are never rewritten; later findings refer back to
them. Every result can be traced to the commit that produced it:

| Sections | Content | Commit |
|---|---|---|
| §1–5 | method, E1–E4, A1, findings F1–F5 | `36531fa` |
| §6 | per-term normalisation E1n–E4n, F6 | `204f215` |
| §7 | rank transform, equal weights, F7–F9 | `6b8d47e` |
| §8 | PennyLane circuit P1/P2, gate counts G1/G2, F10–F11 | `1b366b5`, `6c1fcac` |
| §9 | many instances B1/B2, F12 | `60489fe`, `835c9a9` |
| §10 | penalty-weight tuning W1, F13 | `7194593` |
| §11 | CVaR and log transform E1c/E1l/E1m, B3–B5, F14–F15 | `507e0c2`, `70797f4`, `46e0220` |
| §12 | runtime R1, F16 | `b49f984` |
| §8.5 | correction of the GM-QAOA gate comparison in §8.3/F10 (2026-12-14) | see `git log docs/if-qaoa.md` |
| §13 | paper-protocol comparison X / GM / IF / Prog, raw and log, figures for all findings, F17–F20; §13.4 how to read the figures, §13.5 circuit depth, F21; §13.6 depth-based TTS incl. prog-qaoa branch, F22–F24; §13.7 all variants + depth, F25–F27 (2026-12-14) | see `git log docs/if-qaoa.md` |

(Git tags such as `ifqaoa-v1-E1-E4` can be set on these commits locally; this
environment cannot push tags.)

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


---

## 8. Gate-level implementation in PennyLane (P1, P2, G1, G2)

### 8.1 Motivation and method

`if_qaoa.py` simulates the one-hot subspace with a hand-written statevector
code (`QAOASim`). Two questions remained: (a) is that simulator correct, checked
by an independent framework, and (b) what does the circuit cost when it is
written with real gates, in particular the hard-coded cost operator?
`examples/if_qaoa_pennylane.py` builds the same algorithm on all $N = nkT$ qubits:

| Part | Gates |
|---|---|
| start state | per block: X, then a cascade CRY($2\arccos\sqrt{1/(k-i)}$) + CNOT → W state |
| cost layer | $e^{-i\gamma H_{IF}}$ as MultiRZ gates of the Pauli-Z expansion of $H_{IF}$ (below) |
| mixer | per block $e^{-i\beta\sum_{ring}(XX+YY)/2}$: exact (QubitUnitary) or $r$ Trotter steps of IsingXY($-2\beta/r$) |

**Cost layer from the hard-coded diagonal.** A diagonal operator is a sum of
Pauli-Z strings, $H = c_0 + \sum_S c_S Z_S$, and $e^{-i\gamma H}$ is a product of
commuting MultiRZ($2\gamma c_S$) gates. On all $2^N$ bit strings this needs up to
$2^N$ terms (Walsh–Hadamard transform). The one-hot ansatz never leaves the one-hot
subspace, so the diagonal only has to be right there. Writing
$h(l) = \sum_{l'} h(l')\prod_j x_{j,l'_j}$ with level indicators $x_{j,l} = (1-Z_{j,l})/2$,
every site contributes either $1/2$ or $-Z_{j,q}/2$ for one level $q$, so at most
$(k+1)^{nT}$ strings occur (function `onehot_z_terms`). For `small.json`: 194 instead of
4 095 terms. Checked numerically: exact on every one-hot string (instances 2×2×3, 2×3×3,
3×2×2). PennyLane's `DiagonalQubitUnitary` is not used for this, because PennyLane turns it
into a dense $2^N\times 2^N$ matrix (out of memory at 18 qubits).

Further checks: W state = uniform over the $k$ one-hot states; exact mixer = ring adjacency
of `QAOASim`; Trotter mixer never leaves the one-hot subspace (leakage < $10^{-15}$); fidelity
to the exact mixer at $\beta=0.7$, $k=3$: 0.880 (1 step), 0.993 (4), 0.9996 (16); for $k=2$
exact already with 1 step (a single term).

### 8.2 Runs

```bash
cd examples
python if_qaoa_pennylane.py legacy/instances/small.json --check --p 5 --output ../docs/results/if_qaoa/P1_small_pennylane_check.json
python if_qaoa_pennylane.py legacy/instances/small.json --p 5 --mixer trotter --trotter-steps 1 --device lightning.qubit --output ../docs/results/if_qaoa/P2_small_pennylane_trotter1.json
python if_qaoa_pennylane.py legacy/instances/small.json --p 5 --mixer trotter --trotter-steps 4 --device lightning.qubit --output ../docs/results/if_qaoa/P2_small_pennylane_trotter4.json
python if_qaoa_pennylane.py legacy/instances/small.json --mixer trotter --decompose --resources-only --p 5 --output ../docs/results/if_qaoa/G1_small_gatecount.json
python if_qaoa_pennylane.py legacy/instances/simbench_seed7_T2.json --mixer trotter --decompose --resources-only --p 3 --output ../docs/results/if_qaoa/G2_simbench7_gatecount.json
```

P1 takes the optimal angles of the numpy optimiser (same seed and settings as E1) and
evaluates the PennyLane circuit (exact mixer) at them. P2 optimises directly on the
PennyLane circuit with the Trotter mixer (the circuit a device would run), with the same
layer-wise procedure (`optimise`). G1/G2 count gates after decomposition into CNOT and
single-qubit rotations (`qml.transforms.decompose`, gate set {CNOT, RX, RY, RZ, X, H,
PhaseShift}); no circuit optimisation pass.

### 8.3 Results

**P1.** Largest absolute difference between PennyLane and `QAOASim` over all three weight
cases, all depths $p=0..5$ and the metrics ⟨H⟩, P(feasible), P(optimum), ratio:
$7.4\times10^{-15}$ (`default.qubit`); the same on `lightning.qubit`.

**P2** (p = 5, `lightning.qubit`, ≈ 460 s and ≈ 17 000 circuit evaluations per case):

| | ⟨H⟩ cost / overload / switching | P(optimum) cost / overload / switching |
|---|---|---|
| E1 (exact mixer, numpy) | −0.933 / −0.945 / −0.945 | 0.038 / 0.192 / 0.192 |
| Trotter, 1 step | −0.935 / −0.925 / −0.931 | 0.0003 / 0.132 / 0.142 |
| Trotter, 4 steps | −0.935 / −0.937 / −0.935 | 0.104 / 0.238 / 0.107 |

P(feasible) is 0.992–0.999 in all P2 runs.

**G1/G2** (one-hot ansatz, Trotter mixer with 1 step):

| Instance | qubits | cost terms per layer | CNOT per layer | CNOT at p = 3 | depth at p = 3 |
|---|---|---|---|---|---|
| `small.json` (n=2, k=3, T=2) | 12 | 194 (max weight 4) | 772 | 2 340 | 2 552 |
| `simbench_seed7_T2.json` (n=3, k=5, T=2) | 30 | 13 822 | 96 880 | 290 712 | 320 836 |

The start state adds 24 (small) and 72 (SimBench) CNOT. For comparison, the GM-QAOA branch
reported ≈ 42 189 CNOT (depth 81 609) for `small.json` at p = 3 with generic preparation of
the feasible start state (other compiler, so only the order of magnitude is comparable).
*This comparison is outdated, see the correction in §8.5.*

### 8.4 Findings

**F10 – The hand-written simulator is confirmed, and IF-QAOA can be written with
standard gates.** *(The comparison with GM-QAOA in this finding is corrected in §8.5.)* PennyLane reproduces all results of E1 to machine precision. The
hard-coded cost operator becomes $(k+1)^{nT}$ MultiRZ terms at most; for `small.json` the
whole circuit needs about 18× fewer CNOT than the GM-QAOA circuit, because no feasible
start state has to be prepared. But the term count grows exponentially with $nT$ (30 qubits:
≈ 97 000 CNOT per layer). This is the gate-level price of hard-coding an *arbitrary*
diagonal; a scalable circuit needs the cost and indicator computed by arithmetic
(adders, comparators), which is still open (§5.6, item 3).

**F11 – ⟨H⟩ does not control P(optimum).** All P2 runs reach almost the same ⟨H⟩
(−0.925 … −0.945) but P(optimum) between 0.0003 and 0.24, depending on the mixer and
on which of many near-equivalent angle sets the optimiser finds. The cost-priority case
with 1 Trotter step is not a Trotter failure: with 4 steps the same case is better than
with the exact mixer. This strengthens F5: as long as the near-optimal schedules have
almost the same $h$, minimising ⟨H⟩ leaves P(optimum) to chance.

### 8.5 Correction (2026-12-14): gate comparison with GM-QAOA

The comparison in §8.3 and F10 ("about 18× fewer CNOT than GM-QAOA") used the GM-QAOA
number available at the time (≈ 42 189 CNOT for `small.json` at p = 3, generic preparation
of the feasible start state with Qiskit). On 2026-12-07 the `gm-qaoa` branch (commit
`5212120`, `docs/gm-qaoa.md`) replaced this by an exact *path-counting* state preparation
(98 CNOT for `small.json`, linear in $nkT$) and a cost layer without indicator, which
splits into local terms on at most $n$ qubits. The 18× statement is therefore wrong; the
text above is kept unchanged as the record of what was concluded at the time.

Updated comparison, CNOT after decomposition into CNOT + single-qubit gates without
ancillas, weights (1, 0, 100, 100). GM-QAOA: `gm_state_prep.py --layer` of the
`gm-qaoa` branch (small: run read-only on 2026-12-14; 18/20 qubits:
`docs/results/gm_qaoa/layer_resources.csv` of that branch). IF-QAOA: §8.3 (G1) for
`small.json`; for 18/20 qubits the IF cost layer is the `mask_cnot` column of the same CSV
(expansion of $\mathbb 1(z)(F-F_{ub})$ with `onehot_z_terms`, $2(|S|-1)$ CNOT per term,
the same construction as ours) plus the Trotter XY mixer (one IsingXY = 2 CNOT per ring edge),
i.e. an estimate, not a decomposed IF circuit.

| instance | qubits | GM: start | GM: one layer (cost + mixer) | IF: start | IF: one layer (cost + mixer) | p = 3, GM / IF |
|---|---|---|---|---|---|---|
| `small.json` 2×3×2 | 12 | 98 | 1 612 (16 + 1 596) | 24 | 772 (G1, decomposed) | 4 934 / 2 340 |
| n3_k3_T2, 3 seeds | 18 | 147 | 4 846–4 978 | 36 | ≈ 18 060 (18 024 + 36) | ≈ 14 700–15 080 / ≈ 54 200 |
| n2_k3_T3, 3 seeds | 18 | 184 | 4 822–4 824 | 36 | ≈ 16 230 (16 192 + 36) | ≈ 14 650 / ≈ 48 700 |
| n2_k5_T2, 3 seeds | 20 | 194 | 6 272–6 276 | 48 | ≈ 2 340 (2 300 + 40) | ≈ 19 010 / ≈ 7 070 |

**Corrected F10 (gate part).** Neither variant is cheaper in general. GM-QAOA pays for its
Grover mixer (an $N$-qubit controlled phase, 95–99 % of its layer), IF-QAOA for its cost
layer, because the product $\mathbb 1(z)\cdot F(z)$ couples all blocks ($(k+1)^{nT}$ terms).
IF-QAOA is cheaper when there are few time steps and generators relative to the qubit count
(`small.json` ≈ 2×, n2_k5_T2 ≈ 2.7×) and more expensive when $nT$ grows (18 qubits with
$nT = 6$: ≈ 3.3–3.7× per layer). Since the IF cost layer grows exponentially in $nT$ and the GM
layer polynomially, GM-QAOA scales better in gates. The cheaper alternative for IF-QAOA would
be an indicator computed by an arithmetic ramp circuit (as in the `prog-qaoa` branch) instead
of hard-coding the masked diagonal. The other statements of F10 (simulator confirmed, standard
gates, exponential growth of the hard-coded IF diagonal) stay valid.

## 9. Many instances (B1, B2)

### 9.1 Method

`examples/if_qaoa_batch.py make` builds SimBench instances with `from_simbench`
for seeds 1–30 and stores them as JSON in `examples/instances/` (inputs are versioned, so
later runs use exactly the same data). The SimBench power flow is cached per grid inside
one process; a check showed that the cached call returns exactly the same instance as the
uncached code (seed 7, n=3, k=5). Note: the 30 seeds select only 8 different lines (the
seed picks a line among 8 switchable ones); the instances are nevertheless all different
(different random costs). The stored file `simbench_seed7_T2.json` of E4 was built with an
older pipeline and is not reproduced exactly by the current `from_simbench` (with or
without cache), so E4 and the new instance sets are not mixed.

```bash
cd examples
python if_qaoa_batch.py make --seeds 1-30 --gens 2 --states 3 --T 2 --out instances/simbench_g2_k3_T2
python if_qaoa_batch.py make --seeds 1-30 --gens 2 --states 3 --T 3 --out instances/simbench_g2_k3_T3
python if_qaoa_batch.py run instances/simbench_g2_k3_T2/seed{1..30}.json --ansatz onehot --norm none rank --p 5 --jobs 2 --out ../docs/results/if_qaoa/B1_simbench_g2k3T2.jsonl
python if_qaoa_batch.py run instances/simbench_g2_k3_T3/seed{1..30}.json --ansatz onehot --norm none rank --p 4 --jobs 4 --out ../docs/results/if_qaoa/B2_simbench_g2k3T3.jsonl
python if_qaoa_batch.py summary ../docs/results/if_qaoa/B1_simbench_g2k3T2.jsonl --csv ../docs/results/if_qaoa/B1_simbench_g2k3T2_summary.csv
```

Every instance is run with the three weight cases of `small.json`, seed 0, 5 random
restarts per depth, 1 000 shots. Parallel processes are single-threaded (see §5.1). B2 was
interrupted by a container restart after 145 of 180 runs and resumed; the runner skips
finished lines, and every line is an independent run with its own seed, so the result does
not depend on the interruption. Reported: median over the 30 instances and the
interquartile range (q25–q75). "Gain" is P(optimum) at depth p divided by P(optimum) at
p = 0, i.e. of the uniform one-hot state (= random guessing).

### 9.2 Results

B1: n=2, k=3, T=2 (12 qubits, 81 schedules, 49 feasible), p = 5:

| norm | case | P(feasible) | P(optimum) median [q25, q75] | gain | best of 1000 = optimum |
|---|---|---|---|---|---|
| none | cost | 0.997 | 0.100 [0.030, 0.137] | 8.1 | 30/30 |
| none | overload | 0.997 | 0.100 [0.049, 0.137] | 8.1 | 30/30 |
| none | switching | 0.997 | 0.111 [0.028, 0.137] | 9.0 | 30/30 |
| rank | cost | 0.994 | 0.129 [0.113, 0.249] | 10.4 | 30/30 |
| rank | overload | 0.994 | 0.126 [0.084, 0.249] | 10.2 | 30/30 |
| rank | switching | 0.994 | 0.168 [0.082, 0.247] | 13.6 | 30/30 |

B2: n=2, k=3, T=3 (18 qubits, 729 schedules), p = 4:

| norm | case | P(feasible) | P(optimum) median [q25, q75] | gain | best of 1000 = optimum |
|---|---|---|---|---|---|
| none | cost | 0.980 | 0.0097 [0.0061, 0.024] | 7.0 | 30/30 |
| none | overload | 0.980 | 0.0089 [0.0062, 0.025] | 6.5 | 30/30 |
| none | switching | 0.980 | 0.0134 [0.0071, 0.027] | 9.7 | 30/30 |
| rank | cost | 0.977 | 0.0170 [0.011, 0.036] | 12.4 | 30/30 |
| rank | overload | 0.978 | 0.0186 [0.0099, 0.036] | 13.6 | 30/30 |
| rank | switching | 0.977 | 0.0238 [0.015, 0.040] | 17.4 | 30/30 |

At p = 0 (uniform guessing) P(feasible) is 0.605 (B1) and 0.396 (B2), and the best of
1 000 samples is the optimum on 25 of 30 B2 instances.

### 9.3 Finding

**F12 – The small-instance findings hold on 60 SimBench instances.** P(feasible) ≈ 1
(F1), the optimum is always among 1 000 samples, and the gain over random guessing is
6.5–10× with raw costs. P(optimum) itself falls with the number of schedules
(≈ 0.10 at 81, ≈ 0.01 at 729). The rank transform helps on all sizes (median ×1.3–1.7
on B1, ×1.7–2.0 on B2) and mainly lifts the weak instances (B1 cost case: q25 from 0.03
to 0.11), with only a small loss in P(feasible) (F8).

## 10. Penalty-weight tuning (W1)

### 10.1 Method

Question: can smaller penalty weights $\lambda_O, \lambda_D$ spread the $h$ values and raise
P(optimum) *without changing the problem*? $\mu_C, \mu_W$ define the objective and stay fixed;
$\lambda_O, \lambda_D$ are multiplied by factors $a_O \in \{1, 0.3, 0.1\}$,
$a_D \in \{1, 0.9, 0.8, 0.7, 0.5, 0.3, 0.1, 0.01, 0.001\}$ ($\lambda_O = 0$ stays 0).
A grid point is *valid* on an instance if the set of optimal schedules is unchanged.

To avoid tuning on the evaluation data, the B1 instances are split: seeds 1–15 train,
16–30 test. Per weight case, the grid point with the highest median P(optimum) among those
valid on *all* train instances is chosen and then evaluated on the test instances.
In addition, for every instance the exact interval of $\lambda_D$ on which its optimum stays
the same is computed by brute force ($G(s) + \lambda D(s) \ge G(s^*) + \lambda D(s^*)$ for
all feasible $s$), and an *oracle* reference uses $\lambda_D$ = 1.1 × the instance's own
lower bound (needs the optimum, so it is not a usable method). QAOA: p = 3, 3 random restarts.

```bash
cd examples
python if_qaoa_weights.py instances/simbench_g2_k3_T2/seed{1..30}.json --train 15 --p 3 \
  --factors-o 1 0.3 0.1 --factors-d 1 0.9 0.8 0.7 0.5 0.3 0.1 0.01 0.001 --jobs 4 \
  --out ../docs/results/if_qaoa/W1_weights_simbench_g2k3T2.json
```

### 10.2 Results

Interval of $\lambda_D$ that keeps the optimum (base $\lambda_D = 100$), over the 30 instances:
lower bound median 0.16–0.17, maximum 58–77; upper bound minimum 103–107 (on some instances
already $\lambda_D \approx 103$ would change the optimum). On `small.json`: lower bound 0.3
(cost, overload) and 1.3 (switching).

Test instances (p = 3, median P(optimum)):

| case | base weights | chosen on train | optimum unchanged on test | oracle $\lambda_D$ | rank transform |
|---|---|---|---|---|---|
| cost | 0.083 | 0.069 ($a_D$ = 0.1) | 93 % | 0.080 | 0.143 |
| overload | 0.083 | 0.069 ($a_D$ = 0.1) | 93 % | 0.080 | 0.143 |
| switching | 0.083 | 0.083 ($a_D$ = 0.1) | 87 % | 0.082 | 0.143 |

Paired per-instance gain chosen / base on the test set: median 1.00 in all three cases;
oracle: 0.98, 0.98, 1.00. On `small.json` alone (scratch run, not stored) the oracle gave
×1.03–1.18.

### 10.3 Finding

**F13 – Lowering the penalty weights does not help and can change the problem.** Even the
oracle, which knows each instance's optimum, gains nothing. A weight chosen on train
instances changes the optimum on 7–13 % of the test instances, because the admissible range
of $\lambda_D$ differs by three orders of magnitude between instances. The near-degeneracy
(F4/F5) is not caused by an unlucky penalty weight that could be tuned away; a transform of
the objective (rank, log) works where weights do not. The three weight cases give almost
the same numbers here because $D$ (up to ~$10^5$ MW²) dominates $O$ and $W$ on these instances.

## 11. CVaR objective and log transform (E1c, E1l, E1m, B3–B5)

### 11.1 Method

Two scalable candidates against the near-degeneracy (§5.6 item 1, §7.4):

* **CVaR** (`--objective cvar --alpha 0.1`): the angles minimise
  $\mathrm{CVaR}_\alpha = $ mean of $h$ over the best $\alpha$ fraction of the measurement
  distribution instead of ⟨H⟩ (Barkoutsos et al., *Quantum* 4, 256 (2020)). Probability on
  the very best schedules is rewarded, the rest is ignored. On hardware it only needs the
  measured shots sorted by cost. $\alpha = 1$ gives ⟨H⟩ (checked: identical to $10^{-12}$).
  The reported "energy" is always ⟨H⟩; the CVaR value is stored separately.
* **Log transform** (`--norm log0`): $F \to \log(F - F_{lb} + \varepsilon)$ with the
  analytic bound $F_{lb} = 0$ (all terms and weights are ≥ 0), then the usual IF shift and
  scaling. Monotone, so the optimum is unchanged (checked for all weight cases); computable
  per schedule, so it could be compiled. $\varepsilon = 10^{-6}(F_{ub} - F_{lb})$, chosen
  once, below the relative gaps of ~$10^{-4}$ seen in E1/E4 (not tuned).
* **Oracle reference** (`--norm logmin`): the same with $F_{lb} = F_{\min}$, the true optimum
  value (unknown in practice). Shows how much a tighter lower bound would add. With
  $F_{lb}=F_{\min}$ the result depends on $\varepsilon$, which was not varied.

Effect on the $h$ scale of `small.json`: gap optimum → next value $1.5\times10^{-4}$ (raw)
→ 0.014–0.033 (log0) → 0.37 (logmin); schedules with $h < -0.99$: 4 → 1.

```bash
cd examples
python if_qaoa.py legacy/instances/small.json --p 5 --objective cvar --alpha 0.1 --output ../docs/results/if_qaoa/E1c_small_onehot_cvar.json
python if_qaoa.py legacy/instances/small.json --p 5 --norm log0 --output ../docs/results/if_qaoa/E1l_small_onehot_log0.json
python if_qaoa.py legacy/instances/small.json --p 5 --norm logmin --output ../docs/results/if_qaoa/E1m_small_onehot_logmin.json
python if_qaoa_batch.py run instances/simbench_g2_k3_T2/seed{1..30}.json --norm none --objective cvar --alpha 0.1 --p 5 --jobs 4 --out ../docs/results/if_qaoa/B3_cvar_g2k3T2.jsonl
python if_qaoa_batch.py run instances/simbench_g2_k3_T2/seed{1..30}.json --norm log0 --p 5 --jobs 4 --out ../docs/results/if_qaoa/B4_log0_g2k3T2.jsonl
python if_qaoa_batch.py run instances/simbench_g2_k3_T2/seed{1..30}.json --norm logmin --p 5 --jobs 4 --out ../docs/results/if_qaoa/B5_logmin_g2k3T2.jsonl
python if_qaoa_batch.py summary ../docs/results/if_qaoa/B1_simbench_g2k3T2.jsonl ../docs/results/if_qaoa/B3_cvar_g2k3T2.jsonl ../docs/results/if_qaoa/B4_log0_g2k3T2.jsonl ../docs/results/if_qaoa/B5_logmin_g2k3T2.jsonl --csv ../docs/results/if_qaoa/B1-B5_g2k3T2_summary.csv
```

Same settings as E1 and B1 (p = 5, seed 0, 5 restarts), so every number is directly
comparable with E1/E1r and B1.

### 11.2 Results

`small.json`, p = 5, P(optimum) / P(feasible):

| variant | cost | overload | switching |
|---|---|---|---|
| E1 raw | 0.038 / 0.997 | 0.192 / 0.998 | 0.192 / 0.998 |
| E1r rank (not scalable) | 0.153 / 0.995 | 0.352 / 0.996 | 0.298 / 0.987 |
| E1c CVaR α = 0.1 | 0.101 / 0.756 | 0.158 / 0.785 | 0.128 / 0.907 |
| **E1l log, $F_{lb}=0$** | **0.195 / 0.998** | **0.319 / 0.997** | **0.337 / 0.998** |
| E1m log, $F_{lb}=F_{\min}$ (oracle) | 0.199 / 0.994 | 0.521 / 0.904 | 0.701 / 0.898 |

30 SimBench instances (B1 set), p = 5, median P(optimum) [q25, q75] and median P(feasible):

| variant | cost | overload | switching | P(feasible) |
|---|---|---|---|---|
| B1 raw | 0.100 [0.030, 0.137] | 0.100 [0.049, 0.137] | 0.111 [0.028, 0.137] | 0.997 |
| B1 rank | 0.129 [0.113, 0.249] | 0.126 [0.084, 0.249] | 0.168 [0.082, 0.247] | 0.994 |
| B3 CVaR α = 0.1 | 0.108 [0.103, 0.117] | 0.109 [0.106, 0.125] | 0.108 [0.103, 0.115] | 0.85–0.89 |
| **B4 log, $F_{lb}=0$** | **0.183 [0.141, 0.300]** | **0.183 [0.155, 0.300]** | **0.184 [0.155, 0.300]** | **0.990** |
| B5 log, $F_{lb}=F_{\min}$ | 0.582 [0.384, 0.716] | 0.699 [0.386, 0.716] | 0.459 [0.380, 0.712] | 0.95 |

Paired comparison per (instance, weight case), 90 pairs:

| variant | median P(opt) / raw | share of pairs better than raw | median P(opt) / rank |
|---|---|---|---|
| B3 CVaR | 1.00 | 46 % | 0.63 |
| B4 log0 | 2.19 | 99 % | 1.00 |
| B5 logmin | 5.68 | 100 % | 3.18 |

In all variants the best of 1 000 samples is the optimum on 30/30 instances.

### 11.3 Findings

**F14 – The pointwise log transform is the first scalable fix that works.** With only the
trivial bound $F_{lb} = 0$ it doubles P(optimum) (median ×2.2, better on 89 of 90 pairs),
matches the rank transform, and keeps P(feasible) at 0.99. Unlike the rank, it needs no
enumeration: $\log F(z)$ can be computed for each schedule on its own, so it is the variant
that could in principle be built into a cost circuit. The oracle bound $F_{lb} = F_{\min}$
gives another ×2.6 on top (B5), at the cost of P(feasible) ≈ 0.95 (same trade-off as F8):
the better the lower bound, the larger the gain. Cheap lower bounds (e.g. from an LP
relaxation) are therefore worth studying.

**F15 – CVaR (α = 0.1) does not help here.** On `small.json` it helps only the cost case
(0.038 → 0.101) and is worse in the other two; on SimBench the median gain is 1.00 (better on
46 % of the pairs). P(optimum) becomes very uniform (IQR 0.10–0.12), and P(feasible) drops to
0.76–0.91, because only the best 10 % of the distribution enter the objective and the rest,
including infeasible schedules, is no longer penalised. The near-degeneracy is a property of
the cost values; changing the objective of the angle optimiser does not remove it. Other
values of α were not tested.

### 11.4 Updated next steps

1. Lower bound $F_{lb}$ for the log transform that is computable without enumeration
   (analytic or LP relaxation), and a circuit for $\log F$ (or a piecewise approximation).
2. Arithmetic circuits for cost and indicator instead of hard-coding (F10).
3. Penalty baseline and GM-QAOA on the same 30 + 30 instances and metrics.

## 12. Runtime over problem size (R1)

### 12.1 Method

`examples/if_qaoa_benchmark.py` times, for random but valid instances of size
$n \times T \times k$ (seed 0; runtimes depend only on the size):
the brute-force construction of the IF diagonal (hard-coding, `build_if_diagonal`),
one QAOA energy evaluation at p = 3 with the one-hot subspace simulator (`QAOASim`, numpy),
the Pauli-Z expansion of the diagonal for the circuit (`onehot_z_terms`), and one
evaluation of the PennyLane circuit (exact mixer, MultiRZ cost layer) on `default.qubit` and
`lightning.qubit` for $N \le 20$ qubits. Median of 5 repetitions after one warm-up, run alone
on the machine (4-core x86_64 cloud container, Linux, single-threaded BLAS). `--cupy` was
requested, but no GPU/cupy is available here, so the GPU column is empty.

```bash
cd examples
OMP_NUM_THREADS=1 python if_qaoa_benchmark.py --sizes 2x2x3 2x3x3 3x2x3 2x2x5 2x4x3 3x3x3 3x2x5 2x5x3 3x4x3 \
  --devices default.qubit lightning.qubit --max-qubits 20 --max-dim 600000 --repeats 5 --cupy \
  --out ../docs/results/if_qaoa/R1_runtime.json
```

(A first R1 run had all PennyLane timings missing because the benchmark did not pass the
one-hot diagonal to the gate-level cost layer; it was deleted, the script fixed in `d0a43d9`
and the run repeated.)

### 12.2 Results

| n×T×k | qubits | schedules $k^{nT}$ | feasible | brute force [s] | numpy eval [s] | cost terms | default.qubit eval [s] | lightning.qubit eval [s] |
|---|---|---|---|---|---|---|---|---|
| 2×2×3 | 12 | 81 | 49 | 0.0007 | 0.00015 | 194 | 0.086 | 0.015 |
| 2×3×3 | 18 | 729 | 289 | 0.0079 | 0.00039 | 2 498 | 20.5 | 3.33 |
| 3×2×3 | 18 | 729 | 343 | 0.0063 | 0.00034 | 2 742 | 23.3 | 3.60 |
| 2×2×5 | 20 | 625 | 169 | 0.0049 | 0.00027 | 574 | 14.9 | 3.53 |
| 2×4×3 | 24 | 6 561 | 1 681 | 0.071 | 0.0011 | – | – | – |
| 3×3×3 | 27 | 19 683 | 4 913 | 0.21 | 0.0033 | – | – | – |
| 3×2×5 | 30 | 15 625 | 2 197 | 0.14 | 0.0021 | – | – | – |
| 2×5×3 | 30 | 59 049 | 9 801 | 0.77 | 0.014 | – | – | – |
| 3×4×3 | 36 | 531 441 | 68 921 | 7.7 | 0.12 | – | – | – |

The Pauli expansion takes ≤ 5 ms in all measured cases.

### 12.3 Finding

**F16 – Simulation cost is dominated by the state dimension; the one-hot subspace is
what makes the study feasible.** Brute force costs ≈ 14 µs per schedule and grows like
$k^{nT}$ (7.7 s for 531 441 schedules); it is not the bottleneck at these sizes, but it is
exponential. One evaluation in the one-hot subspace is $10^4$ times faster than the
gate-level PennyLane circuit at 18 qubits (0.0004 s vs 3.3 s on `lightning.qubit`), because
PennyLane simulates all $2^N$ amplitudes and thousands of MultiRZ gates. PennyLane is therefore
used for verification (P1) and gate counts (G1/G2), and the subspace simulator for the
statistics. A full optimisation needs ≈ $2\cdot10^4$ evaluations, i.e. ≈ 40 min at 36 qubits
(531 441 schedules) on one CPU core; that is where a GPU (`--backend cupy`) would pay off.
GPU timings are not measured in this study.

---

## 13. Comparison under the IF-QAOA paper protocol (X / GM / IF / Prog, raw and log)

Added 2026-12-14. Earlier sections are unchanged; this section uses a *different* protocol
from §5–§11 (no restarts, fixed start angles, metrics of the paper), so its numbers are
not directly comparable to B1–B5.

### 13.1 Setup

Script `examples/benchmarks/paper_compare.py` (from branch `compare-diff-qaoa`, merged into
`IF-QAOA`, extended by the two log methods), protocol of Bucher et al. (Sec. V, App. C):

| | |
|---|---|
| instances | `n2_k3_T2` (N = 12), `n2_k3_T3` (N = 18), `n2_k5_T2` (N = 20), 50 SimBench instances each |
| depths | p = 1, 2, 3, 4, 6, 8, 12, 16 in sequence, L-BFGS with adjoint gradients, start γ = β = 0.1, interpolation to the next p |
| methods | X mixer + penalty, GM-QAOA, IF-QAOA (one-hot), Prog-QAOA (X) and (Grover) (binary + ancillas), GM-QAOA (log), IF-QAOA (log) |
| log methods | angles optimised on log(F + ε) (§11, `log0`); P\*, RAAR and TTS always on the raw cost |
| metrics | P\* = P(optimum), RAAR, shots = log 0.01 / log(1 − P\*), TTS = CNOT(p) · shots, TTS\* = min over p |

Commands (CPU, `OMP_NUM_THREADS=1`, 4 processes):

```bash
cd examples/benchmarks
python -u paper_compare.py n2_k3_T2 n2_k3_T3 n2_k5_T2 --methods GM-QAOA IF-QAOA "GM-QAOA (log)" "IF-QAOA (log)" "Prog-QAOA (X)" "Prog-QAOA (Grover)" --output ../../docs/results/paper_compare/paper_results_fast.csv
python -u paper_compare.py n2_k3_T2 --methods "X mixer + penalty" --output ../../docs/results/paper_compare/paper_results_xmixer_n2_k3_T2.csv   # same for n2_k3_T3, n2_k5_T2
cd .. && python plot_results.py --paper
```

**Status.** All six subspace / binary methods are complete (6 × 150 instance runs, ≈ 33 min).
The X mixer simulates the full $2^N$ state vector: N = 12 is complete (50/50, ≈ 4 s each),
N = 18 takes ≈ 13 min per instance on one CPU core (4/50 done when this section was written),
N = 20 did not finish a single instance in 45 min. The X-mixer rows for N = 18/20 are therefore
preliminary; they are to be completed on a GPU (Colab, README) and the figures redrawn.

Raw data: `docs/results/paper_compare/paper_results_*.csv` (+ `.log`) · figures:
`docs/results/paper_compare/figures/` · TTS summary: `figures/tts_summary.csv`.

### 13.2 Results (medians over the instances)

| N | method | P\* (p=16) | RAAR (p=16) | P(feasible) (p=16) | TTS\* [CNOT·shots] | best p | CNOT init / layer |
|---|---|---|---|---|---|---|---|
| 12 | X mixer + penalty | 0.014 | 0.17 | 0.19 | **8.4·10⁴** | 1 | 0 / 48 |
| 12 | GM-QAOA | 0.16 | 0.996 | 1.00 | 1.6·10⁵ | 1 | 98 / 1 618 |
| 12 | GM-QAOA (log) | **0.51** | 1.000 | 1.00 | 1.7·10⁵ | 1 | 98 / 2 622 |
| 12 | IF-QAOA | 0.20 | 0.91 | 0.98 | 1.3·10⁵ | 2 | 24 / 748 |
| 12 | IF-QAOA (log) | 0.22 | 0.97 | 0.99 | **5.9·10⁴** | 2 | 24 / 748 |
| 12 | Prog-QAOA (X) | 0.25 | 0.46 | 0.46 | 5.1·10⁵ | 6 | 0 / 2 222 |
| 12 | Prog-QAOA (Grover) | 0.16 | 0.996 | 1.00 | 3.2·10⁵ | 1 | 356 / 3 190 |
| 18 | X mixer + penalty (4 inst.) | 0.012 | 0.08 | 0.09 | (7.0·10⁵) | 16 | 0 / 76 |
| 18 | GM-QAOA | 0.056 | 0.993 | 1.00 | **2.7·10⁶** | 1 | 184 / 4 824 |
| 18 | GM-QAOA (log) | **0.25** | 0.999 | 1.00 | 8.5·10⁶ | 12 | 184 / 33 466 |
| 18 | IF-QAOA | 0.010 | 0.69 | 0.83 | 1.4·10⁷ | 1 | 36 / 16 228 |
| 18 | IF-QAOA (log) | 0.16 | 0.98 | 0.98 | 4.8·10⁶ | 3 | 36 / 16 228 |
| 18 | Prog-QAOA (X) | 0.043 | 0.42 | 0.42 | 3.7·10⁶ | 6 | 0 / 3 220 |
| 18 | Prog-QAOA (Grover) | 0.056 | 0.993 | 1.00 | 3.5·10⁶ | 1 | 708 / 5 864 |
| 20 | GM-QAOA | 0.090 | 0.987 | 1.00 | 2.8·10⁶ | 1 | 194 / 6 276 |
| 20 | GM-QAOA (log) | **0.89** | 1.000 | 1.00 | **4.2·10⁵** | 16 | 194 / 12 254 |
| 20 | IF-QAOA | 0.008 | 0.80 | 0.96 | 2.0·10⁶ | 1 | 48 / 2 340 |
| 20 | IF-QAOA (log) | 0.071 | 0.76 | 0.86 | 1.7·10⁶ | 8 | 48 / 2 340 |
| 20 | Prog-QAOA (X) | 0.021 | 0.27 | 0.27 | 1.4·10⁷ | 8 | 0 / 8 474 |
| 20 | Prog-QAOA (Grover) | 0.090 | 0.987 | 1.00 | 1.0·10⁷ | 1 | 5 412 / 18 130 |

Log vs raw, paired per instance (50 instances per size):

| | N | P\*(p=16) log / raw, median | log better | TTS\* log / raw, median | log better |
|---|---|---|---|---|---|
| GM-QAOA | 12 | 1.79 | 50/50 | 0.86 | 31/50 |
| GM-QAOA | 18 | 3.67 | 50/50 | 2.43 | 7/50 |
| GM-QAOA | 20 | 5.45 | 50/50 | **0.20** | 50/50 |
| IF-QAOA | 12 | 0.94 | 23/50 | 0.45 | 37/50 |
| IF-QAOA | 18 | 2.95 | 31/50 | 0.53 | 32/50 |
| IF-QAOA | 20 | 7.79 | 42/50 | 0.78 | 27/50 |

Method with the lowest TTS\* per instance (X mixer only where it ran):

| N | X mixer | GM | GM (log) | IF | IF (log) | Prog (X) | Prog (Grover) |
|---|---|---|---|---|---|---|---|
| 12 | 23 | 0 | 3 | 6 | 18 | 0 | 0 |
| 18 | 3 (of 4) | 10 | 5 | 7 | 7 | 18 | 0 |
| 20 | – | 0 | 44 | 5 | 1 | 0 | 0 |

Figures (`docs/results/paper_compare/figures/`): `fig4_raar_popt_vs_p.png` (RAAR, P\* over p),
`fig5b_tts_vs_N.png` (TTS\* over N with fit), `fig5c_tts_scatter.png` (TTS\* vs X mixer per
instance), `fig_log_vs_raw.png` (paired log vs raw), `fig_cnot_resources.png` (CNOTs per method).
Figures of §5–§12 are in `docs/results/if_qaoa/figures/` (B1–B5, E1, P2, G1/G2, W1, R1).

### 13.3 Findings

**F17 – The log transform helps both constrained methods, most at larger N.** For GM-QAOA it
raises P\* on every instance (median ×1.8 / ×3.7 / ×5.5 at N = 12 / 18 / 20); for IF-QAOA by
×2.9 / ×7.8 at N = 18 / 20 (not at N = 12). This confirms F15 (§11) under a different optimiser
and protocol. Whether it also lowers TTS\* depends on the circuit: for IF-QAOA the log cost has
the same Pauli terms as the raw cost (indicator × cost is already non-local), so the higher P\*
is free and TTS\* drops (median ×0.45–0.78). For GM-QAOA log F is not a sum of local terms,
so the cost layer becomes more expensive (2 622 vs 1 618 CNOT at N = 12, 33 466 vs 4 824 at
N = 18); at N = 18 this outweighs the gain (TTS\* ×2.4), at N = 20 it does not (×0.20).

**F18 – GM-QAOA (log) is the best method at N = 20, GM-QAOA (raw) at N = 18, and there is no
single winner.** At N = 20 GM-QAOA (log) reaches P\* = 0.89 and the lowest TTS\* on 44/50
instances. At N = 18 (T = 3) the winners are spread over Prog-QAOA (X), GM, IF and IF (log).
N alone does not order the difficulty: N = 18 has three time steps and the largest IF cost
layer (16 228 CNOT, (k+1)^{nT} = 4 096 possible terms), while N = 20 (k = 5, T = 2) has a small
IF layer (2 340 CNOT, smaller than GM's 6 276). The exponential fits of Fig. 5b
(TTS\* ≈ a·b^N, b = 1.3–1.6) rest on three points of different structure and should not be
extrapolated.

**F19 – Raw IF-QAOA is weak under this protocol.** With one start point (γ = β = 0.1) and no
restarts, raw IF-QAOA reaches P\* ≈ 0.01 at N = 18/20 and its best TTS\* is at p = 1. In
§9 (B1/B2) the same ansatz with 5 restarts per p was much better. The raw IF cost is squeezed
into [−1, 0] with the optimum separated by only ≈ 10⁻⁵ (§7), so a fixed small start angle
does not resolve it; the log and rank transforms (§7, §11) fix exactly this.

**F20 – The X mixer is cheapest per layer but rarely finds the optimum.** It wins TTS\* on 23/50
instances at N = 12 only because its layer costs 48 CNOT; its P\* is ≈ 0.01–0.014 and its
P(feasible) ≈ 0.1–0.2. Its full-state simulation (2^N) makes it by far the most expensive
method to *simulate* (≈ 13 min per N = 18 instance on CPU vs seconds for the subspace methods),
so its N = 18/20 rows are completed on a GPU.

### 13.4 How to read the figures, and what our figures add

Added 2026-12-14. Figures in `docs/results/paper_compare/figures/` (drawn by
`examples/plot_results.py`). In the scatter plots every point is one instance, the colour is the
problem size (legend), the dashed line is "equal", and the green shaded half is where the
method on the y-axis (or the log variant) is better. Many instances give almost the same
values, so points lie in tight clusters; the legend gives the number of instances.

**Figures taken over from `paper_compare.ipynb` (branch `compare-diff-qaoa`).**

- *Fig. 4 – RAAR and P\* over p* (`fig4_raar_popt_vs_p.png`). RAAR measures how close the
  mean measured solution is to the optimum (1 = optimal on average, 0 = random guessing);
  P\* is the probability that one measurement is the optimum. Line = median over the
  instances, band = 25–75 %. The constrained methods (GM, Prog-Grover, and with losses IF)
  reach RAAR ≈ 1 almost at once because they only produce feasible schedules; the X mixer
  and Prog (X) stay at 0.1–0.5 because many of their samples are infeasible. In P\*,
  GM-QAOA (log) is clearly ahead (≈ 0.9 at N = 20, p = 16).
- *Fig. 5b – TTS\* over N* (`fig5b_tts_vs_N.png`). TTS = CNOTs per circuit × shots needed to see
  the optimum once with 99 %; TTS\* is the best p. Log y-axis, dashed line = fit a·b^N (smaller b
  = better scaling). The curves cross and N = 18 is more expensive than N = 20 for several
  methods, so the fits are only indicative (F18).
- *Fig. 5c – TTS\* per instance vs the X mixer* (`fig5c_tts_scatter.png`). Above the diagonal
  the method is faster than the X mixer. At N = 12 the X mixer often wins only because its
  layer costs 48 CNOT; its N = 18/20 data are still incomplete (§13.1).

**Our figures.**

- *log vs raw, paired per instance* (`fig_log_vs_raw.png`). x = raw cost, y = log cost, same
  instance. Top row P\* (above the diagonal = log better): GM-QAOA (log) is better on all 150
  instances (median ×2.7), IF-QAOA (log) on 64 % (median ×2.2, mainly N = 18/20). Bottom row
  TTS\* (below the diagonal = log better): IF-QAOA (log) is better on 64 % (median ×0.66);
  GM-QAOA (log) on 59 % (median ×0.86), but worse at N = 18 because its cost layer becomes
  non-local and expensive (F17).
- *CNOT resources* (`fig_cnot_resources.png`). Left: state preparation, right: one QAOA layer,
  per method and size (median). The IF layer is very expensive at N = 18 (≈ 16 000 CNOT, three
  time steps) and one of the cheapest at N = 20 (≈ 2 300, cheaper than GM with ≈ 6 300);
  GM-QAOA (log) is the most expensive at N = 18 (≈ 33 000).

**What our figures add to the existing ones.**

1. *They split TTS into its two factors.* TTS = CNOT × shots, and Fig. 5b shows only the
   product. The resource figure shows the CNOT factor, P\* (Fig. 4, log-vs-raw) the shot factor.
   Together they explain the crossing curves in Fig. 5b: at N = 18 the three time steps make
   the IF cost operator expensive, so Fig. 5b alone would suggest "N = 18 is harder than
   N = 20" although the instances differ in structure, not only in size.
2. *They isolate our own contribution, the log transform.* In Fig. 4/5b the log methods are
   just two more lines with overlapping bands. The paired plot compares every instance with
   itself, which removes the instance-to-instance difficulty; statements such as "log improves
   P\* of GM-QAOA on 150/150 instances" can only be shown this way.
3. *They show the price of the improvement.* Higher P\* is not automatically better: for
   GM-QAOA (log) the non-local cost makes the circuit more expensive and at N = 18 TTS\* gets
   worse; for IF-QAOA the log cost is free (same Pauli terms). This structural argument for
   IF-QAOA is not visible in the existing figures.

**How the figures of §5–§12 complement this** (`docs/results/if_qaoa/figures/`):

| figure | contribution to the comparison |
|---|---|
| `P2_energy_vs_popt.png` (same ⟨H⟩, very different P(opt)) | why a transformation (log / rank) is needed at all: optimising the energy does not reliably hit the optimum (F11) |
| `B_popt_pfeas_vs_p.png`, `B_paired_gain_vs_raw.png` (raw / rank / log / CVaR with restarts) | raw IF-QAOA with 5 restarts per p is much better than under the single-start paper protocol, so its weak showing in Fig. 4 is due to the optimiser, not the ansatz (F19); log0 ×2.2, logmin ×5.7, CVaR ×1.0 |
| `G_cnot_vs_p.png` | CNOT counts up to 30 qubits, beyond the paper sizes |
| `W1_weights.png` | negative result: tuning the penalty weights does not help; transforming the cost does (F13) |
| `R1_runtime.png` | why the X mixer takes so long to simulate (full $2^N$ state) and the subspace simulator does not (F16) |
| `E1_small_transforms.png` | the same transformations on the small instance, per weight case |

**In one sentence:** the figures of the paper protocol show *what* each method achieves; our
figures show *why* – mainly a trade-off between circuit cost and success probability, which the
log transform moves in favour of IF-QAOA at no extra circuit cost.

### 13.5 Circuit depth (not only CNOTs)

Added 2026-12-14. `paper_compare.py` counts CNOTs only. `examples/benchmarks/circuit_depth.py`
builds the same circuits in PennyLane (first 5 instances per size), decomposes them into
CNOT + single-qubit gates and counts the depth: gates placed as early as their qubits allow
(ASAP), in the order the circuit is written, without reordering commuting gates, with
all-to-all connectivity (no SWAPs). The depth of p layers is D_init + p·D_layer (upper bound).
Raw data `docs/results/paper_compare/circuit_depth.csv`, figure `figures/fig_depth.png`,
table `figures/depth_summary.csv`.

| N | method | depth start | depth / layer | p\* (median) | depth at p\* |
|---|---|---|---|---|---|
| 12 | X mixer + penalty | 1 | 47 | 1 | 48 |
| 12 | GM-QAOA / (log) | 78 | 2 464 / 3 631 | 1 / 1 | 2 542 / 3 709 |
| 12 | IF-QAOA / (log) | 9 | 850 | 2 / 2 | 1 709 / 1 709 |
| 12 | Prog-QAOA (X) / (Grover) | 1 / 951 | 2 240 / 4 497 | 6 / 1 | 13 441 / 5 448 |
| 18 | X mixer + penalty (5 inst.) | 1 | 68 | 16 | 1 089 |
| 18 | GM-QAOA / (log) | 132 | 7 565 / 39 245 | 1 / 12 | 7 697 / 471 072 |
| 18 | IF-QAOA / (log) | 9 | 17 961 | 1 / 3 | 17 970 / 53 892 |
| 18 | Prog-QAOA (X) / (Grover) | 1 / 1 895 | 3 496 / 9 205 | 6 / 1 | 20 977 / 11 100 |
| 20 | X mixer + penalty (1 inst.) | 1 | 92 | 8 | 737 |
| 20 | GM-QAOA / (log) | 150 | 9 916 / 16 867 | 1 / 16 | 10 066 / 270 022 |
| 20 | IF-QAOA / (log) | 17 | 2 632 | 1 / 8 | 2 649 / 21 073 |
| 20 | Prog-QAOA (X) / (Grover) | 1 / 10 976 | 13 158 / 31 687 | 8 / 1 | 105 265 / 42 663 |

**F21 – Depth follows the CNOT count for IF-QAOA, but not for GM- and Prog-QAOA.** The IF
layer is a long sequence of MultiRZ ladders, so its depth is close to its CNOT count
(850 vs 772 at N = 12). GM-QAOA's Grover mixer contains a multi-controlled phase over all
qubits and two copies of the state preparation, which run almost serially: its layer is
deeper than its CNOT count suggests (2 464 vs 1 620 at N = 12, 9 916 vs 6 276 at N = 20), so
per layer IF-QAOA is shallower than GM-QAOA at N = 12 and N = 20 (2 632 vs 9 916) and deeper
only at N = 18 (17 961 vs 7 565). The log variants with many layers at p\* reach the deepest
circuits (GM-QAOA (log) ≈ 4.7·10⁵ at N = 18). The X mixer is by far the shallowest, but needs
the most shots (§13.2). Caveats: the depth of a straightforward compilation is an upper
bound (reordering commuting MultiRZ gates would shorten the IF and GM cost layers); hardware
connectivity (SWAPs) is not included. Note also that PennyLane decomposes IsingXY with
4 CNOTs, so the IF layer has 772 CNOTs here vs 748 in `paper_compare.py` (which assumes 2 per
ring edge); the difference is 3 %.

### 13.6 TTS with L = circuit depth, including the prog-qaoa branch results

Added 2026-12-14. Figure `docs/results/paper_compare/figures/fig_tts_depth_vs_N.png`
(table: `fig_tts_depth_vs_N.csv`), drawn by `examples/plot_results.py`.

**Why.** §13.2 uses L = CNOT count. The paper and the `prog-qaoa` branch use L = circuit depth.
To put both on one axis we recompute TTS* with L = depth: for each instance and p,
TTS = (D_init + p·D_layer) · shots(P*), where D_init and D_layer are the medians per
(size, method) from `circuit_depth.csv` (§13.5). Then we take the minimum over p.

**Prog-qaoa branch data.** Copied read-only from `origin/prog-qaoa` @ `df1bf7f` (author: ChaosCodeMaster)
into `docs/results/prog_qaoa_branch/`. Nothing on that branch was changed. Series used:

| Series | File | Variant |
|---|---|---|
| X (GPU scan) | `prog_qaoa_parallel_gpu_scan.jsonl` | X mixer, `TTS_sequential` / `TTS_slice` ("parallel"); up to N = 36, p ≤ 5 |
| Grover | `prog_qaoa_parallel_tts_parallel.jsonl` | Grover mixer, `TTS_sequential` / `TTS_slice`; up to N = 24, p ≤ 8 |
| random bit string | p = 0 of the X runs | uniform superposition over the binary encoding, depth of state prep only |
| random feasible schedule | p = 0 of the Grover runs | U_feas state prep only |

**Caveats.** The branch uses its own instances (slightly different line limits), its own weights
(1:0:100:100) and other optimizers (COBYLA on CPU, L-BFGS via CUAOA on GPU). Panel (b) is therefore a
trend comparison, not a paired one. As a cross-check, our team Prog-QAOA runs (paper protocol)
sit on the branch curves at N = 12/18/20.

**Findings.**

- **F22 (critical).** With L = depth, *random guessing beats every QAOA variant at every size*.
  A random binary bit string needs TTS ≈ 1.2e3 (N = 12) to 7.7e7 (N = 36); the best QAOA is
  1–3 orders of magnitude higher (IF log 6.6e4 at N = 12; Prog X parallel 1.2e9 at N = 36).
  Even sampling feasible schedules directly (U_feas, p = 0) is cheaper than every QAOA variant at N = 18
  (9.1e5), and at N = 12 only IF log and the X mixer beat it.
  This matches the branch's own note ("Raten bleibt bis 24 Qubits vorn"). Our sizes are too small for an advantage.
- **F23.** Among the QAOA variants at N = 12, IF log has the lowest median TTS* (6.6e4), comparable to the X mixer (8.4e4).
  At N = 18, GM and Prog are lower than IF, because the IF diagonal is very deep at that size (§13.5).
  At N = 20, GM log (5.7e5) is lowest.
  The ranking depends on the size; no method wins everywhere.
- **F24.** The growth rate matters more than single points. The prog-qaoa curves grow by about a factor 1.4–1.5 per qubit (N = 12 → 36),
  roughly as fast as random guessing (branch fit: 1.48–1.49 vs 1.56). The slice ("parallel") variant only shifts the curve down by 2–4×.

**Correction (2026-12-14) to F24.** "Roughly as fast as random guessing" is wrong. From N = 12 to 36, the medians grow by
about 1.41 per qubit (Prog X parallel) and 1.45 (Prog X sequential), while random guessing grows by 1.59; the branch fit
gives the same order (1.48–1.49 vs 1.56). So the gap *shrinks*: from about 250× at N = 12 to about 16× at N = 36.
A crude extrapolation puts break-even at roughly N ≈ 60 or beyond. This rests on a few points and is uncertain.

### 13.7 All variants on one axis, and their circuit depth

Added 2026-12-14. Figures drawn by `all_variants_figures()` in `examples/plot_results.py`, in `docs/results/paper_compare/figures/`:
`fig_tts_all.png` shows all 11 QAOA variants (7 team, 4 prog-qaoa branch) and both random baselines on one axis.
`fig_tts_panels.png` gives one panel per variant, with the others in grey.
`fig_depth_all.png` has three panels: depth per layer, total depth at p*, and p*. The numbers are in `fig_all_variants.csv`.
For the branch, depth per layer = depth(p = 2) − depth(p = 1), from its `depth_sequential` / `depth_slice` columns.

- **F25.** At the same size the QAOA variants differ by up to ~40× in TTS* (N = 20: GM log 5.7e5 … Prog X 2.5e7).
  None reaches the random bit string. The random *feasible* schedule (U_feas, p = 0) is beaten only at
  N = 12 (IF log, X mixer) and N = 20 (X mixer, IF, IF log, GM log). At N = 18 it beats every variant.
- **F26.** The TTS-optimal number of layers p* is 1 for most variants: GM, IF at 18/20, Prog Grover (team and branch),
  and the branch Prog X up to N = 18. More layers raise P* too little to pay for the extra depth.
  Exceptions are the X mixer, the log variants and Prog X, and those then get deep (GM log at N = 18: about 4.7e5 layers in total).
  Caveat: this uses the single-start protocol.
- **F27.** The per-layer depth of the branch Prog X barely grows with N: about 1.1–1.4e3 (parallel) up to N = 36,
  except N = 20 with k = 5, where it is 6.2e3. Its TTS growth therefore comes from the number of shots (P* falling), not from depth.

**Correction (2026-12-14) to F22/F25: "random guessing beats every QAOA variant" holds only for L = depth.**
The figure `fig_random_vs_qaoa.png` (shots in `fig_random_vs_qaoa_shots.csv`) shows both measures side by side.
Counted in shots alone (shots = TTS* / total depth, at the TTS-optimal p), the constraint-aware variants need far fewer
samples than random guessing:

| N | QAOA variants (median shots) | Random feasible schedule | Random bit string |
|---|---|---|---|
| 12 | 16–90 | 220 | 1 180 |
| 36 | 2.8e5 (Prog X, branch) | – | 7.7e7 |

The X mixer (about 1 050–1 160) is roughly at the level of random guessing.
So QAOA *does* concentrate probability on the optimum. Random guessing wins in depth × shots only because its circuit
is almost empty (bit string: depth 1), while the QAOA circuits have 10^3–10^4 layers.
The random bit string comes from the prog-qaoa branch: binary encoding, other instances.
Side note: GM-QAOA and Prog-QAOA (Grover) need identical shots, because both pick p* = 1, and with a Grover mixer at p = 1 both
produce the same state over the feasible set. Only their circuit depths differ.

**Fact check (2026-12-14) of §13.6/§13.7 and the correction above.** I recomputed the claims from `fig_all_variants.csv` and `fig_random_vs_qaoa_shots.csv`.

- *Parallel (slice) variant:* it saves 1.6–4.2× for Prog X (growing with N), but only 1.3–1.4× for Prog Grover. This corrects the "2–4×" in F24.
- *Team runs vs the branch curves:* they agree within a factor of about 2, not exactly. Prog X at N = 20: team 2.5e7, branch 1.4e7.
- *Shots vs random feasible schedule:* the advantage of QAOA in shots is large against the random bit string, but small against a random *feasible* schedule.

  | N | QAOA (median shots) | Random feasible schedule |
  |---|---|---|
  | 12 | 16–90 | 220 |
  | 18 | 140–450 | 1 450 |
  | 20 | 220–820 (IF-QAOA 820 is *worse*) | 780 |

  The branch Prog X stays within 1.0–1.4× of U_feas sampling up to N = 24. Most of the gain therefore comes from restricting the search to feasible schedules, not from the QAOA layers.
- *p\* exceptions (F26):* the X mixer has p* = 1 at N = 12 and 16 / 8 at N = 18 / 20; team Prog X has 6–8; branch Prog X has 2–4.5 from N = 20 on.
- *X mixer:* still 5 / 1 instances at N = 18 / 20. The background runs are no longer active (container restart); `pc_run.sh` resumes them.
