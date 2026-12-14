# MILP: Exact Classical Reference

`examples/milp_solver.py` solves the redispatch problem exactly with Gurobi. It reads the same JSON instances as the other scripts (notation: [build-instance.md](build-instance.md)) and gives the true optimum as a reference for QAOA. Unlike the QUBO, one-hot and ramp are **hard constraints** (no penalty weights), and the overload count O is **exact** (no Taylor approximation).

## Model

Variables: $x_{t,a,i}\in\{0,1\}$ (state $i$ of generator $a$ at time $t$), $u_{t,a}\ge 0$ (output change, for W), $o_{t,\ell}\in\{0,1\}$ (line $\ell$ overloaded at time $t$).
From $x$: $P_{t,a}=\sum_i p_{a,i}x_{t,a,i}$, $s_{t,a}=\sum_i i\,x_{t,a,i}$, $P_t=\sum_a P_{t,a}$, $L_{t,\ell}=\sum_a S_{a,\ell}P_{t,a}$.

$$
\min\; \mu_C\sum_{t,a} c_a P_{t,a} \;+\; \mu_W\,\gamma\sum_{t,a} u_{t,a} \;+\; \mu_O\sum_{t,\ell} o_{t,\ell} \;+\; \lambda_D\sum_t (P_t-\tau_t)^2
$$

| # | Constraint | Meaning |
| --- | --- | --- |
| (1) | $\sum_i x_{t,a,i}=1$ | one-hot |
| (2) | $-1\le s_{t+1,a}-s_{t,a}\le 1$ | ramp |
| (3) | $u_{t,a}\ge \pm(P_{t+1,a}-P_{t,a})$ | $u$ = absolute output change |
| (4) | $o_{t,\ell}=0 \Rightarrow L_{t,\ell}\le M_{t,\ell}-\varepsilon$ | an overload forces $o=1$ |
| (5) | $o_{t,\ell}=1 \Rightarrow L_{t,\ell}\ge M_{t,\ell}$ | $o=1$ only with an overload |

(4) and (5) are Gurobi indicator constraints, so $o_{t,\ell}=\mathbb 1[L_{t,\ell}\ge M_{t,\ell}]$ exactly. D is quadratic, so strictly this is an MIQP. Reported C, W, O, D are recomputed from the chosen states with `RedispatchInstance.evaluate`, i.e. with the same code as the enumeration.

## Usage

Needs `gurobipy` and a Gurobi license (the pip license is enough for small instances). From the repository root:

```bash
python examples/milp_solver.py examples/legacy/instances/small.json --check
python examples/milp_solver.py examples/legacy/instances/simbench_seed7_T2.json --check
```

`--check` also runs the enumeration and prints `OK` or `MISMATCH` per weight case (skipped above `--max-schedules`, default 10^6). Weights are read from the JSON file. SimBench instances can be built and saved with `qubo_adapter.py --simbench ... --output ...`, which also prints the MILP optimum next to the QUBO solvers (see [README](../README.md)).

## Validation

| Test | Result |
| --- | --- |
| `small.json`, `three_steps.json`, all weight cases | same optimum as enumeration |
| SimBench instances (current and earlier pipeline), T = 2, many seeds and weights | all equal to enumeration |
| SimBench, 3 generators, 5 states, T = 8 (≈ 6·10^16 schedules) | solved in about 1 s |

## Limitations

- Same assumptions as the SimBench instances: only the monitored lines count, no ramp from an initial state.
- One weight set per run (no Pareto front yet); line flows within $\varepsilon$ of the limit depend on solver tolerances.
