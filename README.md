# Constraint-Aware QAOA for Power System Redispatch

Student project based on Lee et al., *Multi-Objective Quantum Power System Redispatch* (code: <https://gitlab.com/lklee/quantum-power-redispatch>).
We reuse their redispatch model and QUBO, build **small SimBench instances with known exact optima**,
and compare constraint-aware QAOA variants on them.

## Tasks → code

| Task | Goal | Where |
|---|---|---|
| 1 · Reproduce | Model (C, W, O, D + one-hot / ramp), small instances, exact optimum | `examples/` (enumeration), `package/.../reduce.py` (instances), `redispatch_stats.py` (evaluation) |
| 2 · QAOA variants | Baseline (penalties), GM-QAOA, IF-QAOA | QUBO: `package/.../qubo.py`, `examples/qubo_adapter.py` · IF-QAOA: `examples/if_qaoa.py` · baseline/GM-QAOA: *to do* |
| 3 · Multi-objective | Weights μ, non-dominated samples → Pareto front, Kotil et al. | *to do* (paper's weight search: `package/quantum_energy/moo.py`) |
| 4 · Benchmark | Quality, feasibility, hypervolume, resources vs. classical / α-expansion | `examples/make_benchmarks.py` (50 instances) · `examples/benchmarks/compare_solvers.ipynb` |

## Structure

```
package/quantum_energy/          original library (Lee et al.)
  problem/modeller.py            RedispatchModel: levels, costs, tau, M from SimBench
  problem/simulator.py           SimBench power flow, time-point selection
  problem/redispatch_stats.py    evaluate C, W, O, D and feasibility (Z form)
  problem/qubo.py                QUBO matrices Q_C, Q_S, Q_O, Q_P, Q_H, Q_A
  problem/reduce.py              NEW: line-aware small instances (used by qubo_adapter --simbench)
  decompose.py                   alpha-expansion
  util.py                        x_invalids (one-hot + ramp check), helpers
experiments/
  create_models.py               build full models T2..T8
  experiments.py                 paper experiments (Pareto weights, transfer, D-Wave)
  data/sensitivity/S.npy         fitted sensitivity matrix S (lines x devices)
examples/                        NEW: QUBO from SimBench, exact check (see "How to run")
  legacy/                        Z-enumeration CLI and JSON examples (see docs/build-instance.md)
docs/                            notes on the small example and QUBO terms
paper/                           LaTeX source of the paper
```

## Setup

Python ≥ 3.10.
```bash
pip install numpy numba simbench pandapower dimod dwave-samplers dwave-hybrid
```

## How to run

Run from `examples/`.

### `qubo_adapter.py` – QUBO encoding, solved with exact / Tabu / alpha-expansion

```bash
python qubo_adapter.py --simbench --seed 1 --gens 2 --states 3 --T 2
python qubo_adapter.py --simbench --seed 1 --gens 2 --states 3 --T 2 --solver all
```

| Option | Meaning | Default |
|---|---|---|
| `--simbench` | build instance as in Lee et al.: SimBench power flow + `S.npy` → `reduce.py` (line first, then its most influential generators; all lines they can switch are monitored) → `RedispatchModel` | off |
| `--seed` | which switchable line is picked, and the costs | random |
| `--gens` | generators n | 2 |
| `--states` | states per generator k (≥ 3) | 3 |
| `--T` | time points, 2 h apart (1–24) | 2 |
| `--grid` | SimBench grid | `1-EHV-mixed--0-sw` |
| `--weights C W O D` | objective weights | `1 0 100 100` |
| `--output` | save as JSON (no overwrite) | – |
| `--solver` | `exact` (`dimod.ExactSolver`, all bit strings) · `tabu` (`TabuSampler` on the whole QUBO) · `aexp` (alpha-expansion + Tabu of the original repository, as in the paper) · `all` | `exact` |
| `--max-schedules` | limit for Z enumeration (k^(n·T)); above it only MILP gives the true optimum and no rank is shown | 1 000 000 |

The true optimum of the original problem (exact O) is always printed first: Z enumeration and MILP (`milp_solver.py`, Gurobi), which must agree.
| `--num-reads` | `tabu`: independent runs | 20 |
| `--sub-size` | `aexp`: subproblem size | 6 |
| `--max-bits` | `exact`: limit for n·k·T (enumerates all 2^(n·k·T) bit strings) | 20 |

### `if_qaoa.py` – IF-QAOA (indicator function) with one-hot ansatz

Cost operator set by hand (it is diagonal): `diag(1(z) * (F(z) - F_ub)) / (F_ub - F_min)`,
F = μ_C C + μ_W W + μ_O O + λ_D D with exact O, 1(z) = 1 iff all inequality constraints hold
(ramp; with `--hard-lines` also all line limits). The shift by F_ub (largest feasible F) is needed
because we minimise: otherwise infeasible states (value 0) would beat every feasible one.
One-hot ansatz: W state + XY ring mixer per generator/time block, so one-hot holds by construction.
No penalties, no slack qubits.

```bash
python if_qaoa.py legacy/instances/small.json --p 3
python if_qaoa.py legacy/instances/small.json --ansatz x --p 3        # plain X mixer, indicator also checks one-hot
python if_qaoa.py --simbench --seed 1 --gens 2 --states 3 --T 2 --hard-lines
```

| Option | Meaning | Default |
|---|---|---|
| `--ansatz` | `onehot` (W states + XY ring mixer, k^(nT) amplitudes) · `x` (X mixer, 2^(nkT) amplitudes) | `onehot` |
| `--hard-lines` | line limits as hard constraint in the indicator (O = 0) instead of a soft term | off |
| `--norm` | `none` (raw terms) · `terms` (C, W, O, D min-max normalised over the feasible set before weighting) · `rank` (rank of the objective among feasible schedules; needs enumeration) | `none` |
| `--p` | max. depth; optimised layer by layer (L-BFGS-B, interpolation warm start) | 3 |
| `--restarts` | random starts per depth | 5 |
| `--shots` | samples for "best of shots" | 1000 |

Output per depth: ⟨H⟩, P(feasible), P(optimum), E[F | feasible], approximation ratio, best sampled schedule. `--output` saves everything as JSON. Method, experiments and findings: [docs/if-qaoa.md](docs/if-qaoa.md).

### `make_benchmarks.py` – small benchmark instances

```bash
python make_benchmarks.py                       # 50 instances -> benchmarks/n2_k3_T2/seed_001.json ...
```

| Option | Meaning | Default |
|---|---|---|
| `--count`, `--first-seed` | seeds first … first+count−1, one JSON each (same format as `qubo_adapter.py --output`) | 50, 1 |
| `--gens`, `--states`, `--T`, `--grid` | as for `qubo_adapter.py` | 2, 3, 2 |
| `--out` | folder | `benchmarks/n<gens>_k<states>_T<T>` |

`benchmarks/compare_solvers.ipynb` solves all instances with Z enumeration, MILP, QUBO exact / tabu / aexp
and runs the three QAOA variants (X mixer + penalty, GM-QAOA, IF-QAOA) for p = 1 … 3.
The QAOA simulations use the GPU if `cupy` is installed (`pip install cupy-cuda12x`), otherwise numpy.

### `print_data.py` – preview of the data used by the model

```bash
python print_data.py
python print_data.py --show flow instance --seed 2
```

| Option | Meaning | Default |
|---|---|---|
| `--show` | sections: `net flow levels costs capacity s instance` | all |
| `--rows` | rows per table | 3 |
| `--T` | time points, 2 h apart | 2 |
| `--seed`, `--gens`, `--states` | small instance shown in `instance` (same selection as `qubo_adapter.py`) | 1, 2, 3 |

## How the paper uses SimBench (and what we change)

1. Grid `1-EHV-mixed--0-sw`: 338 generators, 225 sgens, 397 loads/ext. grids, 849 lines.
2. `run_and_record_profiles`: power flow for 192 steps (15 min, 48 h), ~15 s.
3. `get_even_first_T_time_points(all_res, T, 2)`: one time point every 2 h.
4. `RedispatchModel(sim_res, k)` + `S.npy` → levels, costs, tau, M.

| | Paper | This project |
|---|---|---|
| Size | all 338 generators, k=5, T=2…8 (T·1690 bits) | 2–4 generators, k=3–5, T=1–3 (12–30 bits) |
| Solver | α-expansion + Tabu / D-Wave | exact enumeration, QAOA (statevector) |
| Reference | SimBench schedule (no exact optimum) | exact optimum / exact Pareto front |

## Changes to the original code
- `run_experiments.py`, `experiments/util.py`, `dwave_solver.py`: hard-coded API keys replaced by environment variables.

