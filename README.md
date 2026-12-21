# Constraint-Aware QAOA for Power System Redispatch

Student project based on Lee et al., *Multi-Objective Quantum Power System Redispatch* (code: <https://gitlab.com/lklee/quantum-power-redispatch>).
We reuse their redispatch model and QUBO, build **small SimBench instances with known exact optima**,
and compare constraint-aware QAOA variants on them.

## Tasks → code

| Task | Code |
|---|---|
| 1 · Reproduce the model (C, W, O, D, ramp) on small instances | `examples/qubo_adapter.py`, `package/.../reduce.py`, `milp_solver.py` |
| 2 · QAOA variants | X mixer `examples/qaoa_xmixer/` · GM-QAOA `examples/gm_qaoa.py` · IF-QAOA `examples/if_qaoa.py` · Prog-QAOA `examples/prog_qaoa/` |
| 3 · Multi-objective (Pareto, Kotil et al.) | `examples/benchmarks/pareto_compare.py` |
| 4 · Benchmark | `examples/make_benchmarks.py`, `examples/benchmarks/paper_compare.py` |

Method notes (German): [IF-QAOA](docs/if-qaoa.md), [GM-QAOA](docs/gm-qaoa.md), [Prog-QAOA](docs/prog-qaoa.md),
[Prog-QAOA circuit](docs/prog-qaoa-schaltkreis.md), [objectives and QUBO](docs/objectives-and-qubo.md),
[MILP](docs/milp-model.md), [building an instance](docs/build-instance.md).

## Structure

```
package/quantum_energy/   original library (Lee et al.); new: problem/reduce.py (small instances)
experiments/              paper experiments, data/sensitivity/S.npy
examples/                 our code: instances, QAOA variants, exact / MILP check
  benchmarks/             benchmark instances (n<gens>_k<states>_T<T>/seed_*.json) and comparisons
  prog_qaoa/              Prog-QAOA
docs/                     notes (German)
paper/                    LaTeX source of the paper
```

## Setup

Python 3.12; SimBench power flow only converges with these pinned versions:
```bash
uv venv env --python 3.12
VIRTUAL_ENV=env uv pip install "numpy<2" scipy pennylane "simbench==1.4.0" "pandapower<3" "pandas<2.2" numba tqdm dimod dwave-samplers pytest matplotlib
```
Optional: `cupy` (GPU), `examples/requirements-if-qaoa.txt`. Every script lists its options with `--help`.

## How to run (from `examples/`)

| Script | What it does |
|---|---|
| `qubo_adapter.py --simbench --seed 1 --gens 2 --states 3 --T 2 --solver all` | builds an instance as in Lee et al. and solves the QUBO (exact / Tabu / α-expansion); the true optimum (enumeration + MILP) is printed first |
| `if_qaoa.py --simbench --seed 1 --p 3` | IF-QAOA: indicator cost (infeasible = worst), one-hot ansatz, no penalties |
| `if_qaoa_pennylane.py legacy/instances/small.json --check` | the same as a PennyLane gate circuit, checked against the simulator |
| `if_qaoa_batch.py`, `if_qaoa_weights.py`, `if_qaoa_benchmark.py` | many instances, penalty-weight tuning, runtime over size |
| `gm_qaoa.py legacy/instances/small.json --p 5` | GM-QAOA: feasible initial state + Grover mixer; `gm_state_prep.py` builds the circuit |
| `prog_qaoa/prog_qaoa.py ../legacy/instances/small.json --variant both --p 3` | Prog-QAOA (Bakó et al.): integer registers, X mixer or Grover mixer |
| `make_benchmarks.py` | 50 instances per size; each seed draws its own start time, repeated problems are dropped |
| `print_data.py` | preview of the SimBench data used by the model |

### `benchmarks/paper_compare.py` – method comparison (task 4)

```bash
python paper_compare.py n2_k3_T2 n2_k4_T2 n2_k5_T2 --sample 15   # -> paper_results.csv (resumable)
```
X mixer, GM-QAOA, IF-QAOA and Prog-QAOA (X / Grover) on `n2_k3…6_T2` (N = 12…24), `n2_k3_T3` and `n3_k3_T2` (N = 18).
p = 1…16 optimised in sequence (L-BFGS-B); metrics P\*, RAAR, TTS = circuit depth · log 0.01 / log(1 − P\*).
`paper_compare.ipynb` runs it on Colab and draws the figures.

### `benchmarks/pareto_compare.py` – Pareto fronts (task 3)

```bash
python pareto_compare.py n2_k3_T2 --sample 15                                  # grid, 10 weights
python pareto_compare.py n3_k3_T2 --weights random --n-weights 100 --modes transfer
```
F = μ_C C̃ + μ_W W̃ + μ_O Õ + λ_D D̃ with every term min-max normalised and λ_D = 1.
μ on the simplex: grid (step 1/3, 10 weights) or `--weights random` (uniform, as in Kotil et al.).
Per weight: QAOA, then measurements; the feasible samples of all weights are pooled, the non-dominated ones are
compared with the exact front (coverage, hypervolume ratio).
Modes: `full` (angles per weight) and `transfer` (angles once at the centre weight, reused).
References: uniform sampling of feasible schedules, exact weighted-sum optimum.
Experiment A (is transfer usable?): `--sample 15` on all sizes, then `python pareto_compare.py --exp-a pareto_results.csv`
compares full and transfer paired by instance (table + two figures).
Experiment B (which method finds the front best?): section 4 of `pareto_compare.ipynb`, on `docs/results/pareto/pareto_results_crn.csv`
(full mode): coverage over measurements, paired difference to uniform sampling, and coverage over circuit depth.
`pareto_example.py`: one worked example (`n3_k3_T2/seed_005`) with figures.

## What we change compared with the paper

| | Paper | This project |
|---|---|---|
| Size | all 338 generators, k = 5, T = 2…8 | 2–3 generators, k = 3–6, T = 2–3 (12–24 qubits) |
| Solver | α-expansion + Tabu / D-Wave | exact enumeration, QAOA (statevector) |
| Reference | SimBench schedule | exact optimum / exact Pareto front |

Changes to the original code: hard-coded API keys in `run_experiments.py`, `experiments/util.py` and
`dwave_solver.py` replaced by environment variables.
