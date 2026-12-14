# Constraint-Aware QAOA for Power System Redispatch

Student project based on Lee et al., *Multi-Objective Quantum Power System Redispatch* (code: <https://gitlab.com/lklee/quantum-power-redispatch>).
We reuse their redispatch model and QUBO, build **small SimBench instances with known exact optima**,
and compare constraint-aware QAOA variants on them.

## Tasks → code

| Task | Goal | Where |
|---|---|---|
| 1 · Reproduce | Model (C, W, O, D + one-hot / ramp), small instances, exact optimum | `examples/` (enumeration), `package/.../reduce.py` (instances), `redispatch_stats.py` (evaluation) |
| 2 · QAOA variants | Baseline (penalties), GM-QAOA, IF-QAOA, Prog-QAOA | QUBO: `package/.../qubo.py`, `examples/qubo_adapter.py` · baseline (X mixer): `examples/qaoa_xmixer/` · GM-QAOA: `examples/gm_qaoa.py` (+ `gm_qaoa_qiskit_check.py`, `gm_state_prep.py`) · IF-QAOA: `examples/if_qaoa.py` (+ `if_qaoa_pennylane.py`, `if_qaoa_batch.py`, `if_qaoa_weights.py`, `if_qaoa_benchmark.py`) · Prog-QAOA (X mixer + programs, Grover mixer): `examples/prog_qaoa/`, [docs/prog-qaoa.md](docs/prog-qaoa.md), [docs/prog-qaoa-schaltkreis.md](docs/prog-qaoa-schaltkreis.md) |
| 3 · Multi-objective | Weights μ, non-dominated samples → Pareto front, Kotil et al. | *to do* (paper's weight search: `package/quantum_energy/moo.py`) |
| 4 · Benchmark | Quality, feasibility, hypervolume, resources vs. classical / α-expansion | `examples/make_benchmarks.py` (50 instances) · `examples/benchmarks/paper_compare.py` + `paper_compare.ipynb` (IF-QAOA paper protocol, Colab) |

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
  prog_qaoa/                     NEW: Prog-QAOA (programs -> PennyLane circuits), tests, diagrams
docs/                            notes on the small example, QUBO terms, Prog-QAOA (German)
paper/                           LaTeX source of the paper
```

## Setup

Python ≥ 3.10.
```bash
pip install numpy numba simbench pandapower dimod dwave-samplers dwave-hybrid
```

Prog-QAOA (`examples/prog_qaoa/`) additionally needs PennyLane. Tested with Python 3.12;
SimBench power flow only converges with the pinned versions:
```bash
uv venv env --python 3.12
VIRTUAL_ENV=env uv pip install "numpy<2" scipy pennylane "simbench==1.4.0" "pandapower<3" "pandas<2.2" numba tqdm dimod dwave-samplers pytest matplotlib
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
| `--backend` | `numpy` (CPU) · `cupy` (CUDA GPU, needs `cupy`) | `numpy` |

Output per depth: ⟨H⟩, P(feasible), P(optimum), E[F | feasible], approximation ratio, best sampled schedule. `--output` saves everything as JSON. Method, experiments and findings: [docs/if-qaoa.md](docs/if-qaoa.md).
Extra packages for the IF-QAOA scripts: `pip install -r examples/requirements-if-qaoa.txt`.

### `if_qaoa_pennylane.py` – the same IF-QAOA as a PennyLane gate circuit

W states (X + CRY/CNOT), cost layer as MultiRZ gates of the Pauli-Z expansion of the
hard-coded diagonal (exact on all one-hot strings, ≤ (k+1)^(nT) terms), XY ring mixer exact
or Trotterised with IsingXY gates. `--check` reruns the numpy optimiser and compares the
distributions at the same angles; without it the circuit is optimised directly.

```bash
python if_qaoa_pennylane.py legacy/instances/small.json --check --p 5
python if_qaoa_pennylane.py legacy/instances/small.json --p 5 --mixer trotter --trotter-steps 4 --device lightning.qubit
```

| Option | Meaning | Default |
|---|---|---|
| `--device` | `default.qubit` · `lightning.qubit` · `lightning.gpu` (CUDA) | `default.qubit` |
| `--mixer`, `--trotter-steps` | XY ring `exact` or `trotter` with r steps | `exact`, 1 |
| `--cost` | `pauli` (MultiRZ gates) · `diag` (one DiagonalQubitUnitary; dense, small N only) | `pauli` |
| `--check` | compare with the numpy simulator at its optimal angles | off |

Output also lists the gate counts (`qml.specs`), number of cost terms and a CNOT estimate per layer.

### `if_qaoa_batch.py` – many instances, CPU processes or GPU

```bash
python if_qaoa_batch.py make --seeds 1-30 --gens 2 --states 3 --T 2 --out instances/simbench_g2_k3_T2
python if_qaoa_batch.py run instances/simbench_g2_k3_T2/*.json --norm none rank --p 5 --jobs 4 --out B1.jsonl
python if_qaoa_batch.py run instances/simbench_g2_k3_T2/*.json --backend cupy --out B1_gpu.jsonl   # CUDA GPU
python if_qaoa_batch.py summary B1.jsonl --csv B1_summary.csv
```

`make` stores each SimBench instance as JSON (`examples/instances/`), `run` appends one JSON line
per (instance, ansatz, norm, weight case) and skips lines already present (resumable), `summary`
gives median / IQR of P(feasible), P(optimum), ratio, gain over p = 0 (uniform guessing) and runtime.

### `if_qaoa_weights.py` – penalty-weight tuning with train/test split

Scales λ_O and λ_D by factors ≤ 1, keeps only weights that leave the optimum unchanged, picks
the best factors on the train instances and evaluates them on the test instances; also reports
the exact λ_D interval per instance and an oracle reference (λ_D just above the instance's own bound).

```bash
python if_qaoa_weights.py instances/simbench_g2_k3_T2/seed{1..30}.json --train 15 --p 3 --jobs 4 --out W1.json
```

### `if_qaoa_benchmark.py` – runtime over problem size

Time of the brute-force diagonal (hard-coding), of one energy evaluation with numpy / cupy and
with PennyLane devices, for sizes `n x T x k`.

```bash
python if_qaoa_benchmark.py --sizes 2x2x3 2x3x3 3x2x5 --devices default.qubit lightning.qubit --out R1.json
python if_qaoa_benchmark.py --sizes 3x2x5 2x5x3 --cupy --devices lightning.gpu --out R1_gpu.json   # CUDA GPU
```

### `gm_qaoa.py`, `gm_state_prep.py` – GM-QAOA (Grover mixer)

The state never leaves the feasible set: initial state |F⟩ = uniform superposition of all feasible
schedules, Grover mixer exp(-iβ|F⟩⟨F|), same cost diagonal and metrics as `if_qaoa.py`.
`gm_qaoa.py` simulates on the feasible set only; `gm_state_prep.py` builds the PennyLane circuit
(path-counting state preparation, cost layer as local Pauli-Z terms without indicator, Grover mixer),
checks it against `gm_qaoa.py` and counts gates.

```bash
python gm_qaoa.py legacy/instances/small.json --p 5 --check-fair
python gm_state_prep.py --check
python gm_state_prep.py --layer benchmarks/n3_k3_T2/seed_001.json
```

Options, method, results and findings: [docs/gm-qaoa.md](docs/gm-qaoa.md).

### `make_benchmarks.py` – small benchmark instances

```bash
python make_benchmarks.py                       # 50 instances -> benchmarks/n2_k3_T2/seed_001.json ...
```

| Option | Meaning | Default |
|---|---|---|
| `--count`, `--first-seed` | seeds first … first+count−1, one JSON each (same format as `qubo_adapter.py --output`) | 50, 1 |
| `--gens`, `--states`, `--T`, `--grid` | as for `qubo_adapter.py` | 2, 3, 2 |
| `--out` | folder | `benchmarks/n<gens>_k<states>_T<T>` |

### `benchmarks/paper_compare.py` – X mixer vs. GM-QAOA vs. IF-QAOA vs. Prog-QAOA, each QAOA also with log objective (IF-QAOA paper protocol)

```bash
python paper_compare.py n2_k3_T2 n2_k3_T3 n2_k5_T2   # -> paper_results.csv (resumable)
python paper_compare.py n2_k3_T2 n2_k3_T3 n2_k5_T2 --sample 5   # quick sample: 5 random instances per size
```

Instances: `n2_k3_T2` (N = 12), `n2_k3_T3` (N = 18), `n2_k5_T2` (N = 20), 50 each (seeds 1–50). Only n = 2 generators, so N grows by one parameter at a time (T, then k).

p = 1, 2, 3, 4, 6, 8, 12, 16 optimised in sequence (L-BFGS, adjoint gradients, start 0.1, interpolation),
penalty λ as in the paper, metrics P\*, RAAR, TTS = CNOTs · log 0.01 / log(1 − P\*).
Prog-QAOA runs in both variants (X mixer + penalty programs, Grover mixer) on its binary encoding;
its CNOTs include the program ancillas (`prog_qaoa/resources.py`).
`GM-QAOA (log)` and `IF-QAOA (log)` optimise the angles on log(F + ε) (`--norm log0` of `if_qaoa.py`,
[docs/if-qaoa.md](docs/if-qaoa.md) §11); P\*, RAAR and TTS are computed on the raw cost like for all methods.
For GM-QAOA (log) the cost layer is no longer local (log F does not split into pieces), which its CNOT count includes.
Uses the GPU if `cupy` works, otherwise numpy. `paper_compare.ipynb` runs it on Google Colab
(T4 GPU, results on Drive) and draws Fig. 4 (RAAR, P\* over p), Fig. 5b (TTS\* over N), Fig. 5c (TTS\* per instance).

X mixer only, on a Colab GPU (the slow part; resumable, results on Drive):

```bash
python paper_compare.py n2_k3_T3 n2_k5_T2 --methods "X mixer + penalty" --sample 10 --output /content/drive/MyDrive/qaoa_paper_compare/paper_results_xmixer_colab.csv
```

Results of the full run: `docs/results/paper_compare/`, discussed in [docs/if-qaoa.md](docs/if-qaoa.md) §13.

### `benchmarks/circuit_depth.py` – circuit depth of every method (not only CNOTs)

```bash
python circuit_depth.py n2_k3_T2 n2_k3_T3 n2_k5_T2 --seeds 5 --output ../../docs/results/paper_compare/circuit_depth.csv
```

Builds the circuits of `paper_compare.py` in PennyLane, decomposes them into CNOT + single-qubit gates and
counts the ASAP depth of the initial state and of one layer; `plot_results.py` draws `fig_depth.png` from it.

### `plot_results.py` – figures for all findings

```bash
python plot_results.py            # all figures
python plot_results.py --paper    # paper comparison only: docs/results/paper_compare/figures/
                                  # (fig_tts_depth_vs_N also reads docs/results/prog_qaoa_branch/, copied from origin/prog-qaoa)
python plot_results.py --ifqaoa   # IF-QAOA experiments only: docs/results/if_qaoa/figures/
```

Reads only the result files in `docs/results/` (all `paper_results*.csv` are merged, later rows win), skips missing ones,
and draws Fig. 4 / 5b / 5c as in `paper_compare.ipynb`, plus log vs raw, CNOT resources, B1–B5, E1, P2, G1/G2, W1 and R1.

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

### `prog_qaoa/prog_qaoa.py` – Prog-QAOA (Bakó et al.)

Run from `examples/prog_qaoa/`. Integer registers (log k qubits per variable), programs for C, W, O (exact),
D compiled to compute / phase / uncompute circuits; X mixer + ramp programs or feasible initial state +
Grover mixer. Details and results: [docs/prog-qaoa.md](docs/prog-qaoa.md); circuit walk-through:
[docs/prog-qaoa-schaltkreis.md](docs/prog-qaoa-schaltkreis.md).

```bash
python prog_qaoa.py ../legacy/instances/small.json --variant both --p 3 --verify --resources
python prog_qaoa.py --simbench --seed 1 --gens 2 --states 3 --T 2 --variant both --p 3
python draw_circuits.py ../legacy/instances/small.json --trace     # diagrams -> docs/figures/prog_qaoa/
python -m pytest -q
```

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

