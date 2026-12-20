# GM-QAOA (Grover-Mixer QAOA) for the Redispatch Problem

Code: `examples/gm_qaoa.py` (simulation), `examples/gm_qaoa_qiskit_check.py` (first circuit check), `examples/gm_state_prep.py` (PennyLane circuit: state preparation, cost layer, mixer, gate counts). Builds on `examples/if_qaoa.py` (cost diagonal, optimiser, metrics), see [if-qaoa.md](if-qaoa.md).

## Idea

GM-QAOA keeps the state inside the feasible set at all times, so no penalties and no indicator are needed (Bärtschi & Eidenbenz, *Grover Mixers for QAOA*).

| Part | Definition |
| --- | --- |
| Feasible set $\mathcal F$ | schedules that are one-hot and satisfy the ramp (with `--hard-lines` also $O=0$) |
| Initial state | $\lvert F\rangle = \frac{1}{\sqrt{\lvert\mathcal F\rvert}}\sum_{z\in\mathcal F}\lvert z\rangle$ |
| Cost layer | $U_C(\gamma)=e^{-i\gamma H_C}$, $H_C=\mathrm{diag}(h)$ |
| Grover mixer | $U_M(\beta)=e^{-i\beta\lvert F\rangle\langle F\rvert}=I-(1-e^{-i\beta})\lvert F\rangle\langle F\rvert$ |

The cost diagonal is normalised as in IF-QAOA, $h(z)=(F(z)-F_{ub})/(F_{ub}-F_{\min})\in[-1,0]$ with optimum $-1$, so all metrics can be compared directly with IF-QAOA.

## Brute-force simulation

Following the feedback (implement the Grover mixer by brute force) and the precomputed cost diagonal of CUAOA (Stein et al., arXiv:2407.13012):

1. Enumerate all $k^{nT}$ one-hot schedules classically and keep the feasible ones (`build_if_diagonal` from `if_qaoa.py`).
2. Simulate only on $\mathcal F$ (small: 49 states, SimBench seed 7: 2 197 states).
3. Cost layer: multiply every amplitude by $e^{-i\gamma h(z)}$.
4. Mixer: rank-1 update $\psi \leftarrow \psi-(1-e^{-i\beta})\,\mathrm{mean}(\psi)$, so one layer costs $O(\lvert\mathcal F\rvert)$.
5. Optimise $(\gamma,\beta)$ layer by layer and report $\langle H\rangle$, P(feasible), P(optimum), ratio and best-of-shots rank (`optimise`, `report` from `if_qaoa.py`).

## Correctness checks

- **Qiskit circuit** (`gm_qaoa_qiskit_check.py`): the same GM-QAOA as a real circuit on all $nkT$ qubits ($\lvert F\rangle$ via `StatePreparation` $A$, cost via `Diagonal`, mixer as $A\,(I-(1-e^{-i\beta})\lvert 0\rangle\langle 0\rvert)\,A^\dagger$). For the same angles, the probabilities of all schedules must agree with `gm_qaoa.py` and no probability may leave $\mathcal F$.
- **PennyLane circuit** (`gm_state_prep.py`): path-counting state preparation instead of `StatePreparation`, cost layer as MultiRZ gates; must reproduce `gm_qaoa.py` and the P(optimum) of a saved result (see [Circuit](#circuit-state-preparation-cost-layer-mixer)).
- **Fair sampling** (`--check-fair`): with a Grover mixer, schedules with the same objective value always have the same probability.
- **Optimum**: the reported optimum equals the enumeration and MILP optimum.

## Usage

Needs `if_qaoa.py` (branch `gm-qaoa` includes the `IF-QAOA` branch); the circuit check needs `pip install qiskit` (tested with Qiskit 2.x). From `examples/`:

```bash
python gm_qaoa.py legacy/instances/small.json --p 5 --check-fair
python gm_qaoa.py legacy/instances/simbench_seed7_T2.json --p 4 --check-fair
python gm_qaoa_qiskit_check.py legacy/instances/small.json --p 2
python gm_qaoa_qiskit_check.py legacy/instances/small.json --p 3 --seed 1 --gates
```

`--output file.json` saves command, versions, metrics and angles (as in `if_qaoa.py`); `--gates` prints depth and gate counts of the transpiled circuit.

Circuit construction and gate counts (`pip install pennylane`, tested with PennyLane 0.45.1; see [Circuit](#circuit-state-preparation-cost-layer-mixer)):

```bash
python gm_state_prep.py --check                                   # A|0> = |F> for all four constructions
python gm_state_prep.py --sizes 2x3x2 3x3x2 2x3x3 2x5x2 3x5x2      # gate count of A and of one Grover mixer
python gm_state_prep.py --qaoa benchmarks/n3_k3_T2/seed_001.json \
    --from-result ../docs/results/gm_qaoa/n3_k3_T2/seed_001.json --cost pauli   # whole circuit vs. gm_qaoa.py
python gm_state_prep.py --layer benchmarks/n3_k3_T2/seed_001.json  # gate count of one full layer
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--sizes`, `--methods` | sizes `n x k x T`; `onehot-path`, `binary-path`, `onehot-gen`, `onehot-full` | 5 sizes, all |
| `--check` | simulate $A$ and compare with the enumerated $\lvert F\rangle$ (up to 20 qubits) | off |
| `--qaoa`, `--from-result`, `--p`, `--angles` | GM-QAOA as a circuit vs. `GMSim`; angles from a result file, random or given | – |
| `--cost` | `--qaoa`: cost layer on the state vector (`diag`) or as MultiRZ gates (`pauli`) | `diag` |
| `--layer` | JSON instances: gate count of $A$, cost layer, mixer and one layer | – |
| `--weights`, `--norm` | as in `gm_qaoa.py` (`--norm none` or `terms`) | JSON, `none` |
| `--device` | `default.qubit`, `lightning.qubit`, `lightning.gpu` | `default.qubit` |
| `--mcp`, `--check-mcp` | controlled phase of the mixer: `none`, `chain` or `tree` ($N-2$ ancillas); check against the exact operation | `none` |
| `--output` | resources as CSV (no overwrite) | – |

## Results

Raw results: `docs/results/gm_qaoa/` (`G1_small`, `G2_simbench7`, `.json` and `.log`), Python 3.11, numpy 2.4.6, scipy 1.17.1.

```bash
python gm_qaoa.py legacy/instances/small.json --p 5 --output ../docs/results/gm_qaoa/G1_small.json
python gm_qaoa.py legacy/instances/simbench_seed7_T2.json --p 4 --output ../docs/results/gm_qaoa/G2_simbench7.json
```

**Checks**

| Check | Result |
| --- | --- |
| Qiskit circuit vs. `gm_qaoa.py` (small, p = 2 and p = 3) | agree; $\langle H\rangle$ equal to 10 digits |
| Fair sampling (small, 3 weight sets × p = 1…5) | max. probability difference for equal F = 0 in all 15 cases |
| Optimum | small: 70 / 110 / 210, SimBench: 156 932.06, equal to enumeration and MILP |
| Circuit size (small, 12 qubits, p = 3, transpiled to {cx, u}) | depth 81 609, 42 189 CNOT |

**GM-QAOA**

| Instance | weights | p | P(feasible) | P(optimum) | ratio | best of 1 000 (rank) |
| --- | --- | --- | --- | --- | --- | --- |
| small | (1,0,0,100) | 0 → 5 | 1.000 | 0.020 → 0.160 | 0.747 → 0.969 | 1 |
| small | (1,0,100,100) | 0 → 5 | 1.000 | 0.020 → 0.151 | 0.747 → 0.964 | 1 |
| small | (1,10,100,100) | 0 → 5 | 1.000 | 0.020 → 0.161 | 0.747 → 0.968 | 1 |
| SimBench seed 7 | (1,0,100,100) | 0 → 4 | 1.000 | 0.0005 → 0.0020 | 0.838 → 0.960 | 6 at p = 0, 1 from p = 1 |

**Comparison with IF-QAOA (one-hot ansatz, same optimiser and metrics, numbers from [if-qaoa.md](if-qaoa.md))**

| Instance | weights | p | P(optimum) GM / IF | ratio GM / IF | P(feasible) GM / IF |
| --- | --- | --- | --- | --- | --- |
| small | (1,0,0,100) | 5 | 0.160 / 0.038 | 0.969 / 0.935 | 1.000 / 0.997 |
| small | (1,0,100,100) | 5 | 0.151 / 0.192 | 0.964 / 0.946 | 1.000 / 0.998 |
| small | (1,10,100,100) | 5 | 0.161 / 0.192 | 0.968 / 0.946 | 1.000 / 0.998 |
| SimBench seed 7 | (1,0,100,100) | 4 | 0.0020 / 0.0009 | 0.960 / 0.902 | 1.000 / 0.930 |

**Larger instances**

Instances from `make_benchmarks.py --count 20` for each size. Many seeds pick the same generators and lines and differ only in the unit costs; with these weights (D and O dominate) they give almost the same results, so one seed per generator/line combination is used: n3_k3_T2 seeds 001 002 004 007 009 011 012, n2_k3_T3 and n2_k5_T2 seeds 001 002 004 007 011 012. Weights (1,0,100,100), p = 5, 5 restarts. Raw results: `docs/results/gm_qaoa/<size>/seed_XXX.json`.

```bash
python gm_qaoa.py benchmarks/n3_k3_T2/seed_001.json --p 5 --output ../docs/results/gm_qaoa/n3_k3_T2/seed_001.json
python milp_solver.py benchmarks/n3_k3_T2/seed_001.json --check          # optimum vs. enumeration
```

| Size | instances | qubits | feasible / all schedules | P(feasible) | P(optimum) p = 0 → 5, mean (min–max) | gain over p = 0 | ratio mean (min) | best of 1 000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| n3_k3_T2 | 7 | 18 | 343 / 729 | 1.00 | 0.0029 → 0.024 (0.012–0.038) | 8.4× | 0.966 (0.958) | rank 1 in all |
| n2_k3_T3 | 6 | 18 | 289 / 729 | 1.00 | 0.0035 → 0.030 (0.014–0.046) | 8.6× | 0.960 (0.921) | rank 1 in all |
| n2_k5_T2 | 6 | 20 | 169 / 625 | 1.00 | 0.0059 → 0.037 (0.024–0.063) | 6.3× | 0.964 (0.945) | rank 1 in all |

MILP and enumeration agree on all 19 instances. Shots for a 99 % chance to sample the optimum, $\ln 0.01/\ln(1-P)$: about 216 / 175 / 134 on average.

## Circuit: state preparation, cost layer, mixer

`gm_state_prep.py` builds GM-QAOA as a PennyLane circuit on all $N=nkT$ one-hot qubits (wire $(t\cdot n+a)\cdot k+i$, as in the Qiskit check) and counts gates after decomposition into CNOT + single-qubit gates, without ancillas. One layer is

$$U_C(\gamma)\;\cdot\;U_M(\beta)=U_C(\gamma)\;\cdot\;A\,X^{\otimes N}\,C^{N-1}P(-\beta)\,X^{\otimes N}A^\dagger ,\qquad A\lvert 0\rangle=\lvert F\rangle .$$

### State preparation $A$ (path counting)

Generators are independent, so $A=A_1\cdots A_n$. For one generator let $N_t(i)$ be the number of ramp-feasible completions $z_t,\dots,z_{T-1}$ with $z_t=i$:

$$N_{T-1}(i)=1,\qquad N_t(i)=\sum_{\lvert j-i\rvert\le 1}N_{t+1}(j).$$

Time step 0 gets amplitude $\propto\sqrt{N_0(i)}$; time step $t>0$, given $z_{t-1}=i$, gets amplitude $\propto\sqrt{N_t(j)}$ on the at most 3 levels $j=i-1,i,i+1$. Then every feasible path has the same amplitude (exact, no approximation). In one-hot encoding "$z_{t-1}=i$" is a single qubit, so each conditional step has one control and loads at most 3 one-hot positions with an X/CRY/CNOT cascade; the gate count is linear in $nkT$. The binary variant is the same construction as `feasible_prep` of the prog-qaoa branch (control on a $\lceil\log_2 k\rceil$-qubit value, Möttönen state preparation as target).

CNOT count of $A$ (`docs/results/gm_qaoa/state_prep_resources.csv`):

| Size | qubits one-hot / binary | $\lvert\mathcal F\rvert$ | one-hot path | binary path | generic per generator | generic on all qubits |
| --- | --- | --- | --- | --- | --- | --- |
| 2x3x2 | 12 / 8 | 49 | **98** | 356 | 124 | 4 094 |
| 3x3x2 | 18 / 12 | 343 | **147** | 534 | 186 | – |
| 2x3x3 | 18 / 12 | 289 | **184** | 708 | 1 020 | – |
| 2x5x2 | 20 / 12 | 169 | **194** | 5 412 | 2 044 | – |
| 3x5x2 | 30 / 18 | 2 197 | **291** | 8 118 | 3 066 | – |

Growth in T (3 generators, k = 3): $\lvert\mathcal F\rvert$ = 343, 68 921, 1.4·10⁷, 2.7·10⁹ for T = 2, 4, 6, 8, while $A$ needs 147, 405, 663, 921 CNOT (one-hot path) and 534, 1 590, 2 646, 3 702 (binary path): linear in T.

### Cost layer $U_C$ without indicator

GM-QAOA never has amplitude on infeasible schedules, so $U_C$ may take any value there and needs no indicator $1(z)$. On all one-hot schedules $H_C=(F-F_{ub})/(F_{ub}-F_{\min})$ is a sum of local pieces:

| Term | Sites (one-hot blocks) | Piece |
| --- | --- | --- |
| C | $(t,a)$ | $\mu_C\,c_a\,p_{a,z}$ |
| W | $(t,a),(t+1,a)$ | $\mu_W\,sf\,\lvert p_{a,z'}-p_{a,z}\rvert$ |
| D | one or two blocks at the same $t$ | $\lambda_D(P_t-\tau_t)^2$ expanded into one- and two-block parts |
| O | the $n$ blocks at the same $t$, one piece per line | $\mu_O\,1[\sum_a S_{\ell a}p_{a,z_a}\ge M_{\ell t}]$ (exact) |

Each piece is expanded in Pauli Z only over its own blocks ($x=(1-Z)/2$, same formula as `onehot_z_terms` of `if_qaoa_pennylane.py`), equal Z strings are merged, and every term is one MultiRZ gate with $2(\lvert S\rvert-1)$ CNOT. The largest term acts on $n$ qubits and the number of terms grows linearly in T. The script checks that the pieces reproduce $F$ on all schedules. For comparison it also expands the masked IF diagonal $1(z)(F-F_{ub})$, which couples all blocks: up to $(k+1)^{nT}$ terms on up to $nT$ qubits.

### One full layer

CNOT per layer, weights (1,0,100,100) (`docs/results/gm_qaoa/layer_resources.csv`):

| Instance | qubits | $A$ | $U_C$ GM (terms, max. weight) | $U_C$ IF-style with $1(z)$ | mixer | one layer GM |
| --- | --- | --- | --- | --- | --- | --- |
| n3_k3_T2 seeds 001 002 004 | 18 | 147 | 128–260 (68–110, 3) | 18 024 (2 742, 6) | 4 718 | 4 846–4 978 |
| n2_k3_T3 seeds 001 002 004 | 18 | 184 | 30–32 (30–32, 2) | 16 192 (2 498, 6) | 4 792 | 4 822–4 824 |
| n2_k5_T2 seeds 001 002 004 | 20 | 194 | 68–72 (52–56, 2) | 2 300 (574, 4) | 6 204 | 6 272–6 276 |
| `instances/simbench_seed3_T8.json` (3x5x8) | 120 | 1 821 | 2 680 (1 027, 3) | – (not expandable) | 135 834 | 138 514 |

The cost layer varies between instances only through O (how many lines can be overloaded at these levels). The binary counterpart with the compiled $U_C$ of Prog-QAOA (`prog_qaoa.py --variant grover --resources`, prog-qaoa branch) is still to be added.

### Mixer with ancillas (`--mcp`)

The $N$-qubit controlled phase of $U_M$ can be decomposed with $N-2$ clean ancilla qubits: Toffoli gates compute the AND of the $N$ qubits (after the $X$ layer), one controlled phase acts on the last two, and the Toffolis are undone, so the ancillas end in $\lvert 0\rangle$. `--mcp chain` places the Toffolis one after another (depth linear in $N$), `--mcp tree` as a balanced tree (depth $\sim\log_2 N$); both need $12N-22$ CNOT instead of about $N^2$. `--mcp none` (default) keeps PennyLane's decomposition without ancillas, as in the tables above. Check: `--check-mcp` compares both with the exact operation for $N = 1,\dots,9$ (error $<10^{-15}$, ancillas back in $\lvert 0\rangle$); `--qaoa legacy/instances/small.json --p 2 --mcp tree --cost pauli` reproduces `GMSim` (12 data + 10 ancilla qubits).

One layer (cost + mixer), weights (1,0,100,100):

| Instance | qubits + ancillas | CNOT none → tree | depth none → tree |
| --- | --- | --- | --- |
| n3_k3_T2 seed 001 | 18 + 16 | 4 846 → 616 | 7 509 → 305 |
| n2_k3_T3 seed 001 | 18 + 16 | 4 824 → 594 | 7 566 → 359 |
| n2_k5_T2 seed 001 | 20 + 18 | 6 276 → 678 | 9 919 → 408 |

Grover mixer alone, `tree`: one-hot 488 CNOT / depth 241 vs. binary 1 190 / 812 (3x3x2), 606 / 384 vs. 10 946 / 10 402 (2x5x2), 2 684 / 931 vs. 7 958 / 5 276 (3x3x8). With ancillas the one-hot mixer is cheaper than the binary one at every size. In `benchmarks/paper_compare.py`, `--mcp tree` applies the same decomposition to GM-QAOA and Prog-QAOA (Grover); `--update-resources --mcp tree` recomputes the costs and TTS of a finished result file (P\*, shots unchanged).

### Checks

| Check | Result |
| --- | --- |
| $A\lvert 0\rangle$ vs. enumerated $\lvert F\rangle$, 6 sizes up to 18 qubits, all four constructions | max. amplitude error ≤ 1.3e-13 |
| whole circuit ($A$, Grover mixers, $U_C$ as MultiRZ gates) vs. `gm_qaoa.py`, n3_k3_T2 seed 001, p = 5 angles from the result file | P(optimum) 0.038031 in circuit, `GMSim` and result file; max. probability difference 5e-16, probability outside $\mathcal F$ 9e-15 |
| local pieces vs. $F$ on all schedules (every `--layer` instance) | residual ≤ 1e-15 |

## Findings

- **Correct:** the circuit check, the fair-sampling property and the optimum all hold.
- **Always feasible and monotone:** P(feasible) = 1 at every depth, and $\langle H\rangle$, ratio and P(optimum) improve monotonically with p (for IF-QAOA, P(optimum) is not monotone).
- **Better than IF-QAOA in ratio everywhere**, and in P(optimum) on SimBench (0.0020 vs. 0.0009; optimum sampled from p = 1, IF-QAOA rank 2 at p = 4).
- **Weights hardly matter:** the three small weight sets give almost the same curves. $\lambda_D D$ dominates F, so all schedules with $D = 0$ have $h \approx -1$, and the Grover mixer treats near-equal values almost equally. The optimum therefore gets about the same probability whichever of these schedules it is. IF-QAOA instead favours schedules by mixer structure, so it is better for (1,0,100,100) and much worse for (1,0,0,100). Separate normalisation of C, W, O, D is needed before comparing P(optimum) further.
- **Larger instances:** on 19 distinct instances of three sizes (18–20 qubits) GM-QAOA stays at P(feasible) = 1, ratio ≈ 0.96 and gives P(optimum) 6–9× above uniform sampling at p = 5; the optimum is always among 1 000 shots.
- **State preparation is cheap with path counting:** $\lvert\mathcal F\rvert$ grows exponentially in T, the CNOT count of $A$ only linearly (921 CNOT for 2.7·10⁹ feasible schedules). The generic `StatePreparation` of the first Qiskit check (≈ 42 000 CNOT for 12 qubits and p = 3) is not needed. One-hot path counting is 3.6–28× cheaper than the binary variant.
- **The cost layer needs no indicator:** without $1(z)$ it is a sum of local terms on at most $n$ qubits, about 30–540× cheaper than the IF-style expansion with $1(z)$, and linear in T.
- **The mixer is the bottleneck:** 95–99 % of the CNOT of one layer come from the $N$-qubit controlled phase in $U_M$ (decomposed without ancillas). One-hot or binary encoding changes $N$, so binary is cheaper per layer for k = 3 (fewer qubits) and one-hot for k = 5 (cheaper $A$). With $N-2$ ancillas (`--mcp tree`) a layer needs about 8× fewer CNOT and 25× less depth, and the one-hot mixer becomes the cheaper one at every size; the price is almost twice the qubits.

## Limitations

- **Enumeration:** $\mathcal F$ and $h$ are computed for all schedules, so this is a simulation device for small instances.
- **Multi-controlled phase:** without ancillas it dominates every layer; with `--mcp tree` it is linear in CNOT and logarithmic in depth, but needs $N-2$ extra qubits. Decompositions with one or no ancilla and relative-phase Toffolis (fewer CNOT) are not implemented.
- **O in the cost layer:** exact, but exponential in the number of generators per time step ($(k+1)^n$ terms per line); for many generators the compiled O of Prog-QAOA (binary) is the scalable alternative.
- **Circuit check size:** `--qaoa` simulates all $2^N$ amplitudes, so up to about 22 qubits; gate counts (`--layer`, resources) work for any size.
- **Near-degenerate costs:** as for IF-QAOA, $\lambda_D D$ dominates $F$, so all schedules with $D=0$ have almost the same $h$. Normalising C, W, O, D separately is still open.
- Local optimiser (L-BFGS-B), ideal statevector, no noise.

## References

- A. Bärtschi, S. Eidenbenz, *Grover Mixers for QAOA: Shifting Complexity from Mixer Design to State Preparation*, IEEE QCE 2020.
- D. Bucher, J. Stein, S. Feld, C. Linnhoff-Popien, *Penalty-free approach to accelerating constrained quantum optimization*, Phys. Rev. A 112, 062605 (2025).
- B. Bakó, A. Glos, Ö. Salehi, Z. Zimborás, *Prog-QAOA: Framework for resource-efficient quantum optimization through classical programs*, Quantum (2025), arXiv:2209.03386.
- J. Stein et al., *CUAOA: A Novel CUDA-Accelerated Simulation Framework for the QAOA*, arXiv:2407.13012.
