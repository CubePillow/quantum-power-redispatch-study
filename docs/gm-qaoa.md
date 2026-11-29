# GM-QAOA (Grover-Mixer QAOA) for the Redispatch Problem

Code: `examples/gm_qaoa.py`, circuit check `examples/gm_qaoa_qiskit_check.py`. Builds on `examples/if_qaoa.py` (cost diagonal, optimiser, metrics), see [if-qaoa.md](if-qaoa.md).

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

## Findings

- **Correct:** the circuit check, the fair-sampling property and the optimum all hold.
- **Always feasible and monotone:** P(feasible) = 1 at every depth, and $\langle H\rangle$, ratio and P(optimum) improve monotonically with p (for IF-QAOA, P(optimum) is not monotone).
- **Better than IF-QAOA in ratio everywhere**, and in P(optimum) on SimBench (0.0020 vs. 0.0009; optimum sampled from p = 1, IF-QAOA rank 2 at p = 4).
- **Weights hardly matter:** the three small weight sets give almost the same curves. $\lambda_D D$ dominates F, so all schedules with $D = 0$ have $h \approx -1$, and the Grover mixer treats near-equal values almost equally. The optimum therefore gets about the same probability whichever of these schedules it is. IF-QAOA instead favours schedules by mixer structure, so it is better for (1,0,100,100) and much worse for (1,0,0,100). Separate normalisation of C, W, O, D is needed before comparing P(optimum) further.
- **Expensive circuit:** the brute-force state preparation dominates the gate count (≈ 42 000 CNOT already for 12 qubits and p = 3).

## Limitations

- **Enumeration:** $\mathcal F$ and $h$ are computed for all schedules, so this is a simulation device for small instances.
- **State preparation:** a generic `StatePreparation` of $\lvert F\rangle$ is exponentially deep, so the circuit is not realistic for hardware. With only one-hot and ramp, $\mathcal F$ factorises per generator, $\lvert F\rangle=\bigotimes_a\lvert F_a\rangle$, which would allow smaller circuits.
- **Near-degenerate costs:** as for IF-QAOA, $\lambda_D D$ dominates $F$, so all schedules with $D=0$ have almost the same $h$. Normalising C, W, O, D separately is still open.
- Local optimiser (L-BFGS-B), ideal statevector, no noise.

## References

- A. Bärtschi, S. Eidenbenz, *Grover Mixers for QAOA: Shifting Complexity from Mixer Design to State Preparation*, IEEE QCE 2020.
- D. Bucher, J. Stein, S. Feld, C. Linnhoff-Popien, *Penalty-free approach to accelerating constrained quantum optimization*, Phys. Rev. A 112, 062605 (2025).
- J. Stein et al., *CUAOA: A Novel CUDA-Accelerated Simulation Framework for the QAOA*, arXiv:2407.13012.
