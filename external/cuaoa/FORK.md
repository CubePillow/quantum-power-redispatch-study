# CUAOA fork: precomputed cost diagonal

Fork of [CUAOA](https://github.com/JFLXB/cuaoa) (Blenninger, Stein et al., Apache License 2.0),
upstream commit `33a3b2fbb16631c03fb9dff1c43a901ff11d429f` (2025-03-27), for the Prog-QAOA GPU
simulation of `examples/prog_qaoa/` (see `docs/prog-qaoa.md`, section "GPU-Simulation").

Upstream CUAOA builds the cost diagonal on the GPU from a polynomial (QUBO / higher-order terms).
Prog-QAOA programs (comparators, flags, squares of sums) are no short polynomial, but every program
uncomputes its ancillas, so the phase operator on the data qubits is still a diagonal
`exp(-i gamma f(z))`. This fork lets the caller upload any diagonal once; everything else of
CUAOA is unchanged and keeps running on the GPU: statevector, expectation value, sampling, adjoint
gradients and L-BFGS.

## Changes

| File | Change |
| --- | --- |
| `cuaoa/internal/include/wrapper/diagonal.hpp`, `cuaoa/internal/src/wrapper/diagonal.cpp` | new: `setCostDiagonalWrapper` (copy host diagonal to `deviceCostHamiltonian`), `clearCostDiagonalWrapper` |
| `cuaoa/internal/include/cuaoa/handle.hpp` | `customCost`, `customCostNodes` in `CUAOAHandle` |
| `cuaoa/internal/src/cuaoa/functions.cu` | `calcCostHamiltonian` keeps an uploaded diagonal of matching size |
| `cuaoa/internal/Makefile` | `CUDA_ARCH ?= sm_86` instead of the fixed `-arch=sm_86` |
| `cuaoa/build.rs` | rebuild when `CUDA_ARCH` changes |
| `cuaoa/src/bindings/cuaoa/diagonal.rs` | new: Rust FFI `set_cost_diagonal`, `clear_cost_diagonal` |
| `cuaoa/src/bindings/cuaoa/mod.rs`, `cuaoa/src/lib.rs`, `cuaoa/src/prelude.rs` | export them |
| `src/handle.rs`, `src/pymodule.rs`, `src/pycuaoa/__init__.pyi` | Python `pycuaoa.set_cost_diagonal(handle, diagonal)`, `pycuaoa.clear_cost_diagonal(handle)` |

Modified upstream files carry a "Modified in 2026" line below the copyright header.

## Python usage

```python
import numpy as np
import pycuaoa

diag = np.ascontiguousarray(f, dtype=np.float64)        # length 2^n, index = basis state
handle = pycuaoa.create_handle(n)                         # GPU memory for n qubits
pycuaoa.set_cost_diagonal(handle, diag)                   # one host -> device copy
qaoa = pycuaoa.CUAOA.from_map(n, {}, depth=p)             # empty polynomial: the diagonal is used
result = qaoa.optimize(handle, pycuaoa.LBFGSParameters(max_iterations=300))
psi = qaoa.statevector(handle)
handle.destroy()
```

Conventions of CUAOA (read from `kernels.cu`): cost layer `exp(+i gamma h)`, mixer
`RX = exp(-i beta X)` on every qubit, start `|+>^n`, only the X mixer. `examples/prog_qaoa/cuaoa_backend.py`
converts to the Prog-QAOA convention `exp(-i gamma f)` (gamma -> -gamma).

The diagonal stays on the handle until `clear_cost_diagonal` or `destroy`; do not share one handle
between problems of the same size. If the circuit size differs from the diagonal, CUAOA warns on
stderr and falls back to the polynomial.

## Build (NVIDIA GPU, e.g. CIP pool)

Requirements as upstream: CUDA toolkit with `nvcc`, conda (for `custatevec` and `liblbfgs`), Rust,
`uv`, Python >= 3.11. Set `CUDA_ARCH` to the GPU (`nvidia-smi --query-gpu=compute_cap --format=csv`:
7.5 -> `sm_75`, 8.6 -> `sm_86`, 8.9 -> `sm_89`).

```bash
conda create -n cuaoa python=3.12 -y && conda activate cuaoa
cd external/cuaoa
CUDA_ARCH=sm_86 ./install.sh --verbose        # conda install custatevec liblbfgs, uv build, pip install wheel
pip install numpy scipy pennylane tqdm       # for examples/prog_qaoa
cd ../../examples/prog_qaoa && python check_cuaoa.py ../legacy/instances/small.json
```

`CUDA_PATH` (default `/usr/local/cuda`) can be overridden the same way. The fork has not been
built here (no NVIDIA GPU on the development machine); `check_cuaoa.py` is the first test on a GPU.
