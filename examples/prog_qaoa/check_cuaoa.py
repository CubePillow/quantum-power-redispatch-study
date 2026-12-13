"""First check of the CUAOA fork on a GPU (run after building external/cuaoa).

Compares CuaoaSimulator (GPU) with prog_qaoa.Simulator (CPU, NumPy) on one
instance, variant x:
  1 statevector overlap and expectation value for random angles,
  2 adjoint gradient vs. central finite differences of the CPU simulator,
  3 one L-BFGS run on the GPU (energy re-evaluated on the CPU),
  4 runtime of one expectation value, CPU vs. GPU.
Exit code 1 if a check fails.

Usage (from examples/prog_qaoa/, in the conda env with pycuaoa):
  python check_cuaoa.py ../legacy/instances/small.json
  python check_cuaoa.py instances/n2_k3_T4/seed_001.json --p 4
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from cuaoa_backend import CuaoaSimulator  # noqa: E402
from programs import RedispatchPrograms  # noqa: E402
from prog_qaoa import Simulator, linear_ramp  # noqa: E402


def timed(fn, *args, repeat=5):
    fn(*args)                                   # warm-up (GPU allocations)
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn(*args)
    return (time.perf_counter() - t0) / repeat


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', type=Path, help='JSON instance')
    parser.add_argument('--p', type=int, default=3, help='QAOA depth (default: 3)')
    parser.add_argument('--weights', type=float, nargs=4, default=[1, 0, 100, 100])
    parser.add_argument('--device', type=int, default=0, help='CUDA device (default: 0)')
    args = parser.parse_args()

    from redispatch_instance import RedispatchInstance
    data = json.loads(args.input.read_text(encoding='utf-8-sig'))
    inst = RedispatchInstance(**data['instance'])
    programs = RedispatchPrograms(inst, args.weights, 'x')
    cpu = Simulator(programs)
    ok = True
    print(f'{programs.layout.n_data} data qubits, p = {args.p}')
    with CuaoaSimulator(programs, device=args.device) as gpu:
        rng = np.random.default_rng(0)
        for params in [linear_ramp(args.p)] + [rng.uniform(-1, 1, 2 * args.p) for _ in range(3)]:
            overlap = abs(np.vdot(cpu.state(params), gpu.state(params)))
            de = abs(cpu.expectation(params) - gpu.expectation(params))
            good = overlap > 1 - 1e-9 and de < 1e-9
            ok &= good
            print(f"  state |<cpu|gpu>| = {overlap:.12f}, |dE| = {de:.2e}  {'OK' if good else 'FAIL'}")

        params, eps = rng.uniform(-1, 1, 2 * args.p), 1e-6
        value, grad = gpu.gradient(params)
        fd = np.array([(cpu.expectation(params + eps * e) - cpu.expectation(params - eps * e))
                       / (2 * eps) for e in np.eye(2 * args.p)])
        err = float(np.max(np.abs(grad - fd)))
        good = err < 1e-5 and abs(value - cpu.expectation(params)) < 1e-9
        ok &= good
        print(f"  adjoint gradient vs finite differences: max error {err:.2e}  {'OK' if good else 'FAIL'}")

        t0 = time.perf_counter()
        x, energy, evals = gpu.local_optimize(linear_ramp(args.p), 300)
        dt = time.perf_counter() - t0
        good = abs(energy - cpu.expectation(x)) < 1e-9 and energy <= cpu.expectation(linear_ramp(args.p))
        ok &= good
        print(f"  L-BFGS on GPU: <f>/scale {cpu.expectation(linear_ramp(args.p)):.4f} -> {energy:.4f}, "
              f"{evals} evaluations, {dt:.2f} s  {'OK' if good else 'FAIL'}")

        t_cpu, t_gpu = timed(cpu.expectation, params), timed(gpu.expectation, params)
        print(f'  one expectation value: CPU {t_cpu * 1e3:.2f} ms, GPU {t_gpu * 1e3:.2f} ms '
              f'(x{t_cpu / t_gpu:.1f})')
    print('all checks passed' if ok else 'CHECK FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
