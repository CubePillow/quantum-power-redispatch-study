"""Runtime benchmark of the IF-QAOA building blocks over problem size.

Measured for each size (n generators, T time steps, k states; m = n*T
sites, N = m*k qubits):

  brute_force_s   building the IF diagonal classically: evaluate F and the
                  indicator for all k^m one-hot schedules (build_if_diagonal)
                  -> the "hard-coding" step; grows like k^m
  numpy_eval_s    one QAOA energy evaluation at depth p with the one-hot
                  subspace simulator (QAOASim, dimension k^m), CPU
  cupy_eval_s     the same on a CUDA GPU (only if cupy and a GPU exist)
  <device>_eval_s one evaluation of the PennyLane circuit (if_qaoa_pennylane,
                  exact XY mixer, cost layer as MultiRZ gates) on the full 2^N state
  pauli_expansion_s, cost_terms  time and size of the Pauli-Z expansion of
                  the cost diagonal (classical pre-processing for the circuit), for every device in
                  --devices that is installed and for N <= --max-qubits

Instances are random but valid RedispatchInstance objects (seeded), since
the runtimes depend only on the sizes. Each timing is the median of
--repeats runs after one warm-up run.

Usage (from examples/):
    python if_qaoa_benchmark.py --sizes 2x2x3 2x3x3 3x2x3 3x3x3 2x2x5 3x2x5 \
        --devices default.qubit lightning.qubit --out ../docs/results/if_qaoa/R1.json
On a CUDA machine add  --cupy  and  --devices lightning.gpu .
"""
import argparse
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

if __package__:
    from .if_qaoa import QAOASim, array_module, build_if_diagonal, full_space_diagonal, \
        ring_xy_generator
    from .redispatch_instance import RedispatchInstance
else:
    from if_qaoa import QAOASim, array_module, build_if_diagonal, full_space_diagonal, \
        ring_xy_generator
    from redispatch_instance import RedispatchInstance


def random_instance(n, T, k, seed=0, lines=2):
    rng = np.random.default_rng(seed)
    outputs = [np.concatenate([[0.0], np.sort(rng.uniform(10, 100, k - 1))]).tolist()
               for _ in range(n)]
    return RedispatchInstance(
        outputs=outputs, unit_costs=rng.uniform(40, 70, n).tolist(),
        demand=rng.uniform(50, 50 * n, T).tolist(),
        sensitivity=rng.uniform(0, 1, (lines, n)).tolist(),
        limits=rng.uniform(30, 80, (lines, T)).tolist())


def timed(fn, repeats):
    fn()                                   # warm-up (JIT, device allocation)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sizes', nargs='+', default=['2x2x3', '2x3x3', '3x2x3', '3x3x3'],
                    help='n x T x k, e.g. 2x2x3')
    ap.add_argument('--p', type=int, default=3)
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--cupy', action='store_true', help='also time the cupy backend (GPU)')
    ap.add_argument('--devices', nargs='*', default=['default.qubit', 'lightning.qubit'],
                    help='PennyLane devices (e.g. lightning.gpu)')
    ap.add_argument('--max-qubits', type=int, default=20)
    ap.add_argument('--max-dim', type=int, default=5**8, help='limit for k^m')
    ap.add_argument('--out', type=Path, help='JSON (no overwrite)')
    args = ap.parse_args()
    if args.out and args.out.exists():
        ap.error('Output already exists; choose a new path')

    rows = []
    angles = np.linspace(0.2, 0.8, 2 * args.p)
    for size in args.sizes:
        n, T, k = map(int, size.split('x'))
        m, N = n * T, n * T * k
        row = dict(n=n, T=T, k=k, sites=m, qubits=N, schedules=k**m)
        if k**m > args.max_dim:
            print(f'{size}: k^m={k**m} > --max-dim, skipped')
            continue
        inst = random_instance(n, T, k)
        t0 = time.perf_counter()
        d = build_if_diagonal(inst, [1, 0, 100, 100])
        row['brute_force_s'] = time.perf_counter() - t0
        row['feasible'] = int(d.feasible.sum())
        sim = QAOASim(d.h, k, m, ring_xy_generator(k))
        row['numpy_eval_s'] = timed(lambda: sim.energy(angles), args.repeats)
        if args.cupy:
            try:
                cp = array_module('cupy')
                gsim = QAOASim(d.h, k, m, ring_xy_generator(k), xp=cp)
                row['cupy_eval_s'] = timed(lambda: gsim.energy(angles), args.repeats)
            except Exception as exc:          # no cupy / no GPU
                row['cupy_eval_s'] = None
                row['cupy_error'] = repr(exc)
        if N <= args.max_qubits and args.devices:
            from if_qaoa_pennylane import PennyLaneSim, onehot_z_terms
            h_full, _ = full_space_diagonal(inst, d)
            t0 = time.perf_counter()
            row['cost_terms'] = len(onehot_z_terms(d.h, k, m)[1])
            row['pauli_expansion_s'] = time.perf_counter() - t0
            for dev in args.devices:
                try:
                    psim = PennyLaneSim(h_full, m, k, 'onehot', dev, cost='pauli', h_sched=d.h)
                    row[f'{dev}_eval_s'] = timed(lambda: psim.energy(angles), args.repeats)
                    if abs(psim.energy(angles) - sim.energy(angles)) > 1e-8:
                        row[f'{dev}_mismatch'] = True
                except Exception as exc:
                    row[f'{dev}_eval_s'] = None
                    row[f'{dev}_error'] = repr(exc)[:200]
        rows.append(row)
        print(' '.join(f'{key}={v:.3g}' if isinstance(v, float) else f'{key}={v}'
                       for key, v in row.items() if not key.endswith('error')), flush=True)

    if args.out:
        import scipy
        info = dict(command=' '.join(sys.argv), python=platform.python_version(),
                    numpy=np.__version__, scipy=scipy.__version__,
                    machine=platform.machine(), processor=platform.processor(),
                    system=platform.system())
        try:
            import pennylane as qml
            info['pennylane'] = qml.__version__
        except ImportError:
            pass
        args.out.write_text(json.dumps(dict(info=info, p=args.p, rows=rows), indent=2))
        print('Saved:', args.out)


if __name__ == '__main__':
    main()
