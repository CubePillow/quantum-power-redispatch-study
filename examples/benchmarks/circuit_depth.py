"""Circuit depth of every method of paper_compare.py (initial state and one QAOA layer).

paper_compare.py counts CNOTs only (column L = CNOTs). This script builds the
same circuits in PennyLane, decomposes them into CNOT + single-qubit gates and
counts the depth: the number of gate layers when every gate is placed as early
as its qubits allow (ASAP, in the order the circuit is written; no gate
reordering or commutation is used, so it is the depth of a straightforward
compilation, not an optimised one). All-to-all connectivity is assumed
(no SWAPs).

    X mixer + penalty   RZ per QUBO diagonal, MultiRZ per ZZ pair, RX mixer, H start
    IF-QAOA (+ log)     W state per block, MultiRZ per Pauli-Z term of the masked
                        (log) diagonal, XY ring as one Trotter step of IsingXY
    GM-QAOA             path-counting state preparation A, local cost terms,
                        Grover mixer A X C^{N-1}P X A^dagger (gm_state_prep.py)
    GM-QAOA (log)       as GM-QAOA, cost = Pauli-Z expansion of log F (non-local)
    Prog-QAOA (X/Grover) prog_qaoa/resources.py (qml.specs depth, incl. ancillas)

The depth of p layers is taken as D_init + p * D_layer (an upper bound: ASAP
could let consecutive layers overlap by a few gates).

    python circuit_depth.py n2_k3_T2 n2_k3_T3 n2_k5_T2 --seeds 3 \\
        --output ../../docs/results/paper_compare/circuit_depth.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pennylane as qml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'prog_qaoa'))
sys.argv, _argv = sys.argv[:1], sys.argv          # paper_compare parses nothing at import
import paper_compare as pc  # noqa: E402
sys.argv = _argv
import if_qaoa as ifq  # noqa: E402
import gm_state_prep as gsp  # noqa: E402
from if_qaoa_pennylane import w_state, xy_ring_mixer, onehot_z_terms  # noqa: E402
from qubo_adapter import build_qubo  # noqa: E402

METHODS = pc.METHODS
FIELDS = ['size', 'N', 'instance', 'method', 'D_init', 'D_layer', 'CNOT_init', 'CNOT_layer',
          'gates_layer', 'seconds']


def measure(fn):
    """(CNOT, single-qubit gates, depth) of fn() after decomposition into CNOT + 1q."""
    return gsp.count(gsp.decompose(fn))


def multirz_layer(terms, g=0.3):
    for wires, c in terms:
        if len(wires) == 1:
            qml.RZ(2 * g * c, wires=wires[0])
        else:
            qml.MultiRZ(2 * g * c, wires=list(wires))


_GM = {}


def depth_of(method, inst, w, d):
    n, k, T = inst.n, inst.k, inst.T
    m, N = n * T, n * k * T
    blocks = [list(range(j * k, (j + 1) * k)) for j in range(m)]
    if method == 'X mixer + penalty':
        Q, _, _ = build_qubo(inst, w)
        Q = np.asarray(Q, float)
        pair = np.triu(Q + Q.T, 1)
        big = np.abs(pair).max()
        pairs = list(zip(*np.nonzero(np.abs(pair) > 1e-12 * big)))

        def init():
            for q in range(N):
                qml.Hadamard(q)

        def layer():
            for i in range(N):
                if Q[i, i]:
                    qml.RZ(0.3 * Q[i, i], wires=i)
            for i, j in pairs:
                qml.MultiRZ(0.3, wires=[int(i), int(j)])
            for q in range(N):
                qml.RX(0.6, wires=q)
        return measure(init), measure(layer)
    if method.startswith('Prog-QAOA'):
        from programs import RedispatchPrograms
        from resources import prog_resources
        rows, _, _ = prog_resources(RedispatchPrograms(inst, w, 'x' if '(X)' in method else 'grover'))
        a, l = rows[0][2], rows[-1][2]
        return (a['cnot'], a['gates'] - a['cnot'], a['depth']), (l['cnot'], l['gates'] - l['cnot'], l['depth'])
    if method in ('IF-QAOA', 'IF-QAOA (log)'):
        dd = d if method == 'IF-QAOA' else pc.log_diagonal(inst, w, d)
        _, terms = onehot_z_terms(dd.h, k, m)

        def init():
            for b in blocks:
                w_state(b)

        def layer():
            multirz_layer(terms)
            for b in blocks:
                xy_ring_mixer(0.4, b, 'trotter', 1)
        return measure(init), measure(layer)
    # GM-QAOA, GM-QAOA (log)
    key = (n, k, T)
    prep = lambda: gsp.prep_onehot_path(n, k, T)  # noqa: E731
    if key not in _GM:
        _GM[key] = measure(prep)
    a = _GM[key]
    if method == 'GM-QAOA (log)':
        dl = pc.log_diagonal(inst, w, d)
        _, terms = onehot_z_terms(dl.F, k, m)

        def layer():
            multirz_layer(terms)
            gsp.grover_mixer(0.4, prep, list(range(N)))
    else:
        cterms, _ = gsp.gm_cost_terms(gsp.local_pieces(inst, w, d), k)

        def layer():
            gsp.cost_layer(0.3, cterms)
            gsp.grover_mixer(0.4, prep, list(range(N)))
    return a, measure(layer)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sizes', nargs='+')
    ap.add_argument('--seeds', type=int, default=3, help='first instances per size (depth is ~constant per size)')
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    ap.add_argument('--output', type=Path, default=HERE / 'circuit_depth.csv')
    a = ap.parse_args()
    done = set()
    if a.output.exists() and a.output.stat().st_size:
        with a.output.open() as f:
            done = {(r['instance'], r['method']) for r in csv.DictReader(f)}
    new = not a.output.exists() or a.output.stat().st_size == 0
    with a.output.open('a', newline='') as f:
        wr = csv.DictWriter(f, FIELDS)
        if new:
            wr.writeheader()
        for size in a.sizes:
            for path in sorted((HERE / size).glob('seed_*.json'))[:a.seeds]:
                name = f'{size}/{path.stem}'
                inst, w = pc.load(path)
                d = ifq.build_if_diagonal(inst, w)
                for method in a.methods:
                    if (name, method) in done:
                        continue
                    t0 = time.time()
                    (ci, si, di), (cl, sl, dl) = depth_of(method, inst, w, d)
                    row = dict(size=size, N=inst.n * inst.k * inst.T, instance=name, method=method,
                               D_init=di, D_layer=dl, CNOT_init=ci, CNOT_layer=cl, gates_layer=cl + sl,
                               seconds=round(time.time() - t0, 1))
                    wr.writerow(row)
                    f.flush()
                    print(f'{name:22s} {method:20s} depth init {di:>6d} layer {dl:>7d} | '
                          f'CNOT init {ci:>6d} layer {cl:>7d} ({row["seconds"]} s)', flush=True)


if __name__ == '__main__':
    main()
