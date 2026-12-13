"""Resources of the parallel phase operator, next to the sequential one.

Counting: resources.count of examples/prog_qaoa (decomposition into CNOT +
single-qubit gates, depth = longest chain of gates sharing a wire,
qml.GlobalPhase dropped because qml.specs would count it as a barrier on
all wires). Both the sequential circuit (circuits.py) and the parallel one
are measured this way, so the comparison is fair.

Usage (from examples/prog_qaoa_parallel/):
  python parallel_resources.py ../legacy/instances/small.json --blocks
  python parallel_resources.py ../prog_qaoa/instances/n2_k5_T2/seed_001.json --variant x
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'prog_qaoa'))
sys.path.insert(0, str(HERE.parent))

from parallel_circuits import ACC_MODES, all_wires, ancilla_count, phase_blocks  # noqa: E402
import circuits as seq  # noqa: E402
from mixers import init_fn, mixer_fn  # noqa: E402
from programs import RedispatchPrograms  # noqa: E402
from resources import DepthModel, count  # noqa: E402


def count_gates(qfunc, *args):
    """gates, CNOTs and depth of qfunc(*args) after decomposition into
    CNOT + single-qubit gates, GlobalPhase dropped (resources.count)."""
    c = count(qfunc, None, *args)
    return {'gates': c['gates'], 'cnot': c['cnot'], 'depth': c['depth']}


def _blocks(programs, mode):
    if mode == 'sequential':
        return seq.phase_blocks(programs)
    return phase_blocks(programs, mode)


def wires_of(programs, mode):
    return seq.all_wires(programs) if mode == 'sequential' else all_wires(programs, mode)


def depth_model(programs, mode='slice', exact_max=4):
    """L(p) (resources.DepthModel) of initial state + p layers.
    mode: 'sequential' (circuits.py) or an accumulator mode of parallel_circuits."""
    blocks = _blocks(programs, mode)

    def circuit(p):
        init_fn(programs)(0.0)
        for _ in range(p):
            for _, _, fn in blocks:
                fn(0.3)
            mixer_fn(programs)(0.2)
    return DepthModel(lambda p: count_gates(circuit, p)['depth'], exact_max)


def parallel_depth_model(programs, mode='slice', exact_max=4):
    return depth_model(programs, mode, exact_max)


def layer_resources(programs, mode):
    """counts of one layer (phase operator + mixer)."""
    blocks = _blocks(programs, mode)

    def layer(g):
        for _, _, fn in blocks:
            fn(g)
        mixer_fn(programs)(g)
    return count_gates(layer, 0.3)


def block_resources(programs, mode):
    return {text: count_gates(fn, 0.3) for text, _, fn in _blocks(programs, mode)}


def ancillas(programs, mode):
    return len(wires_of(programs, mode)) - programs.layout.n_data if mode == 'sequential' \
        else ancilla_count(programs, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', type=Path, help='JSON instance')
    parser.add_argument('--weights', type=float, nargs=4, default=[1, 0, 100, 100])
    parser.add_argument('--variant', choices=['x', 'grover', 'both'], default='both')
    parser.add_argument('--p', type=int, nargs='+', default=[1, 4, 8], help='depths for L(p)')
    parser.add_argument('--blocks', action='store_true', help='also print every program block')
    args = parser.parse_args()
    from redispatch_instance import RedispatchInstance
    data = json.loads(args.input.read_text(encoding='utf-8-sig'))
    inst = RedispatchInstance(**data['instance'])
    variants = ['x', 'grover'] if args.variant == 'both' else [args.variant]
    modes = ('sequential',) + ACC_MODES
    print(f'{args.input.name}: n={inst.n} k={inst.k} T={inst.T} L={inst.L}, weights {args.weights}')
    for variant in variants:
        pr = RedispatchPrograms(inst, args.weights, variant)
        print(f'\n[{variant}] {pr.layout.n_data} data qubits')
        print(f"  {'circuit':20} {'ancillas':>8} {'gates':>7} {'CNOT':>7} {'depth':>7}  "
              + '  '.join(f'{f"L({p})":>6}' for p in args.p))
        for mode in modes:
            c, model = layer_resources(pr, mode), depth_model(pr, mode)
            print(f"  {mode:20} {ancillas(pr, mode):8d} {c['gates']:7d} {c['cnot']:7d} {c['depth']:7d}  "
                  + '  '.join(f'{model(p):6d}' for p in args.p))
        if args.blocks:
            s, p = block_resources(pr, 'sequential'), block_resources(pr, 'slice')
            print(f"  {'block':12} {'seq gates':>9} {'seq depth':>9} {'par gates':>9} {'par depth':>9}")
            for text, c in p.items():
                print(f"  {text:12} {s[text]['gates']:9d} {s[text]['depth']:9d} "
                      f"{c['gates']:9d} {c['depth']:9d}")


if __name__ == '__main__':
    main()
