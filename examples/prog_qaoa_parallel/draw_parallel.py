"""Draw the parallel Prog-QAOA circuits (parallel_circuits.py).

Writes PNG diagrams (qml.draw_mpl, as draw_circuits.py does for the
sequential circuit) to docs/figures/prog_qaoa_parallel/:
  p1_layer_slice       one QAOA layer (variant x), programs as boxes,
                       one accumulator per time step: boxes of different
                       time steps share no wire and stand in one column
  p2_layer_shared      the same layer with one shared accumulator
                       (ideas 1 and 2 only): the O/D boxes run one after
                       the other, as in the sequential circuit
  p3_fourier_add       flag-free lookup adder of O(t0, l0) in the Fourier
                       basis: one multi-controlled phase per monomial and
                       accumulator wire, round-robin order
  p4_overload_O        O(t0, l0): QFT, Fourier addition, QFT^-1, phase on
                       the sign bit, uncompute (sub-steps as boxes)
  p5_demand_D          D(t0): the same with the square phase
and prints depth, CNOTs and ancillas of one layer for every accumulator
mode next to the sequential circuit (parallel_resources.layer_resources).

Usage (from examples/prog_qaoa_parallel/):
  python draw_parallel.py ../legacy/instances/small.json
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import pennylane as qml

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'prog_qaoa'))
sys.path.insert(0, str(HERE.parent))

from circuits import Block, sign_phase, square_phase, time_slice_wires  # noqa: E402
from encoding import load_json  # noqa: E402
from mixers import init_fn, mixer_fn  # noqa: E402
from parallel_circuits import (acc_groups, all_wires, fourier_add,  # noqa: E402
                               phase_blocks, qft)
from programs import RedispatchPrograms  # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / 'docs' / 'figures' / 'prog_qaoa_parallel'


def save(name, qfunc, wires, max_length=None):
    """Draw qfunc() on wires (no measurements)."""
    fig, _ = qml.draw_mpl(qfunc, wire_order=wires, style='pennylane',
                          decimals=None, max_length=max_length)()
    path = OUT / f'{name}.png'
    fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print('wrote', path.relative_to(ROOT))


def boxed_layer(programs, mode, gamma=0.5, beta=0.3):
    """Initial state, phase programs and mixer, every program one box."""
    lay = programs.layout

    def circuit():
        Block(0.0, wires=lay.data_wires, fn=init_fn(programs), text='H')
        for label, wires, fn in phase_blocks(programs, mode):
            Block(gamma, wires=wires, fn=fn, text=label)
        Block(beta, wires=lay.data_wires, fn=mixer_fn(programs), text='X mixer')
    return circuit


def box(fn, wires, text):
    Block(0.0, wires=wires, fn=lambda _p: fn(), text=text)


def program_steps(programs, key, acc, gamma=0.5):
    """O or D program with QFT / Fourier addition / QFT^-1 as boxes."""
    kind, t = key[0], key[1]
    fps = programs.overload[(t, key[2])] if kind == 'O' else programs.demand[t]
    regs = time_slice_wires(programs.layout, t)
    data = sum(regs, [])
    w = programs.weights[2 if kind == 'O' else 3] / programs.scale

    def circuit():
        box(lambda: qft(acc), acc, 'QFT')
        box(lambda: fourier_add(fps, regs, acc), data + acc, '+Σ (Fourier)')
        box(lambda: qml.adjoint(qft)(acc), acc, 'QFT†')
        if kind == 'O':
            sign_phase(-gamma * w, acc)
        else:
            square_phase(gamma * w * fps.delta ** 2, acc)
        box(lambda: qft(acc), acc, 'QFT')
        box(lambda: qml.adjoint(fourier_add)(fps, regs, acc), data + acc, '−Σ (Fourier)')
        box(lambda: qml.adjoint(qft)(acc), acc, 'QFT†')
    return circuit, data + acc


def grouped_wires(programs, mode):
    """Wire order for drawings: data of time step t, then its accumulator.
    qml.draw_mpl draws a box over every wire between its first and last
    one, so a time step's boxes only stay off the other time steps' wires
    (and can share a column with them) if its wires are adjacent."""
    lay = programs.layout
    groups = acc_groups(programs, mode)
    order, seen = [], set()
    for t in range(programs.inst.T):
        for w in sum(time_slice_wires(lay, t), []):
            order.append(w)
        for key, acc in groups.items():
            if key[1] == t:
                for w in acc:
                    if w not in seen:
                        seen.add(w)
                        order.append(w)
    rest = [w for w in all_wires(programs, mode) if w not in order]
    return order + rest


def round_robin(fps, regs, acc, key):
    """Schedule of fourier_add: round r (column) x accumulator wire (row),
    cell = register whose controlled phases act on that wire in that round
    and their number. qml.draw_mpl serializes these gates (their drawn
    control lines cross), so the schedule is drawn separately."""
    from parallel_circuits import moebius
    m, b, n = len(acc), len(regs[0]), len(regs)
    table = fps.lookup(b)
    alphas = [moebius(table[a], b) for a in range(n)]
    mod = 1 << m
    colors = ['#257de0', '#f47230', '#00b894']        # dataviz slots 1-3
    fig, ax = plt.subplots(figsize=(1.1 * m + 1.6, 0.55 * m + 1.4), facecolor='white')
    for r in range(m):
        for a in range(n):
            i = (a + r) % m
            gates = sum(1 for S, c in alphas[a].items() if S and (c << i) % mod)
            y = i                                       # row 0 = acc[MSB] on top
            ax.add_patch(plt.Rectangle((r + 0.06, y + 0.08), 0.88, 0.84, color=colors[a % 3],
                                       alpha=0.9 if gates else 0.25, linewidth=0))
            reg = regs[a][0].rsplit('[', 1)[0]
            ax.text(r + 0.5, y + 0.5, f'{reg}\n{gates} G.', ha='center', va='center',
                    fontsize=8, color='white' if gates else '#191919')
    ax.set_xlim(0, m)
    ax.set_ylim(m, 0)
    ax.set_xticks([r + 0.5 for r in range(m)], [f'Runde {r}' for r in range(m)], fontsize=8)
    ax.set_yticks([i + 0.5 for i in range(m)], acc, fontsize=8)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(f'Round-Robin von +Σ für {key[0]} t{key[1]} l{key[2]}: Register a → Bit (a + r) mod {m}\n'
                 'gleiche Spalte = keine gemeinsamen Drähte = gleichzeitig; G. = gesteuerte Phasen',
                 fontsize=9, loc='left', color='#191919')
    path = OUT / 'p3b_round_robin.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote', path.relative_to(ROOT))


def draw_all(programs):
    OUT.mkdir(parents=True, exist_ok=True)
    lay = programs.layout
    for mode, name in (('slice', 'p1_layer_slice'), ('shared', 'p2_layer_shared')):
        save(name, boxed_layer(programs, mode), grouped_wires(programs, mode))

    groups = acc_groups(programs, 'slice')
    key_o = next(k for k in groups if k[0] == 'O')
    key_d = next(k for k in groups if k[0] == 'D')
    acc = groups[key_o]
    regs = time_slice_wires(lay, key_o[1])
    fps = programs.overload[(key_o[1], key_o[2])]
    save('p3_fourier_add', lambda: fourier_add(fps, regs, acc), sum(regs, []) + acc)
    round_robin(fps, regs, acc, key_o)
    for name, key in (('p4_overload_O', key_o), ('p5_demand_D', key_d)):
        circuit, wires = program_steps(programs, key, groups[key])
        save(name, circuit, wires)


def print_resources(programs):
    from parallel_resources import ancillas, layer_resources
    print(f"{'circuit':12} {'ancillas':>8} {'CNOT':>7} {'depth':>7}  (one layer, variant {programs.variant})")
    for mode in ('sequential', 'shared', 'slice', 'program'):
        res = layer_resources(programs, mode)
        print(f"{mode:12} {ancillas(programs, mode):8d} {res['cnot']:7d} {res['depth']:7d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', type=Path, help='JSON instance (e.g. ../legacy/instances/small.json)')
    parser.add_argument('--weights', type=float, nargs=4, default=[1, 1, 100, 100],
                        metavar=('C', 'W', 'O', 'D'), help='as draw_circuits.py (default: 1 1 100 100)')
    parser.add_argument('--variant', choices=['x', 'grover'], default='x')
    args = parser.parse_args()
    inst, _ = load_json(args.input)
    programs = RedispatchPrograms(inst, [float(w) for w in args.weights], args.variant)
    draw_all(programs)
    print_resources(programs)


if __name__ == '__main__':
    main()
