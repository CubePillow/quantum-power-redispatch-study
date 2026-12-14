"""Draw the Prog-QAOA circuits and trace one basis state through them.

Writes PNG diagrams (qml.draw_mpl) of every building block and of one
full QAOA layer per variant to docs/figures/prog_qaoa/, and with --trace
a Markdown table (trace.md) that follows one schedule z through the
overload and demand programs: register contents after every step, the
phase that is applied, and a statevector check that the circuit really
produces these register contents.

Usage (from examples/prog_qaoa/):
  python draw_circuits.py ../legacy/instances/small.json --trace
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pennylane as qml

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from circuits import (FLAG, Block, acc_wires, all_wires, cost_fn,  # noqa: E402
                      demand_fn, domain_fn, eq_flag, overload_fn, ramp_fn,
                      square_phase, switch_fn, time_slice_wires, weighted_sum)
from mixers import (feasible_prep, path_amplitudes, qaoa_circuit,  # noqa: E402
                    x_mixer, zero_phase)
from encoding import Layout, load_json  # noqa: E402
from programs import RedispatchPrograms, wrap  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'docs' / 'figures' / 'prog_qaoa'


def save(name, qfunc, wires, *args, max_length=None):
    """Draw qfunc(*args) on wires (only used wires, no measurements)."""
    def circuit():
        qfunc(*args)
    fig, _ = qml.draw_mpl(circuit, wire_order=wires, style='pennylane',
                          decimals=None, max_length=max_length)()
    path = OUT / f'{name}.png'
    fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print('wrote', path.relative_to(ROOT))


def draw_all(inst, weights):
    px = RedispatchPrograms(inst, weights, 'x')
    pg = RedispatchPrograms(inst, weights, 'grover')
    lay = px.layout
    wires = all_wires(px)
    acc = acc_wires(px.acc_bits)
    reg00 = lay.reg_wires(lay.reg(0, 0))

    # one full layer, programs as boxes
    save('01_layer_x', lambda: qaoa_circuit(px, [0.5], [0.3]), wires)
    save('02_layer_grover', lambda: qaoa_circuit(pg, [0.5], [0.3]), wires)
    # building blocks
    save('03_eq_flag', lambda: eq_flag(reg00, 2, FLAG), reg00 + [FLAG])
    save('04_cost_C', cost_fn(px), wires, 0.5)
    save('05_switch_W', switch_fn(pg), wires, 0.5)  # Grover: adjacent pairs only
    save('05b_switch_W_x', switch_fn(px), wires, 0.5)  # X: all pairs i != j
    fps = px.overload[(0, 0)]
    save('06_weighted_sum_O_t0_l0',
         lambda: weighted_sum(fps, time_slice_wires(lay, 0), acc[-fps.m:], FLAG),
         wires)
    save('07_overload_O_t0_l0', overload_fn(px, 0, 0), wires, 0.5)
    save('08_demand_D_t0', demand_fn(px, 0), wires, 0.5)
    m_d = px.demand[0].m
    save('09_square_phase', lambda: square_phase(0.5, acc[-m_d:]), acc[-m_d:])
    save('10_ramp', ramp_fn(px), wires, 0.5)
    save('11_domain', domain_fn(px), wires, 0.5)
    save('12_x_mixer', lambda: x_mixer(0.3, lay), lay.data_wires)
    save('13_grover_init', lambda: feasible_prep(lay), lay.data_wires)

    def grover_boxed():
        U = Block(0.0, wires=lay.data_wires, fn=lambda _p: feasible_prep(lay),
                  text='U_feas')
        qml.QueuingManager.remove(U)
        qml.adjoint(U)
        zero_phase(0.3, lay.data_wires)
        Block(0.0, wires=lay.data_wires, fn=lambda _p: feasible_prep(lay),
              text='U_feas')
    save('14_grover_mixer', grover_boxed, lay.data_wires)


# ---------------------------------------------------------------------------
# Trace of one basis state
# ---------------------------------------------------------------------------
def bits_str(value, m):
    return ''.join(str(b) for b in Layout.bits(int(value) & ((1 << m) - 1), m))


def circuit_register(programs, fps, t, states):
    """Statevector: prepare z, run the compute part, read acc."""
    lay = programs.layout
    wires = all_wires(programs)
    acc = acc_wires(programs.acc_bits)[-fps.m:]
    regs = time_slice_wires(lay, t)
    data_bits = [b for v in states for b in Layout.bits(v, lay.b)]
    dev = qml.device('default.qubit', wires=wires)

    @qml.qnode(dev)
    def circuit():
        qml.BasisState(np.array(data_bits), wires=lay.data_wires)
        weighted_sum(fps, regs, acc, FLAG)
        return qml.probs(wires=acc + [FLAG])
    probs = circuit()
    idx = int(np.argmax(probs))
    assert probs[idx] > 1 - 1e-9, 'register is not a basis state'
    return wrap(idx >> 1, fps.m), idx & 1     # value, flag


def trace_sum(programs, fps, t, states, label, contrib_name):
    inst, lay = programs.inst, programs.layout
    zt = [states[lay.reg(t, a)] for a in range(inst.n)]
    rows = [f'| step | added (units of delta = {fps.delta:g}) | acc (int) | '
            f'acc bits (sign first) | real value |',
            '|---|---|---|---|---|']
    acc = fps.offset
    rows.append(f'| start: offset = -target | {fps.offset} | {wrap(acc, fps.m)} | '
                f'`{bits_str(acc, fps.m)}` | {wrap(acc, fps.m) * fps.delta:g} |')
    for a in range(inst.n):
        term = fps.terms[a][zt[a]]
        acc += term
        rows.append(f'| flag <- [z_{t},{a} = {zt[a]}]; add {contrib_name}[{a}][{zt[a]}] | '
                    f'{term} | {wrap(acc, fps.m)} | `{bits_str(acc, fps.m)}` | '
                    f'{wrap(acc, fps.m) * fps.delta:g} |')
    value, flag = circuit_register(programs, fps, t, states)
    ok = value == wrap(acc, fps.m) and flag == 0
    return rows, int(wrap(acc, fps.m)), ok, label


def trace(inst, weights, states):
    pr = RedispatchPrograms(inst, weights, 'x')
    lay = pr.layout
    out = [f'# Trace of z = {tuple(states)} (generated by draw_circuits.py --trace)', '',
           f'Weights (C, W, O, D) = {list(weights)}, registers in (t, a) order, '
           f'b = {lay.b} qubits per register, accumulator {pr.acc_bits} bits + flag.', '']
    for t in range(inst.T):
        for l in range(inst.L):
            fps = pr.overload[(t, l)]
            rows, acc, ok, _ = trace_sum(pr, fps, t, states, '', 'S*p')
            L = sum(inst.sensitivity[l][a] * inst.outputs[a][states[lay.reg(t, a)]]
                    for a in range(inst.n))
            out += [f'## Overload program O, t = {t}, line {l}: '
                    f'L = {L:g}, M = {inst.limits[l][t]:g}, m = {fps.m} bits', ''] + rows
            over = acc >= 0
            out += ['', f'Sign bit = {int(not over)} -> acc {">=" if over else "<"} 0 -> '
                    f"{'overload: phase exp(-i gamma mu_O)' if over else 'no overload: no phase'}"
                    f' (exact: L >= M is {L >= inst.limits[l][t]}). '
                    f"Statevector check of the register: {'OK' if ok else 'MISMATCH'}.", '']
    for t in range(inst.T):
        fps = pr.demand[t]
        rows, acc, ok, _ = trace_sum(pr, fps, t, states, '', 'p')
        P = sum(inst.outputs[a][states[lay.reg(t, a)]] for a in range(inst.n))
        out += [f'## Demand program D, t = {t}: P = {P:g}, tau = {inst.demand[t]:g}, '
                f'm = {fps.m} bits', ''] + rows
        out += ['', f'Phase exp(-i gamma lambda_D (acc*delta)^2) with (acc*delta)^2 = '
                f'{(acc * fps.delta) ** 2:g} (exact (P - tau)^2 = {(P - inst.demand[t]) ** 2:g}). '
                f"Statevector check of the register: {'OK' if ok else 'MISMATCH'}.", '']
    first, cond, N = path_amplitudes(inst.k, inst.T, lay.b)
    out += ['## Grover initial state: path counts', '',
            '| t | ' + ' | '.join(f'N_t({i})' for i in range(inst.k)) + ' |',
            '|---|' + '---|' * inst.k]
    for t in range(inst.T):
        out.append(f'| {t} | ' + ' | '.join(str(v) for v in N[t]) + ' |')
    out += ['', f'Feasible paths per generator: {int(N[0].sum())}; schedules: '
            f'{int(N[0].sum()) ** inst.n}. Amplitudes of register t=0: '
            + ', '.join(f'{v:.4f}' for v in first[:inst.k]) + '.', '']
    for (t, i), v in cond.items():
        out.append(f'- t={t}, previous value {i}: amplitudes '
                   + ', '.join(f'{x:.4f}' for x in v[:inst.k]))
    return '\n'.join(out) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', type=Path, help='JSON instance (e.g. ../legacy/instances/small.json)')
    parser.add_argument('--weights', type=float, nargs=4, default=[1, 1, 100, 100],
                        metavar=('C', 'W', 'O', 'D'), help='objective weights (default: 1 1 100 100)')
    parser.add_argument('--trace', action='store_true', help='write trace.md for one schedule')
    parser.add_argument('--state', type=int, nargs='+', default=[2, 1, 1, 2],
                        help='schedule for --trace in (t, a) order (default: 2 1 1 2)')
    parser.add_argument('--no-figures', action='store_true', help='only the trace')
    args = parser.parse_args()
    inst, _ = load_json(args.input)
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.no_figures:
        draw_all(inst, args.weights)
    if args.trace:
        text = trace(inst, args.weights, args.state)
        (OUT / 'trace.md').write_text(text, encoding='utf-8')
        print(text)


if __name__ == '__main__':
    main()
