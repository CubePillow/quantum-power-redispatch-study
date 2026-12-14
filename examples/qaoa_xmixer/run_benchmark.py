#!/usr/bin/env python3
"""Benchmark the X-mixer QAOA baseline on a small set of instances.

Milestone-2 deliverable ("Basis-Implementierung, Benchmark-Daten"): runs the
X-mixer QAOA baseline (penalty-based cost, adjoint-gradient + L-BFGS-B
optimizer, see adjoint_gradient.py) on every instance in instances/, at
several depths p, and records the result of every run in one JSON-lines
file plus a summary table. This only needs qaoa_xmixer_standalone.py and
adjoint_gradient.py; it does not depend on the group's repository QUBO code
or on SimBench, so it runs standalone.

Usage:
  python run_benchmark.py                          # all instances, default p/starts
  python run_benchmark.py --instances instances/three_generators.json
  python run_benchmark.py --p 1 2 3 --starts 5 --maxiter 200
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np

import qaoa_xmixer_standalone as q
from adjoint_gradient import run_qaoa_adjoint


def load_named_instance(path):
    with open(path, encoding="utf-8-sig") as f:
        raw = json.load(f)
    data = raw.get("instance", raw)
    inst = {k: data[k] for k in q.DEFAULT_INSTANCE}
    cases = raw.get("weights", {"Default": [1, 0, 0, 100]})
    name = Path(path).stem
    return name, inst, cases


def exact_front(tab, cases):
    """Exact optimum per weight case, and the non-dominated (C, W, O) points
    among the demand-exact (D=0) feasible schedules, by brute force."""
    f = tab["feasible"]
    optima = {}
    for case_name, w in cases.items():
        _, objective = q.build_cost(tab, w)
        s = int(np.argmin(np.where(f, objective, np.inf)))
        optima[case_name] = dict(weights=w, schedule=q.describe(s, tab),
                                 C=float(tab["C"][s]), W=float(tab["W"][s]),
                                 O=float(tab["O_exact"][s]), D=float(tab["D"][s]))
    d_exact = f & (tab["D"] == 0)
    points = np.stack([tab["C"][d_exact], tab["W"][d_exact], tab["O_exact"][d_exact]], axis=1)
    dominated = np.zeros(len(points), dtype=bool)
    for i in range(len(points)):
        dominated[i] = np.any(np.all(points <= points[i], axis=1)
                              & np.any(points < points[i], axis=1))
    pareto = points[~dominated]
    return optima, [tuple(float(v) for v in row) for row in pareto]


def run_one(tab, cost, objective, p, args):
    N = tab["N"]
    f = tab["feasible"]
    scale = cost.std() if cost.std() > 0 else 1.0
    c = (cost - cost.mean()) / scale
    t0 = time.time()
    params, energy, restarts = run_qaoa_adjoint(c, N, p, n_starts=args.starts,
                                                maxiter=args.maxiter, seed=args.seed)
    psi = q.qaoa_state(params, c, N)
    m = q.metrics(psi, tab, objective)
    row = dict(p=p, seconds=round(time.time() - t0, 2), restart_std=float(np.std(restarts)),
               **m)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", nargs="+",
                    default=sorted(glob.glob(str(Path(__file__).parent / "instances" / "*.json"))))
    ap.add_argument("--p", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--starts", type=int, default=5)
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weight-case", default=None,
                    help="run only this named weight case (default: all cases in the file)")
    ap.add_argument("--log", default="results_benchmark.jsonl")
    args = ap.parse_args()

    Path(args.log).write_text("")  # start a fresh log for this run
    print(f"{'instance':<18} {'N':>3} {'feasible':>9} {'case':<16} {'p':>3} "
          f"{'feasible%':>10} {'P(opt)':>8} {'ratio':>7} {'sec':>6}")

    for path in args.instances:
        name, inst, cases = load_named_instance(path)
        tab = q.build_tables(inst)
        optima, pareto = exact_front(tab, cases)

        for case_name, case_info in optima.items():
            if args.weight_case and case_name != args.weight_case:
                continue
            cost, objective = q.build_cost(tab, case_info["weights"])
            for p in args.p:
                row = run_one(tab, cost, objective, p, args)
                record = dict(instance=name, N=tab["N"],
                             n_feasible_total=int(tab["feasible"].sum()),
                             weight_case=case_name, weights=case_info["weights"],
                             exact_optimum=case_info, pareto_front_CWO=pareto, **row)
                with open(args.log, "a") as fh:
                    fh.write(json.dumps(record) + "\n")
                print(f"{name:<18} {tab['N']:3d} {tab['feasible'].sum():9d} "
                      f"{case_name:<16} {p:3d} {row['feas_prob']:10.3%} "
                      f"{row['p_opt']:8.3f} {row['approx_ratio']:7.3f} {row['seconds']:6.1f}")

    print(f"\nFull results (including schedules, Pareto fronts, optimizer "
          f"parameters) saved to {args.log}")


if __name__ == "__main__":
    main()
