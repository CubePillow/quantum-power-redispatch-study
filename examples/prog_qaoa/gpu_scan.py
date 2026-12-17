"""TTS scan of variant x on a GPU node that may not carry CPU load.

tts_scan.py --backend cuaoa computes the cost diagonal, the feasibility mask
and the exact objective on the node's CPU (2^N_data entries, minutes at 24
qubits). This script splits the work:

  prepare  (local machine, CPU) per instance: diagonal f/scale of all basis
           states, indices of the feasible states and their exact objective,
           written to <data>/<family>_seed_<seed>.npz (+ base record);
  run      (GPU node) loads the .npz, optimizes every depth in --p with
           CUAOA (L-BFGS, adjoint gradients, warm start as tts_scan.py) and
           appends one JSON line per (instance, p) as tts_scan.py writes it,
           with depth and TTS left empty. Only file I/O and a few vector sums
           (P_opt, P_feasible, ratio) run on the CPU. --shard i/m takes every
           m-th instance (for Slurm array jobs on several GPU nodes).

  merge    (local) joins the JSON lines of all shards into one file for the
           repo, fills node / GPU / Slurm job of rows that lack them from the
           Slurm logs and the preparation time from the prepare logs, and
           writes a metadata file (code commit, settings, GPUs, Slurm jobs
           from sacct, package versions, GPU and CPU time per family).

Every row of run carries host, GPU, Slurm job, start time, seconds of its
depth (seconds_p) and of the whole instance (seconds); every row carries the
local preparation time (prepare_seconds, prepare_host).

Afterwards, locally: tts_scan.py --recount --out <scan> fills depth L(p) and
TTS, prog_qaoa_parallel/tts_parallel.py --scan <scan> the parallel depths.
Only variant x: CUAOA has no Grover mixer.

Usage (from examples/prog_qaoa/):
  python gpu_scan.py prepare --instances instances/n3_k3_T4 --data gpu_data
  python gpu_scan.py run --data gpu_data --p 1 2 3 4 5 --starts 5 --out gpu_scan.jsonl
  python gpu_scan.py merge --results <folder of shards, logs, sacct_*.txt, env_*.txt> --data gpu_data
  python tts_scan.py --recount --out ../../docs/results/prog_qaoa/gpu_scan.jsonl
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))

from prog_qaoa import optimize  # noqa: E402

WEIGHTS = [1.0, 0.0, 100.0, 100.0]
RESULTS = ROOT / 'docs' / 'results' / 'prog_qaoa'
GPU_QUERY = 'name,memory.total,compute_cap,driver_version'


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def cpu_model():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def parse_gpu(line):
    """'name, memory MiB, compute_cap, driver' of nvidia-smi --format=csv."""
    parts = [s.strip() for s in line.split(',')]
    if len(parts) < 2:
        return {'name': parts[0]} if parts and parts[0] else None
    gpu = {'name': parts[0], 'memory_mib': int(re.sub(r'\D', '', parts[1]) or 0)}
    if len(parts) >= 4:
        gpu.update(compute_cap=parts[2], driver=parts[3])
    return gpu


def node_info():
    """Host, GPU (nvidia-smi) and Slurm job of this process."""
    info = {'host': socket.gethostname().split('.')[0], 'gpu': None, 'slurm_job': None}
    try:
        out = subprocess.run(['nvidia-smi', f'--query-gpu={GPU_QUERY}',
                              '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=30).stdout
        info['gpu'] = parse_gpu(out.splitlines()[0]) if out.strip() else None
    except (OSError, subprocess.SubprocessError):
        pass
    job, task = os.environ.get('SLURM_ARRAY_JOB_ID'), os.environ.get('SLURM_ARRAY_TASK_ID')
    info['slurm_job'] = f'{job}_{task}' if job and task else os.environ.get('SLURM_JOB_ID')
    return info


def prepare(paths, data, weights):
    from encoding import Layout, exact_objective
    from programs import RedispatchPrograms
    from redispatch_instance import RedispatchInstance
    from tts_scan import describe, source_of
    data.mkdir(parents=True, exist_ok=True)
    for path in paths:
        n, k, T, seed = describe(path)
        family = f'n{n}_k{k}_T{T}'
        target = data / f'{family}_seed_{seed:03d}.npz'
        if target.exists():
            continue
        t0 = time.time()
        inst = RedispatchInstance(**json.loads(Path(path).read_text(encoding='utf-8-sig'))['instance'])
        layout = Layout(inst.T, inst.n, inst.k)
        programs = RedispatchPrograms(inst, weights, 'x')
        diagonal = programs.phase(layout.all_registers()) / programs.scale
        feasible, objective, _ = exact_objective(inst, layout, weights)
        idx = np.flatnonzero(feasible)
        best = objective[idx].min()
        n_opt = int(np.sum(objective[idx] <= best + 1e-9 * max(1.0, abs(best))))
        base = {'size': f'{n}x{T}', 'family': family, 'n': n, 'k': k, 'T': T, 'seed': seed,
                'source': source_of(path), 'N_data': layout.n_data, 'N_onehot': n * k * T,
                'n_schedules': k ** (n * T), 'variant': 'x', 'weights': list(weights),
                'n_feasible': int(len(idx)), 'n_opt': n_opt, 'backend': 'cuaoa',
                'prepare_seconds': round(time.time() - t0, 1),
                'prepare_host': socket.gethostname().split('.')[0], 'prepare_cpu': cpu_model()}
        np.savez(target, diagonal=diagonal.astype(np.float64),
                 feasible=idx.astype(np.int64), objective=objective[idx].astype(np.float64),
                 base=json.dumps(base))
        print(f'  {target.name}: {layout.n_data} qubits, {len(idx)} feasible, '
              f'{time.time() - t0:.1f} s', flush=True)


def metrics(psi, feasible, objective):
    """P_opt, P_feasible and ratio as prog_qaoa.metrics, from the feasible
    indices only (no full-length mask)."""
    probs = np.abs(psi) ** 2
    probs /= probs.sum()
    pf = probs[feasible]
    best, worst = objective.min(), objective.max()
    tol = 1e-9 * max(1.0, abs(best))
    p_feas = float(pf.sum())
    p_opt = float(pf[objective <= best + tol].sum())
    cond = float((pf * objective).sum() / p_feas) if p_feas > 0 else np.nan
    ratio = (worst - cond) / (worst - best) if worst > best else 1.0
    return {'P_opt': p_opt, 'P_feasible': p_feas, 'approx_ratio': ratio}


def run_instance(npz, ps, starts, maxiter, device, info=None, warm=None, with_p0=True):
    """warm: optimized angles of a smaller depth (e.g. p = 5 of an earlier
    run) for the first depth in ps; with_p0: also write the p = 0 row."""
    from cuaoa_backend import CuaoaSimulator
    with np.load(npz) as d:
        diagonal, feasible, objective = d['diagonal'], d['feasible'], d['objective']
        base = json.loads(str(d['base']))
    info = info or {}
    base.update(host=info.get('host'), gpu=(info.get('gpu') or {}).get('name'),
                slurm_job=info.get('slurm_job'), started=now(),
                starts=starts, maxiter=maxiter, optimizer='L-BFGS (CUAOA, adjoint gradients)')
    t0 = time.time()
    sim = CuaoaSimulator(SimpleNamespace(variant='x'), device=device, diagonal=diagonal)
    try:
        uniform = np.full(len(diagonal), 2 ** (-sim.N / 2), complex)
        records = [{**base, 'p': 0, **metrics(uniform, feasible, objective),
                    'depth': None, 'TTS': None, 'evaluations': 0,
                    'seconds_p': round(time.time() - t0, 2)}] if with_p0 else []
        if warm is not None:
            base['warm_start_p'] = len(warm) // 2
        for p in ps:
            tp = time.time()
            params, _, evals = optimize(sim, p, starts, maxiter, 0, warm)
            warm = params
            records.append({**base, 'p': p, **metrics(sim.state(params), feasible, objective),
                            'depth': None, 'TTS': None, 'evaluations': evals,
                            'params': params.tolist(), 'seconds_p': round(time.time() - tp, 2)})
    finally:
        sim.close()
    for r in records:
        r['seconds'] = round(time.time() - t0, 1)
    return records


def read_rows(paths):
    rows = []
    for path in paths:
        if Path(path).exists():
            rows += [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines()]
    return rows


def run(data, ps, starts, maxiter, device, out, shard, warm_from=()):
    """Resumable per (instance, p). warm_from: JSON lines of earlier runs;
    depths found there count as done, and the angles of the largest depth
    below the first missing one warm-start it: --p 1 ... 10 with the p 1-5
    results continues from p = 5."""
    def size(npz):                         # largest first, so shards get equal shares
        with np.load(npz) as d:
            return -json.loads(str(d['base']))['N_data'], npz.name
    files = sorted(data.glob('*.npz'), key=size)
    i, m = shard
    files = files[i::m]
    done = {(r['source'], tuple(r['weights']), r['p']) for r in read_rows([out])}
    earlier = defaultdict(dict)
    for r in read_rows(warm_from):
        earlier[(r['source'], tuple(r['weights']))][r['p']] = r.get('params')
    out.parent.mkdir(parents=True, exist_ok=True)
    info = node_info()
    print(f"{len(files)} instances (shard {i}/{m}), p {ps}, {starts} starts, "
          f"{info['host']} {info['gpu']} job {info['slurm_job']}", flush=True)
    for npz in files:
        with np.load(npz) as d:
            base = json.loads(str(d['base']))
        key = (base['source'], tuple(base['weights']))
        todo = [p for p in ps if key + (p,) not in done and p not in earlier[key]]
        if not todo:
            continue
        below = {p: v for p, v in earlier[key].items() if v is not None and p < todo[0]}
        warm = np.array(below[max(below)]) if below else None
        records = run_instance(npz, todo, starts, maxiter, device, info, warm=warm,
                               with_p0=key + (0,) not in done and not earlier[key])
        with out.open('a', encoding='utf-8') as stream:
            for r in records:
                stream.write(json.dumps(r) + '\n')
        line = ' '.join(f"{r['P_opt']:.4f}" for r in records)
        print(f"  {npz.stem}: P_opt(p) {line}  {records[-1]['seconds']} s", flush=True)


# ---------------------------------------------------------------------------
# merge (local): shards + logs + sacct + environment -> repo files
# ---------------------------------------------------------------------------
ENV_PACKAGES = ('python', 'cuda-version', 'cuda-nvcc', 'cuda-cudart-dev', 'custatevec',
                'liblbfgs', 'gxx_linux-64', 'rust', 'maturin', 'numpy', 'scipy',
                'pennylane', 'pycuaoa')


def read_slurm_logs(folder):
    """{instance stem: [(host, gpu dict, slurm job), ...]} from prog-gpu-<job>_<task>.out,
    one entry per run that finished the instance (in log order)."""
    found = {}
    for log in sorted(Path(folder).glob('*.out')):
        m = re.search(r'(\d+)_(\d+)\.out$', log.name)
        lines = [s for s in log.read_text(errors='replace').splitlines() if 'TMPDIR' not in s]
        if not m or len(lines) < 2:
            continue
        host, gpu = lines[0].split('.')[0].strip(), parse_gpu(lines[1])
        for line in lines[2:]:
            hit = re.match(r'\s+(\S+): P_opt\(p\)', line)
            if hit:
                found.setdefault(hit.group(1), []).append((host, gpu, f'{m.group(1)}_{m.group(2)}'))
    return found


def read_prepare_logs(folder):
    """{instance stem: seconds} from the output of prepare (prep_*.log)."""
    found = {}
    for log in Path(folder).glob('prep_*.log'):
        for line in log.read_text(errors='replace').splitlines():
            hit = re.match(r'\s+(\S+)\.npz: .*, ([\d.]+) s$', line)
            if hit:
                found[hit.group(1)] = float(hit.group(2))
    return found


def read_sacct(folder):
    """Rows of sacct -P -o JobID,JobName,Partition,State,Start,End,Elapsed,NodeList,AllocCPUS."""
    keys = ('job', 'name', 'partition', 'state', 'start', 'end', 'elapsed', 'node', 'cpus')
    rows = []
    for path in sorted(Path(folder).glob('sacct_*.txt')):
        for line in path.read_text().splitlines():
            parts = line.split('|')
            if len(parts) == len(keys) and '.' not in parts[0]:
                rows.append(dict(zip(keys, parts)))
    return rows


def read_environment(folder):
    """Selected package versions of env_*.txt (conda list + KEY=value lines)."""
    env = {}
    for path in sorted(Path(folder).glob('env_*.txt')):
        for line in path.read_text().splitlines():
            if '=' in line and not line.startswith('#') and ' ' not in line.split('=')[0]:
                key, value = line.split('=', 1)
                env[key] = value
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[0] in ENV_PACKAGES:
                env[parts[0]] = parts[1]
    return env


def seconds(text):
    """Slurm elapsed [D-]HH:MM:SS -> seconds."""
    days, _, rest = text.rpartition('-')
    h, m, s = (int(v) for v in rest.split(':'))
    return (int(days) if days else 0) * 86400 + h * 3600 + m * 60 + s


def git_state():
    def git(*args):
        return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = git('status', '--porcelain', '--', 'examples/prog_qaoa', 'external/cuaoa')
    return {'commit': git('rev-parse', 'HEAD'), 'branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
            'uncommitted_changes': bool(dirty)}


def instance_seconds(rows):
    """GPU seconds of one instance: every run (Slurm job) writes its total
    into 'seconds' of each of its rows; runs that continue at larger p add up."""
    runs = {}
    for r in rows:
        run = r.get('slurm_job') or r.get('started')
        runs[run] = max(runs.get(run, 0.0), r.get('seconds') or 0.0)
    return sum(runs.values())


def merge(results, logs, data, out, meta_path):
    rows = {}
    for path in sorted(Path(results).glob('gpu_scan_*.jsonl')):
        for line in path.read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            rows[(r['source'], tuple(r['weights']), r['p'])] = r
    by_log, by_prep = read_slurm_logs(logs), read_prepare_logs(data) if data else {}
    settings = {}
    for r in rows.values():         # older runs wrote starts/maxiter only for p > 0
        if r.get('starts') is not None:
            settings[(r['source'], tuple(r['weights']))] = {'starts': r['starts'], 'maxiter': r['maxiter']}
    for r in rows.values():
        for key, value in settings.get((r['source'], tuple(r['weights'])), {}).items():
            r.setdefault(key, value)
    gpus, local = {}, {'host': socket.gethostname().split('.')[0], 'cpu': cpu_model()}
    # rows of runs that record their job themselves (after 246612) must not lend
    # it to older rows of the same instance: those take a log of another job
    explicit = {r['slurm_job'] for r in rows.values() if r.get('slurm_job')}
    for host, gpu, _ in (x for runs in by_log.values() for x in runs):
        if gpu:
            gpus.setdefault(host, gpu)
    for r in rows.values():
        stem = f"{r['family']}_seed_{r['seed']:03d}"
        runs = by_log.get(stem, [])
        if runs and not r.get('slurm_job'):
            older = [x for x in runs if x[2] not in explicit]
            runs = older or runs
        for host, gpu, job in runs[:1]:
            r.setdefault('host', host)
            r.setdefault('slurm_job', job)
            r.setdefault('gpu', gpu['name'] if gpu else None)
        if 'prepare_seconds' not in r and stem in by_prep:
            r.update(prepare_seconds=by_prep[stem], prepare_host=local['host'],
                     prepare_cpu=local['cpu'])
        r.setdefault('optimizer', 'L-BFGS (CUAOA, adjoint gradients)')
    ordered = sorted(rows.values(), key=lambda r: (r['N_data'], r['family'], r['seed'], r['p']))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', encoding='utf-8') as stream:
        for r in ordered:
            stream.write(json.dumps(r) + '\n')

    instances = {}
    for r in ordered:
        instances.setdefault((r['family'], r['seed']), []).append(r)
    families = defaultdict(list)
    for (family, _), rs in instances.items():
        families[family].append(rs)
    per_family = {}
    for family, groups in sorted(families.items(), key=lambda kv: (kv[1][0][0]['N_data'], kv[0])):
        gpu_s = [instance_seconds(g) for g in groups]
        prep_s = [g[0]['prepare_seconds'] for g in groups if g[0].get('prepare_seconds') is not None]
        per_p = defaultdict(list)
        for g in groups:
            for r in g:
                if r.get('seconds_p') is not None:
                    per_p[r['p']].append(r['seconds_p'])
        per_family[family] = {
            'N_data': groups[0][0]['N_data'], 'instances': len(groups),
            'seeds': sorted(g[0]['seed'] for g in groups),
            'gpu_seconds_mean': round(float(np.mean(gpu_s)), 1),
            'gpu_seconds_max': round(float(np.max(gpu_s)), 1),
            'gpu_seconds_per_p_mean': {p: round(float(np.mean(v)), 2) for p, v in sorted(per_p.items())},
            'prepare_seconds_mean': round(float(np.mean(prep_s)), 1) if prep_s else None}
    jobs = read_sacct(results)
    first = ordered[0] if ordered else {}
    meta = {
        'created': now(),
        'description': 'Prog-QAOA variant x on GPUs (CUAOA fork, external/cuaoa): P(opt), '
                       'P(feasible) and approximation ratio per instance and depth p. Depth L(p) '
                       'and TTS from tts_scan.py --recount (sequential circuit); parallel '
                       'circuits: prog_qaoa_parallel/tts_parallel.py --scan on this file.',
        'files': {'rows': str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out)},
        'code': {**git_state(), 'script': 'examples/prog_qaoa/gpu_scan.py'},
        'settings': {'variant': 'x', 'p': sorted({r['p'] for r in ordered if r['p'] > 0}),
                     'starts': first.get('starts'), 'maxiter': first.get('maxiter'),
                     'start_points': 'linear ramp + (starts-1) random + warm start (INTERP) '
                                     'from the previous depth (prog_qaoa.start_points)',
                     'optimizer': first.get('optimizer'), 'weights': first.get('weights')},
        'counts': {'instances': len(instances), 'rows': len(ordered)},
        'gpu_run': {'cluster': 'LMU CIP pool, Slurm', 'gpus': gpus, 'slurm_jobs': jobs,
                    'environment': read_environment(results),
                    'gpu_seconds_total': round(sum(instance_seconds(g) for g in instances.values()), 1),
                    'wall_seconds_total': sum(seconds(j['elapsed']) for j in jobs) if jobs else None},
        'prepare': {'where': 'local CPU (gpu_scan.py prepare)',
                    'hosts': sorted({r.get('prepare_host') for r in ordered if r.get('prepare_host')}),
                    'cpus': sorted({r.get('prepare_cpu') for r in ordered if r.get('prepare_cpu')}),
                    'seconds_total': round(sum(g[0].get('prepare_seconds') or 0
                                               for g in instances.values()), 1)},
        'per_family': per_family,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'{len(ordered)} rows of {len(instances)} instances -> {out}\nmetadata -> {meta_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    pre = sub.add_parser('prepare', help='diagonal + exact objective per instance (CPU)')
    pre.add_argument('--instances', nargs='+', type=Path, required=True,
                     help='JSON instance files or folders of seed_*.json')
    pre.add_argument('--data', type=Path, default=HERE / 'gpu_data')
    pre.add_argument('--weights', type=float, nargs=4, default=WEIGHTS, metavar=('C', 'W', 'O', 'D'))
    gpu = sub.add_parser('run', help='optimize on the GPU (CUAOA)')
    gpu.add_argument('--data', type=Path, default=HERE / 'gpu_data')
    gpu.add_argument('--p', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    gpu.add_argument('--starts', type=int, default=5,
                     help='optimizer starts per depth, plus one warm start (default: 5)')
    gpu.add_argument('--maxiter', type=int, default=300, help='L-BFGS iterations per start')
    gpu.add_argument('--device', type=int, default=0)
    gpu.add_argument('--shard', default='0/1', help='i/m: every m-th instance from i (default: 0/1)')
    gpu.add_argument('--out', type=Path, required=True, help='JSON lines')
    gpu.add_argument('--warm-from', type=Path, nargs='*', default=[],
                     help='JSON lines of earlier runs: continue from their largest depth below --p')
    mrg = sub.add_parser('merge', help='join shards, add metadata, recount L(p) and TTS (local)')
    mrg.add_argument('--results', type=Path, required=True,
                     help='folder with gpu_scan_*.jsonl, sacct_*.txt, env_*.txt')
    mrg.add_argument('--logs', type=Path, help='folder with the Slurm logs (default: --results)')
    mrg.add_argument('--data', type=Path, help='folder with the prepare logs prep_*.log')
    mrg.add_argument('--out', type=Path, default=RESULTS / 'gpu_scan.jsonl')
    mrg.add_argument('--meta', type=Path, default=RESULTS / 'gpu_scan_meta.json')
    mrg.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) // 2),
                     help='processes for the depth recount (default: half the CPU cores)')
    args = parser.parse_args()
    if args.cmd == 'prepare':
        from tts_scan import instance_files
        prepare(instance_files(args.instances), args.data, [float(w) for w in args.weights])
    elif args.cmd == 'merge':
        from tts_scan import recount
        merge(args.results, args.logs or args.results, args.data, args.out, args.meta)
        recount(args.out, args.jobs)
        rows = [json.loads(s) for s in args.out.read_text(encoding='utf-8').splitlines()]
        with args.out.open('w', encoding='utf-8') as stream:
            for r in rows:
                if r.get('depth_previous') is None:
                    r.pop('depth_previous', None)     # no earlier count to keep
                stream.write(json.dumps(r) + '\n')
    else:
        shard = tuple(int(v) for v in args.shard.split('/'))
        run(args.data, args.p, args.starts, args.maxiter, args.device, args.out, shard,
            args.warm_from)


if __name__ == '__main__':
    main()
