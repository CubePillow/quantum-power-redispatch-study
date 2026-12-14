"""Figures for all IF-QAOA findings and the paper comparison.

Reads only result files that are already in docs/results/ and writes PNGs:

    docs/results/paper_compare/figures/   paper protocol (X / GM / IF / Prog, raw and log)
    docs/results/if_qaoa/figures/         our own experiments (B1-B5, P2, G1/G2, W1, R1, E1)

Missing inputs are skipped with a note, so the script can run on partial results.

    python plot_results.py            # all figures
    python plot_results.py --paper    # only the paper comparison
    python plot_results.py --ifqaoa   # only the IF-QAOA figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PC = ROOT / 'docs' / 'results' / 'paper_compare'
IF = ROOT / 'docs' / 'results' / 'if_qaoa'

# same methods and colours as examples/benchmarks/paper_compare.ipynb
METHODS = ['X mixer + penalty', 'GM-QAOA', 'IF-QAOA', 'Prog-QAOA (X)', 'Prog-QAOA (Grover)',
           'GM-QAOA (log)', 'IF-QAOA (log)']
COLORS = {'X mixer + penalty': 'tab:grey', 'GM-QAOA': 'tab:orange', 'IF-QAOA': 'tab:blue',
          'Prog-QAOA (X)': 'tab:green', 'Prog-QAOA (Grover)': 'tab:purple',
          'GM-QAOA (log)': 'tab:red', 'IF-QAOA (log)': 'tab:cyan'}
CASES = ['Cost priority', 'Overload priority', 'Switching priority']


N_COLORS = {12: '#1b9e77', 18: '#d95f02', 20: '#7570b3'}  # problem size -> colour (scatter plots)


def scatter_by_N(ax, x, y, N, better_above, better_label, logscale):
    """paired scatter with one colour per N, the diagonal and the 'better' half shaded, plus a legend"""
    for n in sorted(N.unique()):
        sel = (N == n).values
        ax.scatter(x[sel], y[sel], s=16, color=N_COLORS.get(n, 'k'), label=f'N = {n} ({sel.sum()} inst.)',
                   edgecolor='white', linewidth=.3, zorder=3)
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    lim = [lo / 2, hi * 2] if logscale else [0, max(hi * 1.05, 1e-3)]
    ax.plot(lim, lim, 'k--', lw=1, label='equal (diagonal)')
    edge = [lim[1], lim[1]] if better_above else [lim[0], lim[0]]
    ax.fill_between(lim, lim, edge, color='tab:green', alpha=.08, label=better_label)
    ax.set(xlim=lim, ylim=lim)
    if logscale:
        ax.set(xscale='log', yscale='log')
    ax.legend(fontsize=7, loc='upper left' if not better_above else 'lower right')
    ax.grid(alpha=.3, which='both')


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote', path.relative_to(ROOT))


# ----------------------------------------------------------------------------------------
# paper comparison
# ----------------------------------------------------------------------------------------
def load_paper():
    files = [f for f in sorted(PC.glob('paper_results*.csv')) if f.stat().st_size > 0]
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(['instance', 'method', 'p'], keep='last')
    return df


def sizes_of(df):
    return sorted(df['size'].unique(), key=lambda s: (df[df['size'] == s].N.iloc[0], s))


def paper_figures(df, out):
    methods = [m for m in METHODS if m in set(df.method)]
    print(df.groupby(['size', 'method']).instance.nunique().unstack().to_string())

    # Fig. 4: RAAR and P* over p (median, 25-75 % band)
    sizes = sizes_of(df)
    fig, axes = plt.subplots(2, len(sizes), figsize=(3.8 * len(sizes), 6.5), sharex=True, squeeze=False)
    for j, size in enumerate(sizes):
        for i, key in enumerate(['RAAR', 'P_opt']):
            ax = axes[i, j]
            for m in methods:
                g = df[(df['size'] == size) & (df.method == m)].groupby('p')[key]
                if g.ngroups == 0:
                    continue
                n = df[(df['size'] == size) & (df.method == m)].instance.nunique()
                ax.plot(g.median().index, g.median(), marker='o', ms=3, color=COLORS[m],
                        label=f'{m} ({n})')
                ax.fill_between(g.median().index, g.quantile(.25), g.quantile(.75),
                                color=COLORS[m], alpha=.15)
            N = df[df['size'] == size].N.iloc[0]
            ax.set(xscale='log', ylim=(0, 1.02), title=f'{size} (N={N})' if i == 0 else None,
                   xlabel='p' if i == 1 else None, ylabel=('RAAR' if i == 0 else 'P*') if j == 0 else None)
            ps = sorted(df.p.unique())
            ax.set_xticks(ps)
            ax.set_xticklabels(ps)
            ax.grid(alpha=.3)
        axes[0, j].legend(fontsize=6, title='method (instances)', title_fontsize=6)
    fig.suptitle('RAAR and P* over depth p (median, band = 25-75 %)')
    fig.tight_layout()
    save(fig, out / 'fig4_raar_popt_vs_p.png')

    # TTS* = min over p per instance and method
    best = df.loc[df.groupby(['instance', 'method']).TTS.idxmin()]
    summary = best.groupby(['N', 'method']).agg(
        TTS_median=('TTS', 'median'), q25=('TTS', lambda s: s.quantile(.25)),
        q75=('TTS', lambda s: s.quantile(.75)), instances=('TTS', 'size'))
    summary.to_csv(out / 'tts_summary.csv')

    # Fig. 5b: median TTS* over N with exponential fit
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for m in methods:
        if m not in summary.index.get_level_values('method'):
            continue
        s = summary.xs(m, level='method')
        lab = m
        if len(s) > 1:
            slope, icpt = np.polyfit(s.index, np.log10(s.TTS_median), 1)
            xs = np.linspace(s.index.min(), s.index.max(), 50)
            ax.plot(xs, 10 ** (icpt + slope * xs), '--', lw=1, color=COLORS[m])
            lab = f'{m}: {10 ** slope:.2f}$^N$'
        ax.errorbar(s.index, s.TTS_median, yerr=[s.TTS_median - s.q25, s.q75 - s.TTS_median],
                    marker='s', capsize=4, color=COLORS[m], lw=2, label=lab)
    ax.set(yscale='log', xlabel='problem size N (qubits)', ylabel='TTS* [CNOT x shots]',
           title='median TTS* (bars = 25-75 %), fit TTS* ~ a b$^N$')
    ax.grid(alpha=.3, which='both')
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1))
    save(fig, out / 'fig5b_tts_vs_N.png')

    # Fig. 5c: TTS* per instance against the X mixer baseline
    piv = best.pivot(index='instance', columns='method', values='TTS')
    base = 'X mixer + penalty'
    if base in piv:
        others = [m for m in methods if m != base]
        ncol = 3
        nrow = int(np.ceil(len(others) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 4 * nrow), squeeze=False)
        Nmap = best.drop_duplicates('instance').set_index('instance').N
        for ax, m in zip(axes.flat, others):
            ok = piv[[m, base]].dropna()
            if ok.empty:
                ax.set_axis_off()
                continue
            scatter_by_N(ax, ok[m].values, ok[base].values, Nmap.loc[ok.index], better_above=True,
                         better_label=f'{m} faster', logscale=True)
            ax.set(xlabel=f'TTS* {m}', ylabel=f'TTS* {base}',
                   title=f'{m}: faster on {(ok[m] < ok[base]).mean():.0%} of {len(ok)}')
            ax.title.set_fontsize(9)
        for ax in list(axes.flat)[len(others):]:
            ax.set_axis_off()
        fig.suptitle('TTS* per instance vs X mixer (above the diagonal = method needs fewer CNOT x shots)')
        fig.tight_layout()
        save(fig, out / 'fig5c_tts_scatter.png')

    # log vs raw, paired per instance: P* at the largest p and TTS*
    pairs = [('GM-QAOA', 'GM-QAOA (log)'), ('IF-QAOA', 'IF-QAOA (log)')]
    pairs = [pr for pr in pairs if set(pr) <= set(df.method)]
    if pairs:
        pmax = df.p.max()
        top = df[df.p == pmax].pivot(index='instance', columns='method', values='P_opt')
        Nmap = df.drop_duplicates('instance').set_index('instance').N
        fig, axes = plt.subplots(2, len(pairs), figsize=(4.6 * len(pairs), 8.4), squeeze=False)
        for j, (raw, lg) in enumerate(pairs):
            for i, (tab, lab, logscale) in enumerate([(top, f'P* at p={pmax}', False),
                                                      (piv, 'TTS*', True)]):
                ax = axes[i, j]
                ok = tab[[raw, lg]].dropna()
                better = (ok[lg] < ok[raw]) if logscale else (ok[lg] > ok[raw])
                ratio = (ok[lg] / ok[raw]).median()
                scatter_by_N(ax, ok[raw].values, ok[lg].values, Nmap.loc[ok.index], better_above=not logscale,
                             better_label='log better', logscale=logscale)
                ax.set(xlabel=f'{lab} {raw}', ylabel=f'{lab} {lg}',
                       title=f'log better on {better.mean():.0%} of {len(ok)}, median ratio {ratio:.2f}')
                ax.title.set_fontsize(9)
        fig.suptitle('log transform vs raw cost, paired per instance\n(top: P* higher is better, bottom: TTS* lower is better)')
        fig.tight_layout()
        save(fig, out / 'fig_log_vs_raw.png')

    # circuit cost: CNOTs of state preparation and of one layer per method and size
    res = df.groupby(['N', 'method'])[['L_init', 'L_layer']].median().reset_index()
    Ns = sorted(res.N.unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    w = .8 / len(methods)
    for ax, key, title in [(axes[0], 'L_init', 'state preparation'), (axes[1], 'L_layer', 'one QAOA layer')]:
        for i, m in enumerate(methods):
            r = res[res.method == m].set_index('N').reindex(Ns)
            ax.bar(np.arange(len(Ns)) + (i - (len(methods) - 1) / 2) * w, r[key].where(r[key] > 0),
                   w, color=COLORS[m], label=m)
        ax.set(yscale='log', xticks=range(len(Ns)), xticklabels=[f'N={n}' for n in Ns],
               title=f'CNOT count, {title} (median)')
        ax.grid(alpha=.3, axis='y', which='both')
    axes[0].set_ylabel('CNOT')
    axes[1].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1))
    save(fig, out / 'fig_cnot_resources.png')

    depth_figure(df, methods, out)
    tts_depth_figure(df, methods, out)
    all_variants_figures(df, methods, out)
    random_comparison_figure(df, [m for m in methods if '(log)' not in m], out)


PB = ROOT / 'docs' / 'results' / 'prog_qaoa_branch'
PROG_SERIES = [  # (key, label, colour, linestyle, marker)
    ('prog_x_seq', 'Prog-QAOA X (prog-qaoa branch, GPU scan)', 'tab:green', '--', 'v'),
    ('prog_x_par', 'Prog-QAOA X parallel (prog-qaoa branch, GPU scan)', 'darkgreen', ':', 'v'),
    ('prog_g_seq', 'Prog-QAOA Grover (prog-qaoa branch)', 'tab:purple', '--', '^'),
    ('prog_g_par', 'Prog-QAOA Grover parallel (prog-qaoa branch)', 'indigo', ':', '^'),
    ('rand_plus', 'random guessing |+> (p = 0)', 'black', '-.', 'x'),
    ('rand_feas', 'random feasible schedule U_feas (p = 0)', 'dimgrey', '-.', '+'),
]


def tts_depth_table(df):
    """TTS* with L(p) = circuit DEPTH (as in the IF-QAOA paper and the prog-qaoa branch):
    our methods: depth of circuit_depth.py x shots of paper_compare.py, min over p;
    prog-qaoa branch: its own TTS (depth-based) on its own instances. One row per instance and series."""
    rows = []
    path = PC / 'circuit_depth.csv'
    if path.exists() and path.stat().st_size:
        dep = pd.read_csv(path).groupby(['size', 'method'])[['D_init', 'D_layer']].median()
        t = df.join(dep, on=['size', 'method']).dropna(subset=['D_layer'])
        t = t.assign(TTSd=(t.D_init + t.p * t.D_layer) * t.shots)
        b = t.loc[t.groupby(['instance', 'method']).TTSd.idxmin()]
        rows += [dict(series=m, N=n, instance=i, TTS=v, p=p, D=di + p * dl, Dl=dl) for m, n, i, v, p, di, dl in
                 zip(b.method, b.N, b.instance, b.TTSd, b.p, b.D_init, b.D_layer)]
    cpu, gpu = PB / 'prog_qaoa_parallel_tts_parallel.jsonl', PB / 'prog_qaoa_parallel_gpu_scan.jsonl'
    if cpu.exists() and gpu.exists():
        c, g = pd.read_json(cpu, lines=True), pd.read_json(gpu, lines=True)
        for d in (c, g):
            d['N'] = d['n'] * d['k'] * d['T']
        def best(d, col, key):
            dcol = col.replace('TTS', 'depth')
            d1 = d[d.p == 1].set_index('source')[dcol]
            dl = d[d.p == 2].set_index('source')[dcol] - d1  # depth of one layer
            q = d[d.p >= 1]
            q = q.loc[q.groupby('source')[col].idxmin()]
            return [dict(series=key, N=n, instance=s, TTS=v, p=p, D=dd, Dl=dl.get(s, np.nan))
                    for n, s, v, p, dd in zip(q.N, q.source, q[col], q.p, q[dcol])]
        gx = g[g.variant == 'x']
        rows += best(gx, 'TTS_sequential', 'prog_x_seq') + best(gx, 'TTS_slice', 'prog_x_par')
        cg = c[c.variant == 'grover']
        rows += best(cg, 'TTS_sequential', 'prog_g_seq') + best(cg, 'TTS_slice', 'prog_g_par')
        for d, key, var in ((g, 'rand_plus', 'x'), (c, 'rand_feas', 'grover')):
            q = d[(d.p == 0) & (d.variant == var)]
            rows += [dict(series=key, N=n, instance=s, TTS=v, p=0, D=dd, Dl=np.nan)
                     for n, s, v, dd in zip(q.N, q.source, q.TTS_sequential, q.depth_sequential)]
    return pd.DataFrame(rows)


def tts_depth_figure(df, methods, out, labels=None, fname='fig_tts_depth_vs_N.png'):
    """Two panels: (a) team comparison on the team instances (N = 12-20) with the random baselines,
    (b) prog-qaoa branch scan up to N = 36 with the team's Prog-QAOA runs for comparison."""
    L = dict(title_a='(a) team comparison: team instances, paper protocol',
             title_b='(b) prog-qaoa branch: own instances, up to 36 qubits',
             x='problem size N (one-hot qubits n·k·T)', y='TTS* [circuit depth x shots]',
             suptitle='TTS* with L = circuit depth (median, bars 25-75 %)', series={})
    L.update(labels or {})
    tab = tts_depth_table(df)
    if tab.empty:
        return None
    med = tab.groupby(['series', 'N']).TTS.agg(['median', lambda s: s.quantile(.25), lambda s: s.quantile(.75), 'size'])
    med.columns = ['median', 'q25', 'q75', 'n']
    style = {m: (m, COLORS[m], '-', 's') for m in methods}
    style.update({k: (lab, c, ls, mk) for k, lab, c, ls, mk in PROG_SERIES})
    style['rand_plus'] = ('random bit string, binary encoding (p = 0)',) + style['rand_plus'][1:]
    for k, v in L['series'].items():
        if k in style:
            style[k] = (v,) + style[k][1:]
    have = set(med.index.get_level_values(0))
    panels = [([m for m in methods] + ['rand_plus', 'rand_feas'], L['title_a'], (11, 21)),
              (['Prog-QAOA (X)', 'Prog-QAOA (Grover)', 'prog_x_seq', 'prog_x_par', 'prog_g_seq', 'prog_g_par',
                'rand_plus', 'rand_feas'], L['title_b'], None)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.25]))
    for ax, (keys, title, xlim) in zip(axes, panels):
        keys = [k for k in keys if k in have]
        for i, key in enumerate(keys):
            lab, col, ls, mk = style[key]
            sd = med.xs(key, level='series')
            if xlim:
                sd = sd[(sd.index >= xlim[0]) & (sd.index <= xlim[1])]
            x = sd.index.values + (i - len(keys) / 2) * (0.08 if xlim else 0.1)
            ax.errorbar(x, sd['median'], yerr=[sd['median'] - sd.q25, sd.q75 - sd['median']], color=col, ls=ls,
                        marker=mk, ms=6, lw=1.6, capsize=2, mfc=col if key in methods else 'white', label=lab)
        ax.set(yscale='log', xlabel=L['x'])
        if xlim:
            ax.set_xticks([12, 18, 20])
            ax.set_xlim(*xlim)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=.3, which='both')
        ax.legend(fontsize=7, loc='upper left')
    axes[0].set_ylabel(L['y'])
    fig.suptitle(L['suptitle'], fontsize=11)
    fig.tight_layout()
    save(fig, out / fname)
    med.round(0).to_csv(out / fname.replace('.png', '.csv'))
    return med


LANG = {
    'en': dict(x='problem size N (one-hot qubits n·k·T)', tts='TTS* [circuit depth x shots]',
               layer='depth of one QAOA layer', total='total circuit depth at p* (TTS-optimal p)',
               pstar='p* (TTS-optimal number of layers, median)',
               t_all='TTS* of all variants, L = circuit depth (median, bars 25-75 %)',
               t_pan='TTS* per variant (colour) against all other variants (grey) and random guessing (black/grey dash-dot)',
               t_dep='circuit depth of all variants (median, bars 25-75 %)',
               team='team instances (N = 12-20)', branch='prog-qaoa branch instances',
               rand_plus='random bit string, binary encoding (p = 0)', rand_feas='random feasible schedule U_feas (p = 0)',
               ren={}),
    'de': dict(x='Problemgröße N (Qubits, One-Hot)', tts='TTS*  [Schaltkreistiefe × Shots]',
               layer='Tiefe einer QAOA-Schicht', total='Gesamttiefe bei p* (TTS-optimale Schichtzahl)',
               pstar='p* (TTS-optimale Schichtzahl, Median)',
               t_all='', t_pan='', t_dep='', team='Team-Instanzen (N = 12–20)', branch='Instanzen des prog-qaoa-Branches',
               rand_plus='Zufälliger Bitstring (p = 0)', rand_feas='Zufälliger gültiger Fahrplan (p = 0)',
               ren={'X mixer + penalty': 'X-Mixer + Strafterm', 'Prog-QAOA (X)': 'Prog-QAOA X (Team)',
                    'Prog-QAOA (Grover)': 'Prog-QAOA Grover (Team)',
                    'prog_x_seq': 'Prog-QAOA X (Branch)', 'prog_x_par': 'Prog-QAOA X parallel (Branch)',
                    'prog_g_seq': 'Prog-QAOA Grover (Branch)', 'prog_g_par': 'Prog-QAOA Grover parallel (Branch)'}),
}


def _styles(methods, L):
    st = {m: (L['ren'].get(m, m), COLORS[m], '-', 's') for m in methods}
    for k, lab, c, ls, mk in PROG_SERIES:
        st[k] = (L['ren'].get(k, lab.replace('prog-qaoa branch, GPU scan', 'branch').replace('prog-qaoa branch', 'branch')), c, ls, mk)
    st['rand_plus'] = (L['rand_plus'],) + st['rand_plus'][1:]
    st['rand_feas'] = (L['rand_feas'],) + st['rand_feas'][1:]
    return st


def _line(ax, med, key, st, i, k, col=None, **kw):
    lab, c, ls, mk = st[key]
    s = med.xs(key, level='series').dropna(subset=['m'])
    x = s.index.values + (i - k / 2) * 0.09
    ax.errorbar(x, s.m, yerr=[s.m - s.a, s.b - s.m], color=col or c, ls=ls, marker=mk, ms=kw.pop('ms', 6),
                lw=kw.pop('lw', 1.6), capsize=2, mfc=kw.pop('mfc', col or c), label=kw.pop('label', lab), **kw)


def _med(tab, col):
    m = tab.groupby(['series', 'N'])[col].agg(['median', lambda v: v.quantile(.25), lambda v: v.quantile(.75)])
    m.columns = ['m', 'a', 'b']
    return m


def all_variants_figures(df, methods, out, lang='en', dpi=None):
    """All variants on one axis (team methods + prog-qaoa branch + random), as one plot, as small multiples,
    and the circuit depth (per layer, total at p*) of every variant."""
    L = LANG[lang]
    tab = tts_depth_table(df)
    if tab.empty or 'D' not in tab:
        return
    st = _styles(methods, L)
    prog = [k for k, *_ in PROG_SERIES if not k.startswith('rand')]
    keys = [k for k in methods + prog if k in set(tab.series)]
    rnd = [k for k in ('rand_plus', 'rand_feas') if k in set(tab.series)]
    med = _med(tab, 'TTS')
    sfx = '' if lang == 'en' else '_de'
    kw = dict(dpi=dpi) if dpi else {}

    # (1) one plot, everything
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, key in enumerate(keys + rnd):
        _line(ax, med, key, st, i, len(keys + rnd), mfc=None if key in methods else 'white', lw=2.2 if key in rnd else 1.6)
    ax.set(yscale='log', xlabel=L['x'], ylabel=L['tts'])
    ax.grid(alpha=.3, which='both')
    ax.legend(fontsize=9, loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)
    if L['t_all']:
        ax.set_title(L['t_all'], fontsize=11)
    fig.tight_layout()
    fig.savefig(out / f'fig_tts_all{sfx}.png', **kw) if kw else save(fig, out / f'fig_tts_all{sfx}.png')
    plt.close(fig)

    # (2) small multiples: one panel per variant
    nc = 4
    nr = int(np.ceil(len(keys) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 2.9 * nr), sharex=True, sharey=True, squeeze=False)
    for ax, key in zip(axes.flat, keys):
        for other in keys:
            if other != key:
                s = med.xs(other, level='series')
                ax.plot(s.index, s.m, color='0.8', lw=1, zorder=1)
        for j, r in enumerate(rnd):
            s = med.xs(r, level='series')
            ax.plot(s.index, s.m, color=st[r][1], ls='-.', lw=1.4, zorder=2)
        _line(ax, med, key, st, 0, 0, ms=5, lw=2.2, zorder=3)
        ax.set_title(st[key][0], fontsize=10, color=st[key][1] if st[key][1] not in ('black',) else 'k')
        ax.set_yscale('log')
        ax.grid(alpha=.3, which='major')
    for ax in axes.flat[len(keys):]:
        ax.axis('off')
    for ax in axes[:, 0]:
        ax.set_ylabel(L['tts'], fontsize=9)
    for ax in axes[-1, :]:
        ax.set_xlabel(L['x'], fontsize=9)
        ax.tick_params(labelbottom=True)
    from matplotlib.lines import Line2D
    hand = [Line2D([], [], color=st[r][1], ls='-.', lw=1.4, label=st[r][0]) for r in rnd] + \
           [Line2D([], [], color='0.8', lw=1, label='andere Varianten' if lang == 'de' else 'other variants')]
    (axes.flat[len(keys)] if len(keys) < nr * nc else axes.flat[-1]).legend(handles=hand, loc='center', fontsize=10, frameon=False)
    if L['t_pan']:
        fig.suptitle(L['t_pan'], fontsize=11)
    fig.tight_layout()
    fig.savefig(out / f'fig_tts_panels{sfx}.png', **kw) if kw else save(fig, out / f'fig_tts_panels{sfx}.png')
    plt.close(fig)

    # (3) depth: per layer and total at p*
    dl, dt = _med(tab, 'Dl'), _med(tab, 'D')
    ps = _med(tab, 'p')
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), gridspec_kw=dict(width_ratios=[1, 1, .8]))
    for i, key in enumerate(keys):
        mfc = None if key in methods else 'white'
        _line(axes[0], dl, key, st, i, len(keys), mfc=mfc)
        _line(axes[1], dt, key, st, i, len(keys), mfc=mfc)
        lab, c, ls, mk = st[key]
        q = ps.xs(key, level='series')
        axes[2].plot(q.index.values + (i - len(keys) / 2) * 0.09, q.m, color=c, ls=ls, marker=mk, ms=6, lw=1.4,
                     mfc=mfc or c, label=lab)
    for ax, lab in zip(axes, (L['layer'], L['total'], L['pstar'])):
        ax.set(xlabel=L['x'], title=lab)
        ax.grid(alpha=.3, which='both')
    for ax in axes[:2]:
        ax.set_yscale('log')
        ax.set_ylabel(L['layer'] if ax is axes[0] else L['total'].split(' (')[0])
    axes[2].set(ylim=(0, 17), yticks=[1, 2, 4, 6, 8, 12, 16], ylabel='p*')
    axes[2].legend(fontsize=8.5, loc='upper left', bbox_to_anchor=(1.02, 1), frameon=False)
    if L['t_dep']:
        fig.suptitle(L['t_dep'], fontsize=11)
    fig.tight_layout()
    fig.savefig(out / f'fig_depth_all{sfx}.png', **kw) if kw else save(fig, out / f'fig_depth_all{sfx}.png')
    plt.close(fig)
    pd.concat({'TTS': med, 'D_layer': dl, 'D_total': dt, 'p_star': ps}, axis=1).round(1).to_csv(out / f'fig_all_variants{sfx}.csv')


def random_comparison_figure(df, methods, out, lang='en', dpi=None, fname=None, legend='right'):
    """Random guessing vs QAOA under two cost measures: TTS* = depth x shots (left) and shots alone (right).
    Shots = TTS* / total depth at the TTS-optimal p; random bit string has depth 1."""
    L = LANG[lang]
    tab = tts_depth_table(df)
    if tab.empty or 'D' not in tab:
        return
    tab = tab.assign(shots=tab.TTS / tab.D)
    st = _styles(methods, L)
    prog = [k for k, *_ in PROG_SERIES if not k.startswith('rand')]
    keys = [k for k in methods + prog + ['rand_plus', 'rand_feas'] if k in set(tab.series)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharex=True)
    for ax, col, ylab in zip(axes, ('TTS', 'shots'), (L['tts'], 'Messungen (Shots) bis 99 %' if lang == 'de' else 'shots to 99 %')):
        med = _med(tab, col)
        for i, key in enumerate(keys):
            _line(ax, med, key, st, i, len(keys), mfc=None if key in methods else 'white',
                  lw=2.4 if key.startswith('rand') else 1.6)
        ax.set(yscale='log', xlabel=L['x'], ylabel=ylab)
        ax.grid(alpha=.3, which='both')
    if lang == 'de':
        axes[0].set_title('Aufwand = Tiefe × Shots', fontsize=12)
        axes[1].set_title('Aufwand = nur Shots (Tiefe nicht gezählt)', fontsize=12)
    else:
        axes[0].set_title('cost = depth x shots (TTS*)', fontsize=11)
        axes[1].set_title('cost = shots only (depth not counted)', fontsize=11)
    if legend == 'below':
        h, lab = axes[1].get_legend_handles_labels()
        fig.set_size_inches(11, 5.8)
        fig.legend(h, lab, loc='lower center', ncol=3, fontsize=10, frameon=False)
        fig.tight_layout(rect=(0, 0.21, 1, 1))
    else:
        axes[1].legend(fontsize=9, loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
    fname = fname or f"fig_random_vs_qaoa{'' if lang == 'en' else '_de'}.png"
    if dpi:
        fig.savefig(out / fname, dpi=dpi)
        plt.close(fig)
    else:
        save(fig, out / fname)
    _med(tab, 'shots').round(1).to_csv(out / fname.replace('.png', '_shots.csv'))


def depth_figure(df, methods, out):
    """Circuit depth (benchmarks/circuit_depth.py): per layer, and of the whole circuit at p*."""
    path = PC / 'circuit_depth.csv'
    if not path.exists() or path.stat().st_size == 0:
        print('skip depth figure (run benchmarks/circuit_depth.py first)')
        return
    dep = pd.read_csv(path).groupby(['N', 'method'])[['D_init', 'D_layer']].median()
    best = df.loc[df.groupby(['instance', 'method']).TTS.idxmin()]
    best = best.join(dep, on=['N', 'method'])
    best['D_total'] = best.D_init + best.p * best.D_layer
    tot = best.groupby(['N', 'method']).D_total.agg(['median', lambda s: s.quantile(.25), lambda s: s.quantile(.75)])
    tot.columns = ['median', 'q25', 'q75']
    Ns = sorted(df.N.unique())
    ms = [m for m in methods if m in set(dep.index.get_level_values('method'))]
    w = .8 / len(ms)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for i, m in enumerate(ms):
        x = np.arange(len(Ns)) + (i - (len(ms) - 1) / 2) * w
        r = dep.xs(m, level='method').reindex(Ns)
        axes[0].bar(x, r.D_layer, w, color=COLORS[m], label=m)
        t = tot.xs(m, level='method').reindex(Ns) if m in tot.index.get_level_values('method') else None
        if t is not None:
            axes[1].bar(x, t['median'], w, color=COLORS[m], label=m,
                        yerr=[t['median'] - t.q25, t.q75 - t['median']], capsize=2, error_kw=dict(lw=.8))
    axes[0].set(title='depth of one QAOA layer (cost + mixer)', ylabel='circuit depth (CNOT + 1q gates)')
    axes[1].set(title='depth of the whole circuit at p* (start + p* layers, median, bars 25-75 %)')
    for ax in axes:
        ax.set(yscale='log', xticks=range(len(Ns)), xticklabels=[f'N={n}' for n in Ns])
        ax.grid(alpha=.3, axis='y', which='both')
        ax.title.set_fontsize(10)
    axes[1].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1))
    fig.suptitle('circuit depth after decomposition into CNOT + single-qubit gates (ASAP, no reordering, all-to-all)', fontsize=10)
    fig.tight_layout()
    save(fig, out / 'fig_depth.png')
    s = best.groupby(['N', 'method']).agg(p_star=('p', 'median'), D_total=('D_total', 'median'))
    dep.join(s).round(0).to_csv(out / 'depth_summary.csv')


# ----------------------------------------------------------------------------------------
# IF-QAOA experiments
# ----------------------------------------------------------------------------------------
VARIANTS = [  # (norm, objective, label, colour)
    ('none', 'energy', 'raw', 'tab:blue'),
    ('rank', 'energy', 'rank', 'tab:green'),
    ('log0', 'energy', 'log0', 'tab:cyan'),
    ('logmin', 'energy', 'logmin (oracle F_min)', 'tab:purple'),
    ('none', 'cvar0.1', 'CVaR 0.1', 'tab:red'),
]


def batch_figure(out):
    f2, f3 = IF / 'B1-B5_g2k3T2_summary.csv', IF / 'B2_simbench_g2k3T3_summary.csv'
    if not f2.exists():
        print('skip B1-B5 (missing summary)')
        return
    t2 = pd.read_csv(f2)
    t3 = pd.read_csv(f3) if f3.exists() else None
    if t3 is not None and 'objective' not in t3:
        t3['objective'] = 'energy'
    rows = [('P_optimum', 'P(optimum)'), ('P_feasible', 'P(feasible)')]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.8), squeeze=False)
    for j, case in enumerate(CASES):
        for i, (key, lab) in enumerate(rows):
            ax = axes[i, j]
            for norm, obj, name, col in VARIANTS:
                s = t2[(t2.case == case) & (t2.norm == norm) & (t2.objective == obj)].sort_values('p')
                if s.empty:
                    continue
                ax.plot(s.p, s[f'{key}_median'], marker='o', ms=3, color=col, label=name)
                if key == 'P_optimum':
                    ax.fill_between(s.p, s.P_optimum_q25, s.P_optimum_q75, color=col, alpha=.12)
            ax.set(title=f'T=2 (12 qubits), {case}' if i == 0 else None,
                   xlabel='p' if i == 1 else None, ylabel=lab if j == 0 else None)
            ax.title.set_fontsize(9)
            ax.grid(alpha=.3)
    if t3 is not None:
        for i, (key, lab) in enumerate(rows):
            ax = axes[i, 3]
            for norm, obj, name, col in VARIANTS:
                for case, ls in zip(CASES, ['-', '--', ':']):
                    s = t3[(t3.case == case) & (t3.norm == norm) & (t3.objective == obj)].sort_values('p')
                    if s.empty:
                        continue
                    ax.plot(s.p, s[f'{key}_median'], ls, marker='o', ms=3, color=col,
                            label=f'{name}, {case.split()[0]}')
            ax.set(title='T=3 (18 qubits), raw vs rank' if i == 0 else None, xlabel='p' if i == 1 else None)
            ax.title.set_fontsize(9)
            ax.grid(alpha=.3)
        axes[0, 3].legend(fontsize=6)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle('B1-B5: 30 SimBench instances, median (band = 25-75 % for P(optimum))')
    fig.tight_layout()
    save(fig, out / 'B_popt_pfeas_vs_p.png')

    # paired gain vs raw at p=5 (from the per-instance JSONL files)
    files = {'rank': 'B1_simbench_g2k3T2.jsonl', 'log0': 'B4_log0_g2k3T2.jsonl',
             'logmin': 'B5_logmin_g2k3T2.jsonl', 'CVaR 0.1': 'B3_cvar_g2k3T2.jsonl'}
    recs = []
    for fn in set(files.values()):
        p = IF / fn
        if not p.exists():
            continue
        for line in p.open():
            r = json.loads(line)
            res = r['results'][-1]
            obj = r.get('config', {}).get('objective', 'energy') if isinstance(r.get('config'), dict) else 'energy'
            if 'cvar' in res:
                obj = 'cvar'
            recs.append(dict(inst=r['instance_file'], case=r['name'], norm=r.get('norm', 'none'),
                             obj=obj, P=res['P_optimum']))
    if not recs:
        return
    d = pd.DataFrame(recs).drop_duplicates(['inst', 'case', 'norm', 'obj'])
    raw = d[(d.norm == 'none') & (d.obj == 'energy')].set_index(['inst', 'case']).P
    fig, ax = plt.subplots(figsize=(7, 4))
    data, labels = [], []
    for lab, norm, obj in [('rank', 'rank', 'energy'), ('log0', 'log0', 'energy'),
                           ('logmin', 'logmin', 'energy'), ('CVaR 0.1', 'none', 'cvar')]:
        v = d[(d.norm == norm) & (d.obj == obj)].set_index(['inst', 'case']).P
        g = (v / raw).dropna()
        if g.empty:
            continue
        data.append(g.values)
        labels.append(f'{lab}\nmedian x{g.median():.2f}\nbetter {(g > 1).sum()}/{len(g)}')
    ax.boxplot(data, showfliers=True)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=8)
    ax.axhline(1, color='k', lw=1, ls='--')
    ax.set(yscale='log', ylabel='P(optimum) / P(optimum) raw  (p=5)',
           title='paired gain per instance and case vs raw cost (T=2, 30 instances x 3 cases)')
    ax.title.set_fontsize(9)
    ax.grid(alpha=.3, axis='y', which='both')
    save(fig, out / 'B_paired_gain_vs_raw.png')


def small_figure(out):
    runs = [('E1_small_onehot.json', 'raw'), ('E1r_small_onehot_rank.json', 'rank'),
            ('E1l_small_onehot_log0.json', 'log0'), ('E1m_small_onehot_logmin.json', 'logmin'),
            ('E1c_small_onehot_cvar.json', 'CVaR 0.1')]
    vals = {}
    for fn, lab in runs:
        p = IF / fn
        if p.exists():
            d = json.load(p.open())
            vals[lab] = {c['name']: c['results'][-1]['P_optimum'] for c in d['cases']}
    if not vals:
        return
    cases = list(next(iter(vals.values())))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    w = .8 / len(vals)
    cols = dict(zip(['raw', 'rank', 'log0', 'logmin', 'CVaR 0.1'],
                    ['tab:blue', 'tab:green', 'tab:cyan', 'tab:purple', 'tab:red']))
    for i, (lab, v) in enumerate(vals.items()):
        x = np.arange(len(cases)) + (i - (len(vals) - 1) / 2) * w
        ax.bar(x, [v.get(c, np.nan) for c in cases], w, color=cols[lab], label=lab)
    ax.set(xticks=range(len(cases)), xticklabels=cases, ylabel='P(optimum) at p=5',
           title='E1: small instance (12 qubits), cost transforms')
    ax.legend(fontsize=8)
    ax.grid(alpha=.3, axis='y')
    save(fig, out / 'E1_small_transforms.png')


def pennylane_figure(out):
    runs = [('P2_small_pennylane_trotter1.json', 'Trotter r=1'), ('P2_small_pennylane_trotter4.json', 'Trotter r=4')]
    runs = [(IF / f, l) for f, l in runs if (IF / f).exists()]
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (path, lab), ls in zip(runs, ['-', '--']):
        d = json.load(path.open())
        for case, col in zip(d['cases'], ['tab:blue', 'tab:orange', 'tab:green']):
            r = pd.DataFrame(case['results'])
            axes[0].plot(r.p, r.energy, ls, marker='o', ms=3, color=col, label=f"{case['name']}, {lab}")
            axes[1].plot(r.p, r.P_optimum, ls, marker='o', ms=3, color=col, label=f"{case['name']}, {lab}")
    axes[0].set(xlabel='p', ylabel='<H>', title='P2 (PennyLane): energy is about the same in all cases ...')
    axes[1].set(xlabel='p', ylabel='P(optimum)', yscale='log', title='... but P(optimum) differs by orders of magnitude')
    for ax in axes:
        ax.grid(alpha=.3, which='both')
        ax.title.set_fontsize(9)
    axes[1].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1))
    save(fig, out / 'P2_energy_vs_popt.png')


def gatecount_figure(out):
    runs = [('G1_small_gatecount.json', 'small (12 qubits)'), ('G2_simbench7_gatecount.json', 'SimBench seed 7 (30 qubits)')]
    runs = [(IF / f, l) for f, l in runs if (IF / f).exists()]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (path, lab), col in zip(runs, ['tab:blue', 'tab:red']):
        d = json.load(path.open())
        rb = d['cases'][0]['resources_by_p']
        ps = sorted(int(k) for k in rb)
        cn = [rb[str(p)]['decomposed']['gate_types'].get('CNOT', 0) for p in ps]
        ax.plot(ps, cn, marker='o', color=col, label=lab)
        for p, c in zip(ps, cn):
            ax.annotate(f'{c:,}', (p, c), textcoords='offset points', xytext=(4, 4), fontsize=7)
    ax.set(yscale='log', xlabel='p', ylabel='CNOT (decomposed circuit)',
           title='G1/G2: CNOT count of the IF-QAOA circuit (Trotter r=1)')
    ax.grid(alpha=.3, which='both')
    ax.legend(fontsize=8)
    save(fig, out / 'G_cnot_vs_p.png')


def weights_figure(out):
    p = IF / 'W1_weights_simbench_g2k3T2.json'
    if not p.exists():
        return
    d = json.load(p.open())
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for case, col in zip(d['cases'], ['tab:blue', 'tab:orange', 'tab:green']):
        g = pd.DataFrame([dict(a_O=x['a_O'], a_D=x['a_D'], train=x['train']['P_optimum_median'],
                               test=x['test']['P_optimum_median']) for x in case['grid']])
        g = g[g.a_O == 1.0].sort_values('a_D')
        ax.plot(g.a_D, g.test, marker='o', color=col, label=f"{case['case']} (test)")
        ax.plot(g.a_D, g.train, ':', color=col, alpha=.7)
        s = case['summary']
        ax.axhline(s['rank_transform_P_optimum_median']['test'], color=col, ls='--', lw=1)
    ax.set(xscale='log', xlabel='scale a_D of the switching weight', ylabel='median P(optimum), p=3',
           title='W1: weight tuning (solid = test, dotted = train, dashed = rank transform)')
    ax.title.set_fontsize(9)
    ax.grid(alpha=.3, which='both')
    ax.legend(fontsize=7)
    save(fig, out / 'W1_weights.png')


def runtime_figure(out):
    p = IF / 'R1_runtime.json'
    if not p.exists():
        return
    r = pd.DataFrame(json.load(p.open())['rows']).sort_values('qubits')
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for key, lab, col in [('brute_force_s', 'brute force (all schedules)', 'black'),
                          ('numpy_eval_s', 'numpy subspace sim (1 eval)', 'tab:blue'),
                          ('lightning.qubit_eval_s', 'PennyLane lightning.qubit (1 eval)', 'tab:orange'),
                          ('default.qubit_eval_s', 'PennyLane default.qubit (1 eval)', 'tab:red')]:
        if key in r:
            s = r.dropna(subset=[key]).groupby('qubits')[key].median()
            ax.plot(s.index, s.values, marker='o', color=col, label=lab)
    ax.set(yscale='log', xlabel='qubits', ylabel='seconds',
           title='R1: runtime of one circuit evaluation (p=3)')
    ax.grid(alpha=.3, which='both')
    ax.legend(fontsize=7)
    save(fig, out / 'R1_runtime.png')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--paper', action='store_true', help='only the paper comparison')
    ap.add_argument('--ifqaoa', action='store_true', help='only the IF-QAOA figures')
    a = ap.parse_args()
    both = not (a.paper or a.ifqaoa)
    if a.paper or both:
        df = load_paper()
        if df is None:
            print('skip paper comparison (no CSV)')
        else:
            paper_figures(df, PC / 'figures')
    if a.ifqaoa or both:
        out = IF / 'figures'
        for f in (batch_figure, small_figure, pennylane_figure, gatecount_figure, weights_figure, runtime_figure):
            f(out)


if __name__ == '__main__':
    main()
