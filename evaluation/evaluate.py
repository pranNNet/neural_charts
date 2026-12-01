'''
Evaluation of the three localfield arms on the rising bubble (PLAN.md step 5). Run from neural-chart-2d-localfield/:

    python -m evaluation.evaluate                          # val, test_id, test_ood; every arm with a checkpoint
    python -m evaluation.evaluate --splits test_ood --stride 2 --max_cases 5     # cheaper
    python -m evaluation.evaluate --skip rollout law       # only the one-step metrics

Three parts, all on every cell:

1. One step (teacher forced, every --stride-th pair n -> n+1 of each case), split before / after breakup (by n+1):
     L1, L1_band, L1_away   normalized L1 (each variable / its training std, mean of the 4), as in training; band =
                            the VOF band at n+1 (class -1), away = the rest
     L1_rho .. L1_p         plain L1 per variable, SI
     alpha                  L1 of the arm's own gas fraction (the blend weights) against alpha; baseline: from rho
     alpha_rho              the same with alpha from rho for every arm (the like-for-like comparison)
     misclass               advected zones at n+1 against the classes (class >= 0); baseline: nan
     misclass_rho           (alpha from rho >= 0.5) against the classes, every arm
2. Rollout from t = 0 on the model's own output to 3 s, per step: normalized L1, alpha_rho L1, misclass_rho,
   the gas centroid height and area against the reference, and the first non-finite step per case. Steps of a
   case that has gone non-finite are nan, and the medians over cases leave them out: read n_nonfinite with them.
3. Interface law (checks.interface_law.snapshot) at --law_times, measured the same way on the reference and on each
   arm's one-step prediction (alpha from rho): p_g - p_l, the residual of [p] = 0, sigma kappa and the full
   normal-stress balance, and |[v]|/|v|. For the constrained arm also the jump it imposed (out['jump']['dp'], the
   target at the foot) and how often dp_max clamps.

Output in results/evaluation/: metrics.json (everything), onestep.csv (arm x split x pre/post/all), onestep_cases.csv
(per case), rollout_<split>.npz (per case and step), interface_law.csv, and the figures:
    onestep_bars.png      the one-step metrics per split and arm, before / after breakup
    onestep_vs_nu.png     per-case one-step L1 and L1_band against log10 nu1 (OOD edge marked)
    rollout_<split>.png   rollout L1, alpha L1 and centroid error against t (median and quartiles over cases)
    interface_law.png     |residual| of each law, data against each arm
'''

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import evaluation.helper as H
from checks.interface_law import snapshot as law_snapshot

# ======================================================================================
# 1. One step
# ======================================================================================

def add(acc, key, total, count):
    s, c = acc.get(key, (0.0, 0))
    acc[key] = (s + float(total), c + int(count))

def means(acc):
    return {k: (s / c if c else float('nan')) for k, (s, c) in acc.items()}

def onestep_case(model, data, case, w_std, stride, batch, acc_by_sub, jump_acc=None):
    '''Adds one case's pairs to acc_by_sub {'all'|'pre'|'post': acc}; returns the case's own 'all' means.'''
    dev = data.xy_cell.device
    S, tb = len(case['W']), case['t_breakup']
    ns_all = list(range(0, S - 1, stride))
    own = {}
    for k in range(0, len(ns_all), batch):
        ns = ns_all[k:k + batch]
        s = H.step(model, H.to_dev(case['W'][ns], dev), H.to_dev(np.repeat(case['logvis'][None], len(ns), 0), dev),
                   data.xy_cell)
        Wp = s['W'].cpu().numpy()
        gas = s['gas'].cpu().numpy() if s['gas'] is not None else None
        lab = s['labels'].cpu().numpy() if s['labels'] is not None else None
        if jump_acc is not None and s['jump'] is not None and 'dp' in s['jump'] and len(s['jump']['dp']):
            jump_acc['dp'].append(s['jump']['dp_raw'].cpu().numpy())
            jump_acc['clamped'].append(float(s['jump']['dp_clamped']))
        for b, n in enumerate(ns):
            T, a, cls = case['W'][n + 1], case['alpha'][n + 1], case['classes'][n + 1]
            err = np.abs(Wp[b] - T)                                          # [Nx, Ny, 4] SI
            e = (err / w_std).mean(-1)
            band = cls < 0
            a_rho = data.alpha_from_rho(Wp[b, ..., 0])
            a_own = gas[b] if gas is not None else a_rho
            valid = cls >= 0
            post = tb >= 0 and n + 1 >= tb
            for acc in (acc_by_sub['all'], acc_by_sub['post' if post else 'pre'], own):
                add(acc, 'L1', e.sum(), e.size)
                add(acc, 'L1_band', e[band].sum(), band.sum())
                add(acc, 'L1_away', e[~band].sum(), (~band).sum())
                for i, v in enumerate(H.VARS):
                    add(acc, f'L1_{v}', err[..., i].sum(), e.size)
                add(acc, 'alpha', np.abs(a_own - a).sum(), a.size)
                add(acc, 'alpha_rho', np.abs(a_rho - a).sum(), a.size)
                add(acc, 'misclass_rho', ((a_rho >= 0.5) != cls)[valid].sum(), valid.sum())
                if lab is not None:
                    add(acc, 'misclass', (lab[b] != cls)[valid].sum(), valid.sum())
    return means(own)

def onestep_all(models, data, splits, stride, batch, max_cases):
    table, cases, jumps = {}, [], {}
    for arm, m in models.items():
        w_std = m.w_std.view(-1)[:4].cpu().numpy()
        jumps[arm] = {'dp': [], 'clamped': []} if m.jump_mode == 'on' and m.geo_mode != 'none' else None
        for split in splits:
            subs = {'all': {}, 'pre': {}, 'post': {}}
            for sim in data.splits[split][:max_cases]:
                case = data.case(sim)
                own = onestep_case(m, data, case, w_std, stride, batch, subs, jumps[arm])
                cases.append({'arm': arm, 'split': split, 'sim': sim, 'log10_nu1': float(case['logvis'][0]),
                              'log10_nu2': float(case['logvis'][1]), 'breakup': case['t_breakup'], **own})
            table[(arm, split)] = {k: means(v) for k, v in subs.items()}
            r = table[(arm, split)]['all']
            print(f'one step  {arm:8s} {split:8s} L1 {r["L1"]:.4f}  band {r["L1_band"]:.4f}  away {r["L1_away"]:.4f}  '
                  f'alpha {r["alpha"]:.4f}  misclass_rho {r["misclass_rho"]:.4f}', flush=True)
    jump = {}
    for arm, j in jumps.items():
        if j and j['dp']:
            dp = np.concatenate(j['dp'])
            jump[arm] = {'dp_imposed_median_abs': float(np.median(np.abs(dp))),
                         'dp_imposed_p10_p50_p90': [float(q) for q in np.percentile(dp, [10, 50, 90])],
                         'dp_clamped_frac_mean': float(np.mean(j['clamped']))}
    return table, cases, jump

# ======================================================================================
# 2. Rollouts
# ======================================================================================

def rollout_split(model, data, split, w_std, batch, max_cases):
    '''Per case and snapshot [C, S] arrays; snapshot 0 is the shared input (errors 0).'''
    sims = data.splits[split][:max_cases]
    S = len(data.t)
    keys = ('L1', 'alpha_rho', 'misclass_rho', 'yc', 'yc_ref', 'area', 'area_ref')
    R = {k: np.zeros((len(sims), S)) for k in keys}
    first_bad = np.full(len(sims), -1)
    for k0 in range(0, len(sims), batch):
        cs = [data.case(s) for s in sims[k0:k0 + batch]]
        W0 = np.stack([c['W'][0] for c in cs])
        lv = np.stack([c['logvis'] for c in cs])
        for b, c in enumerate(cs):
            _, yc, ar = H.centroid(c['alpha'], data.x, data.y)
            R['yc_ref'][k0 + b], R['area_ref'][k0 + b] = yc, ar
            R['yc'][k0 + b, 0], R['area'][k0 + b, 0] = yc[0], ar[0]
        for n, s in H.rollout_iter(model, W0, lv, data.xy_cell, S - 1):
            Wp = s['W'].cpu().numpy()
            for b, c in enumerate(cs):
                i = k0 + b
                if not np.isfinite(Wp[b]).all():
                    if first_bad[i] < 0:
                        first_bad[i] = n
                    for key in ('L1', 'alpha_rho', 'misclass_rho', 'yc', 'area'):
                        R[key][i, n] = np.nan
                    continue
                e = (np.abs(Wp[b] - c['W'][n]) / w_std).mean(-1)
                a_rho = data.alpha_from_rho(Wp[b, ..., 0])
                cls = c['classes'][n]
                R['L1'][i, n] = e.mean()
                R['alpha_rho'][i, n] = np.abs(a_rho - c['alpha'][n]).mean()
                R['misclass_rho'][i, n] = ((a_rho >= 0.5) != cls)[cls >= 0].mean()
                _, R['yc'][i, n], R['area'][i, n] = H.centroid(a_rho, data.x, data.y)
        print(f'rollout   {split}: cases {k0 + len(cs)}/{len(sims)}', flush=True)
    R['first_nonfinite'] = first_bad
    R['sims'] = np.array(sims)
    R['breakup'] = np.array([int(data.case(s)['t_breakup']) for s in sims]) if sims else np.zeros(0, int)
    return R

def rollout_summary(R, t):
    out = {}
    for k in ('L1', 'alpha_rho', 'misclass_rho'):
        out[k + '_t1'] = float(np.nanmedian(R[k][:, np.argmin(np.abs(t - 1.0))]))
        out[k + '_t3'] = float(np.nanmedian(R[k][:, -1]))
        out[k + '_mean'] = float(np.nanmedian(np.mean(R[k][:, 1:], 1)))   # over the cases that stay finite
    out['yc_err_t3_m'] = float(np.nanmedian(np.abs(R['yc'][:, -1] - R['yc_ref'][:, -1])))
    out['area_relerr_t3'] = float(np.nanmedian(np.abs(R['area'][:, -1] / R['area_ref'][:, -1] - 1)))
    out['n_nonfinite'] = int((R['first_nonfinite'] >= 0).sum())
    return out

# ======================================================================================
# 3. Interface law
# ======================================================================================

def law_split(models, data, split, times, max_cases, near, far, smooth):
    '''Rows: one per (source, case, time); source 'data' or an arm (its one-step prediction at that time).'''
    rows = []
    med = lambda v: float(np.median(v))
    mad = lambda v: float(np.median(np.abs(v)))
    for sim in data.splits[split][:max_cases]:
        case = data.case(sim)
        lv = case['logvis']
        mu_l, mu_g = data.rho_l * 10 ** lv[0], data.rho_g * 10 ** lv[1]
        ns = sorted({max(1, int(np.argmin(np.abs(data.t - tq)))) for tq in times})
        srcs = {'data': {n: (case['W'][n], case['alpha'][n], None) for n in ns}}
        for arm, m in models.items():
            dev = data.xy_cell.device
            s = H.step(m, H.to_dev(case['W'][[n - 1 for n in ns]], dev), H.to_dev(np.repeat(lv[None], len(ns), 0), dev),
                       data.xy_cell)
            Wp = s['W'].cpu().numpy().astype(np.float64)
            j = s['jump']
            imposed = None
            if j is not None and 'dp' in j and len(j['dp']):
                # the hooks are per band point over the whole batch; split them by row
                rows_b = (j['idx'] // (data.shape[0] * data.shape[1])).cpu().numpy()
                imposed = {b: j['dp'][torch.as_tensor(rows_b == b)].cpu().numpy() for b in range(len(ns))}
            srcs[arm] = {n: (Wp[b], data.alpha_from_rho(Wp[b, ..., 0]),
                             None if imposed is None else imposed[b]) for b, n in enumerate(ns)}
        for src, per_n in srcs.items():
            for n, (W, a, dp_imp) in per_n.items():
                r = law_snapshot(np.asarray(W, np.float64), np.asarray(a, np.float64), data.dx, data.sigma,
                                 mu_l, mu_g, near, far, smooth)
                row = {'split': split, 'sim': sim, 't': float(data.t[n]), 'source': src,
                       'post': bool(case['t_breakup'] >= 0 and n >= case['t_breakup'])}
                if r is None or not np.isfinite(r['dp']).any():
                    row.update(points=0)
                else:
                    row.update(points=r['n'], dp=med(r['dp']), sigma_kappa=med(r['st']), viscous=med(r['visc']),
                               res_zero=mad(r['res0']), res_sigma_kappa=mad(r['res_st']), res_full=mad(r['res_full']),
                               dv_rel=med(r['dv'] / np.maximum(r['vmag'], 1e-9)))
                if dp_imp is not None and len(dp_imp):
                    row['dp_imposed'] = med(dp_imp)
                rows.append(row)
    return rows

# ======================================================================================
# Figures
# ======================================================================================

def fig_bars(table, arms, splits, path):
    metrics = [('L1', 'normalized L1'), ('L1_band', 'normalized L1, band'), ('L1_away', 'normalized L1, away'),
               ('alpha_rho', 'α L1 (from ρ)'), ('misclass_rho', 'misclassified (from ρ)'), ('misclass', 'misclassified (zones)')]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    w = 0.8 / max(len(arms), 1)
    groups = [(s, sub) for s in splits for sub in ('pre', 'post')]
    xs = np.arange(len(groups))
    for ax, (key, title) in zip(axes.flat, metrics):
        for k, arm in enumerate(arms):
            vals = [table[(arm, s)][sub].get(key, np.nan) for s, sub in groups]
            ax.bar(xs + (k - (len(arms) - 1) / 2) * w, vals, w * 0.92, color=H.COLORS[arm], label=H.LABELS[arm])
        ax.set_xticks(xs, [f'{s}\n{sub}' for s, sub in groups], fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.grid(axis='y', alpha=0.25, lw=0.5)
    fig.suptitle('One step, every cell: before / after breakup', y=0.99, fontsize=11)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=len(arms), frameon=False,
               bbox_to_anchor=(0.5, 0.955))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path, dpi=150)
    plt.close(fig)

def fig_vs_nu(cases, arms, ood_edge, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    marks = {'val': 'o', 'test_id': 's', 'test_ood': '^', 'train': '.'}
    for ax, key in zip(axes, ('L1', 'L1_band')):
        for arm in arms:
            for split, mk in marks.items():
                cs = [c for c in cases if c['arm'] == arm and c['split'] == split]
                if cs:
                    ax.scatter([c['log10_nu1'] for c in cs], [c[key] for c in cs], s=22, marker=mk,
                               color=H.COLORS[arm], alpha=0.8, edgecolor='white', lw=0.5)
        if ood_edge is not None:
            ax.axvline(ood_edge, color='0.4', ls='--', lw=0.8)
            ax.text(ood_edge, ax.get_ylim()[1], ' OOD', va='top', fontsize=8, color='0.3')
        ax.set_xlabel('log10 ν1')
        ax.set_title(f'one-step {key} per case', fontsize=10)
        ax.grid(alpha=0.25, lw=0.5)
    hs = [plt.Line2D([], [], color=H.COLORS[a], marker='o', ls='', label=H.LABELS[a]) for a in arms]
    hs += [plt.Line2D([], [], color='0.3', marker=mk, ls='', label=s) for s, mk in marks.items()
           if any(c['split'] == s for c in cases)]
    fig.legend(handles=hs, loc='upper center', ncol=len(hs), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)

def fig_rollout(Rs, t, split, path):
    panels = [('L1', 'normalized L1'), ('alpha_rho', 'α L1 (from ρ)'), ('yc', '|y_c − y_c,ref| (m)')]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (key, title) in zip(axes, panels):
        for arm, R in Rs.items():
            Y = np.abs(R['yc'] - R['yc_ref']) if key == 'yc' else R[key]
            q = np.nanpercentile(Y, [25, 50, 75], axis=0)
            ax.plot(t, q[1], color=H.COLORS[arm], lw=1.6, label=H.LABELS[arm])
            ax.fill_between(t, q[0], q[2], color=H.COLORS[arm], alpha=0.15, lw=0)
        br = next(iter(Rs.values()))['breakup']
        br = br[br >= 0]
        if len(br):
            ax.axvline(t[int(np.median(br))], color='0.4', ls=':', lw=0.9)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('t (s)')
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_yscale('log')
    fig.suptitle(f'{split}: rollout from t = 0, median and quartiles over cases (dotted: median breakup)', y=0.99, fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=len(Rs), frameon=False,
               bbox_to_anchor=(0.5, 0.93))
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(path, dpi=150)
    plt.close(fig)

def fig_law(rows, sources, path):
    laws = [('res_zero', '[p] = 0'), ('res_sigma_kappa', 'σκ only'), ('res_full', 'full balance')]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (key, title) in zip(axes, laws):
        data = [[r[key] for r in rows if r['source'] == s and key in r] for s in sources]
        bp = ax.boxplot([d if d else [np.nan] for d in data], showfliers=False, patch_artist=True)
        for patch, s in zip(bp['boxes'], sources):
            patch.set_facecolor(H.COLORS.get(s if s != 'data' else 'ref', '0.5'))
            patch.set_alpha(0.35)
        ax.set_xticks(range(1, len(sources) + 1), [H.LABELS.get(s, 'data') if s != 'data' else 'data' for s in sources],
                      fontsize=8, rotation=15)
        ax.set_title(f'|residual|, {title}', fontsize=10)
        ax.grid(axis='y', alpha=0.25, lw=0.5)
    axes[0].set_ylabel('median over interface points (Pa)')
    fig.suptitle('Interface law, measured the same way on the data and on each arm\'s one-step prediction', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

# ======================================================================================
# Main
# ======================================================================================

def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', nargs='*', default=list(H.SPLITS))
    ap.add_argument('--arms', nargs='*', default=list(H.ARMS), choices=list(H.ARMS))
    ap.add_argument('--skip', nargs='*', default=[], choices=['onestep', 'rollout', 'law'])
    ap.add_argument('--stride', type=int, default=1, help='one step: every stride-th pair of each case')
    ap.add_argument('--batch', type=int, default=4, help='snapshots (one step) or cases (rollout) per forward')
    ap.add_argument('--max_cases', type=int, help='per split')
    ap.add_argument('--law_times', type=float, nargs='*', default=[0.5, 1.0, 2.0, 3.0])
    ap.add_argument('--near', type=int, default=3)
    ap.add_argument('--far', type=int, default=6)
    ap.add_argument('--smooth', type=float, default=2.0)
    ap.add_argument('--data', default=str(H.DATA))
    ap.add_argument('--runs', default=str(H.RUNS))
    ap.add_argument('--out', default=str(H.OUT))
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models = H.available_models(a.arms, a.runs)
    if not models:
        return
    dev = next(next(iter(models.values())).parameters()).device
    data = H.Data(a.data)
    data.xy_cell = data.xy_cell.to(dev)
    arms = list(models)
    result = {'arms': arms, 'splits': a.splits}

    if 'onestep' not in a.skip:
        table, cases, jump = onestep_all(models, data, a.splits, a.stride, a.batch, a.max_cases)
        result['onestep'] = {f'{arm}/{s}': v for (arm, s), v in table.items()}
        result['jump_imposed'] = jump
        write_csv(out / 'onestep.csv', [{'arm': arm, 'split': s, 'subset': sub, **vals}
                                        for (arm, s), v in table.items() for sub, vals in v.items()])
        write_csv(out / 'onestep_cases.csv', cases)
        fig_bars(table, arms, a.splits, out / 'onestep_bars.png')
        fig_vs_nu(cases, arms, data.ood_edge, out / 'onestep_vs_nu.png')

    if 'rollout' not in a.skip:
        result['rollout'] = {}
        for split in a.splits:
            Rs = {}
            for arm, m in models.items():
                Rs[arm] = rollout_split(m, data, split, m.w_std.view(-1)[:4].cpu().numpy(), a.batch, a.max_cases)
                result['rollout'][f'{arm}/{split}'] = rollout_summary(Rs[arm], data.t)
                print(f'rollout   {arm:8s} {split:8s} ' + ', '.join(f'{k} {v:.4g}' for k, v in
                                                              result['rollout'][f'{arm}/{split}'].items()), flush=True)
            np.savez(out / f'rollout_{split}.npz', t=data.t, **{f'{arm}/{k}': v for arm, R in Rs.items() for k, v in R.items()})
            fig_rollout(Rs, data.t, split, out / f'rollout_{split}.png')

    if 'law' not in a.skip:
        rows = []
        for split in a.splits:
            rows += law_split(models, data, split, a.law_times, a.max_cases, a.near, a.far, a.smooth)
        write_csv(out / 'interface_law.csv', rows)
        summary = {}
        for src in ['data'] + arms:
            rs = [r for r in rows if r['source'] == src and r.get('points', 0) > 0]
            summary[src] = {k: float(np.median([r[k] for r in rs])) if rs else float('nan')
                            for k in ('dp', 'sigma_kappa', 'viscous', 'res_zero', 'res_sigma_kappa', 'res_full', 'dv_rel')}
            imp = [r['dp_imposed'] for r in rows if r['source'] == src and 'dp_imposed' in r]
            if imp:
                summary[src]['dp_imposed'] = float(np.median(imp))
            print(f'law       {src:8s} ' + ', '.join(f'{k} {v:.3g}' for k, v in summary[src].items()), flush=True)
        result['interface_law'] = summary
        fig_law(rows, ['data'] + arms, out / 'interface_law.png')

    with open(out / 'metrics.json', 'w') as f:
        json.dump(result, f, indent=1, default=float)
    print(f'wrote {out}')

if __name__ == '__main__':
    main()