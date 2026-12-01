'''
Rising-bubble preprocessing: the downloaded xc7ts/rising_bubble files -> one training file. See README.md.

Per case: primitives W (rho, u, v, p + p_offset), the gas fraction, jump flags along x and y at the
0.5 crossings, and region classes (0 liquid, 1 gas); plus logvis and the split. The output layout
follows preprocessing_riemann2d, so neural-chart-2d's dataset.py needs few changes.

Usage (from neural-chart-2d-multiphase/):
    python -m preprocessing.inspect_raw        # first: check channel names, layout, alpha, pressure
    python -m preprocessing.build_dataset [--config <yaml>] [--max_cases N]
'''

import os
import json
import glob
import argparse
from pathlib import Path
from functools import partial
from multiprocessing import Pool

import numpy as np
import h5py
import yaml

from preprocessing.raw import read_case
from preprocessing.labels import CLASS_TABLE, jump_flags, region_classes, gas_is_alpha, case_checks

DEFAULT_CONFIG = Path(__file__).parent.parent / 'configs' / 'preprocessing_config.yaml'

def load_config(path):
    '''The YAML config as a dict, with its paths made absolute (they are relative to the config file).'''
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = os.path.dirname(os.path.abspath(path))
    cfg['paths'] = {k: os.path.normpath(os.path.join(base, p)) for k, p in cfg['paths'].items()}
    return cfg

def case_files(raw_dir):
    '''{sim id: path} for every bubble_%03i.hdf5 in raw_dir.'''
    files = sorted(glob.glob(os.path.join(raw_dir, 'bubble_*.hdf5')))
    if not files:
        raise FileNotFoundError(f'no bubble_*.hdf5 in {raw_dir}; download the dataset first (README.md, section 1)')
    return {int(os.path.basename(f)[7:-5]): f for f in files}

def make_splits(provided, logvis, cfg):
    '''
    :param provided: {'train': ids, 'val': ids, 'test': ids} from train_val_test.json
    :param logvis: {id: [2]}
    :return: splits {'train', 'val', 'test_id', 'test_ood'} (sorted id arrays) and the band edge
    '''
    k = cfg['ood_param']
    par = lambda ids: np.array([logvis[i][k] for i in ids])
    ref = par(provided['train'] + provided['val'])
    high = cfg['ood_side'] == 'high'
    edge = cfg['ood_threshold']
    if edge is None:
        edge = float(np.quantile(ref, 1 - cfg['ood_quantile'] if high else cfg['ood_quantile']))
    in_band = lambda ids: [i for i in ids if (logvis[i][k] >= edge if high else logvis[i][k] <= edge)]
    ood = set(in_band(provided['train'] + provided['val'] + provided['test']))
    keep = lambda ids: np.array(sorted(i for i in ids if i not in ood), dtype=int)
    return {'train': keep(provided['train']), 'val': keep(provided['val']), 'test_id': keep(provided['test']),
            'test_ood': np.array(sorted(ood), dtype=int)}, edge

def pressure_kind(cfg, channel_name):
    '''p or p_rgh: the config's pressure setting, or (auto) from the channel name.'''
    if cfg['pressure'] != 'auto':
        return cfg['pressure']
    return 'p_rgh' if 'rgh' in channel_name.lower() else 'p'

def true_pressure(p_raw, rho, y, kind, cfg):
    '''p = p_rgh + rho gh with gh = -g (y - h_ref) (interFoam's definition); p unchanged if already p. [T, X, Y].'''
    if kind == 'p':
        return p_raw
    gy = (cfg['physics']['g'] * (y - cfg['h_ref'])).astype(p_raw.dtype)
    return p_raw - rho * gy[None, None, :]

def process_case(cfg, alpha_is_gas, n_t, path):
    r = read_case(path, cfg)
    t = r['t'][:n_t]
    alpha = np.clip(r['alpha'][:n_t], 0.0, 1.0, dtype=np.float32)
    gas = alpha if alpha_is_gas else 1.0 - alpha
    ph = cfg['physics']
    rho = (gas * ph['rho_gas'] + (1.0 - gas) * ph['rho_liquid']).astype(np.float32)
    p = true_pressure(r['p'][:n_t], rho, r['y'], pressure_kind(cfg, r['names'][r['idx']['p']]), cfg)
    p_raw_true = p
    p = p + cfg['p_offset']
    if p.min() <= 0:
        raise ValueError(f'{path}: p + p_offset has min {p.min():.1f} <= 0; raise p_offset in the config')
    W = np.stack([rho, r['u'][:n_t], r['v'][:n_t], p], axis=-1, dtype=np.float32)   # [T, X, Y, 4]

    lab = cfg['labels']
    fx = jump_flags(gas, 1, t, lab['t_min'])
    fy = jump_flags(gas, 2, t, lab['t_min'])
    classes = region_classes(gas, fx, fy, lab['flag_margin'])
    chk = case_checks(gas, p_raw_true, r['x'], r['y'], ph['rho_liquid'], ph['g'], cfg['checks']['min_bubble_cells'])
    chk.update(p_min=float(p.min()), ignored=float((classes < 0).mean()))
    return W, gas, fx, fy, classes, chk

def bounded_map(fn, items, workers):
    '''fn over items in order, with at most `workers` cases in flight, so finished results never pile up in memory
    while the (slower, compressed) writes catch up. workers <= 1 runs in this process (lowest memory).'''
    if not workers or workers <= 1:
        yield from map(fn, items)
        return
    with Pool(workers) as pool:
        pending = []
        for item in items:
            pending.append(pool.apply_async(fn, (item,)))
            if len(pending) >= workers:
                yield pending.pop(0).get()
        for r in pending:
            yield r.get()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=DEFAULT_CONFIG)
    ap.add_argument('--max_cases', type=int, default=None, help='only the first N cases of each split (quick check)')
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_path = cfg['paths']['out']
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # First pass (no fields): times, grid, logvis, channel layout of every case
    files = case_files(cfg['paths']['raw_dir'])
    with open(os.path.join(cfg['paths']['raw_dir'], 'train_val_test.json')) as f:
        tvt = json.load(f)
    provided = {s: [int(i) for i in tvt[f'{s}_idx'] if int(i) in files] for s in ('train', 'val', 'test')}
    missing = sorted(set(int(i) for s in ('train', 'val', 'test') for i in tvt[f'{s}_idx']) - set(files))
    if missing:
        print(f'warning: {len(missing)} split cases have no file and are skipped: {missing[:10]}...')
    if args.max_cases:
        provided = {s: ids[:args.max_cases] for s, ids in provided.items()}
    ids = sorted(i for s in provided.values() for i in s)
    head = {i: read_case(files[i], cfg, fields=False) for i in ids}
    logvis = {i: head[i]['logvis'] for i in ids}

    # Common snapshot times: up to t_end, spaced dt, the same in every case
    n_t = min(int(np.sum(head[i]['t'] <= cfg['t_end'] + 1e-9)) for i in ids)
    t = head[ids[0]]['t'][:n_t]
    for i in ids:
        ti = head[i]['t'][:n_t]
        if not np.allclose(ti, t, atol=1e-6) or not np.allclose(np.diff(ti), cfg['dt'], atol=1e-6):
            raise ValueError(f'case {i}: snapshot times differ from case {ids[0]} or are not spaced dt = {cfg["dt"]}')
        if len(head[i]['t']) != n_t:
            print(f'note: case {i} has {len(head[i]["t"])} snapshots, kept the first {n_t}')
        if not (np.allclose(head[i]['x'], head[ids[0]]['x']) and np.allclose(head[i]['y'], head[ids[0]]['y'])):
            raise ValueError(f'case {i}: grid differs from case {ids[0]}')
    x, y = head[ids[0]]['x'], head[ids[0]]['y']
    h0 = head[ids[0]]
    print(f'channels {h0["names"]} units {h0["units"]} -> {h0["idx"]}; raw pressure is '
          f'{pressure_kind(cfg, h0["names"][h0["idx"]["p"]])} (stored: p = p_rgh - rho g (y - h_ref), + p_offset)')
    print(f'grid {len(x)} x {len(y)} (x in [{x[0]:.4f}, {x[-1]:.4f}], y in [{y[0]:.4f}, {y[-1]:.4f}]), '
          f'{n_t} snapshots t = {t[0]:.3f} .. {t[-1]:.3f}; raw layout {h0["layout"]}')

    # Which phase alpha marks, from the first case's t = 0 field
    if cfg['alpha_is_gas'] == 'auto':
        a0 = np.clip(read_case(files[ids[0]], cfg)['alpha'][0], 0, 1)
        alpha_is_gas = gas_is_alpha(a0, cfg['physics']['gas_area_frac'])
        print(f'alpha = 1 marks the {"gas" if alpha_is_gas else "liquid"} (t = 0 mean of alpha {a0.mean():.3f})')
    else:
        alpha_is_gas = bool(cfg['alpha_is_gas'])

    splits, edge = make_splits(provided, logvis, cfg['splits'])
    split_of = {int(i): s for s, v in splits.items() for i in v}
    pname = ['log10 nu1', 'log10 nu2'][cfg['splits']['ood_param']]
    print(f'splits: ' + ', '.join(f'{s} {len(v)}' for s, v in splits.items()) +
          f'; test_ood = {pname} {">=" if cfg["splits"]["ood_side"] == "high" else "<="} {edge:.3f}')

    kw = dict(compression='gzip', compression_opts=4, shuffle=True)
    vol_tol = cfg['checks']['vol_tol']
    with h5py.File(out_path, 'w') as out:
        out.attrs['raw_dir'] = cfg['paths']['raw_dir']
        out.attrs['preprocessing_config'] = yaml.safe_dump(cfg, sort_keys=False)
        out.attrs['class_table'] = CLASS_TABLE
        out.attrs['variables'] = ['rho', 'u', 'v', 'p']
        out.attrs['raw_channel_names'] = h0['names']
        out.attrs['raw_channel_units'] = h0['units']
        out.attrs['alpha_is_gas'] = alpha_is_gas
        out.attrs['raw_pressure'] = pressure_kind(cfg, h0['names'][h0['idx']['p']])
        out.attrs['p_offset'], out.attrs['dt'], out.attrs['T_train'] = cfg['p_offset'], cfg['dt'], cfg['T_train']
        for k, v in cfg['physics'].items():
            out.attrs[k] = v
        out.attrs['Lx'], out.attrs['Ly'] = len(x) * (x[1] - x[0]), len(y) * (y[1] - y[0])
        out.attrs['ood_param'], out.attrs['ood_edge'] = cfg['splits']['ood_param'], edge
        out['grid/x'], out['grid/y'], out['grid/t'] = x, y, t
        for name, v in splits.items():
            out[f'splits/{name}'] = v

        print('case  split     log10 nu1  log10 nu2  bubbles max/end  t breakup  vol drift  rise (m)  p slope  '
              'p min    -1 frac')
        work = partial(process_case, cfg, alpha_is_gas, n_t)
        for i, (W, gas, fx, fy, classes, c) in zip(ids, bounded_map(work, [files[i] for i in ids], cfg['workers'])):
                g = out.create_group(f'cases/{i:03d}')
                g.attrs.update(split=split_of[i], logvis=logvis[i], sim_id=i, source_file=files[i], **{
                    k: (-1 if v is None else v) for k, v in c.items()})
                g.create_dataset('W', data=W, **kw)
                g.create_dataset('alpha', data=gas, **kw)
                g.create_dataset('jump_flags_x', data=fx, **kw)
                g.create_dataset('jump_flags_y', data=fy, **kw)
                g.create_dataset('classes', data=classes, **kw)
                tb = '-' if c['t_breakup_idx'] is None else f'{t[c["t_breakup_idx"]]:.2f}'
                mark = '  <- gas volume drift' if c['vol_drift'] > vol_tol else ''
                print(f'{i:03d}   {split_of[i]:8s}  {logvis[i][0]:8.3f}  {logvis[i][1]:8.3f}   '
                      f'{c["n_bubbles_max"]:3d} / {c["n_bubbles_end"]:<3d} ({c["n_specks_max"]:3d})       {tb:>6s}     {c["vol_drift"]:.4f}    '
                      f'{c["rise"]:.3f}    {c["p_slope"]:6.3f}  {c["p_min"]:7.1f}  {c["ignored"]:.3f}{mark}', flush=True)
    print(f'wrote {out_path}')

if __name__ == '__main__':
    main()