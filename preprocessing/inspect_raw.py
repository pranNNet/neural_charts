'''
Look inside one raw file before building: keys, shapes, channel names and units, per-channel ranges,
how the layout was resolved, which phase alpha = 1 marks, and whether p includes the hydrostatic part.

Usage (from neural-chart-2d-multiphase/):
    python -m preprocessing.inspect_raw [path/to/bubble_000.hdf5] [--config <yaml>]
(default: the first file in paths.raw_dir)
'''

import argparse

import numpy as np
import h5py

from preprocessing.build_dataset import load_config, case_files, DEFAULT_CONFIG, pressure_kind, true_pressure
from preprocessing.raw import read_case, channel_names
from preprocessing.labels import gas_is_alpha, case_checks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path', nargs='?')
    ap.add_argument('--config', default=DEFAULT_CONFIG)
    args = ap.parse_args()
    cfg = load_config(args.config)
    path = args.path or next(iter(case_files(cfg['paths']['raw_dir']).values()))

    print(f'== {path}')
    with h5py.File(path, 'r') as h5:
        def show(name, obj):
            if isinstance(obj, h5py.Dataset):
                v = obj[()] if obj.size <= 8 else None
                print(f'  {name:18s} {str(obj.shape):22s} {obj.dtype}' + (f'  = {v}' if v is not None else ''))
        h5.visititems(show)
        for k, v in h5.attrs.items():
            print(f'  attr {k} = {v}')
        names = channel_names(h5)
        S = h5['snapshots']
        t = h5['time'][()].ravel()
        c_ax = next(a for a, n in enumerate(S.shape) if n == len(names) and n != len(t))
        print(f'\n  {len(t)} snapshots, t = {t[0]:.4f} .. {t[-1]:.4f}, spacing {np.diff(t).min():.4f} .. {np.diff(t).max():.4f}')
        print(f'  logvis = {h5["logvis"][()]}  (expect log10 nu1 in [-3, -1.3], log10 nu2 in [-3.3, 0])')
        units = h5['channel_units'][()] if 'channel_units' in h5 else [''] * len(names)
        data = S[()]
        print('\n  channel  name              unit        min          max')
        for c, n in enumerate(names):
            a = np.take(data, c, axis=c_ax)
            u = units[c].decode() if isinstance(units[c], bytes) else units[c]
            print(f'  {c:5d}    {n:16s}  {u:10s}  {a.min():11.4g}  {a.max():11.4g}')

    try:
        r = read_case(path, cfg)
    except KeyError as e:
        print(f'\n  CHANNELS NOT RESOLVED: {e}')
        return
    print(f'\n  resolved fields -> channel index: {r["idx"]}')
    print(f'  layout: {r["layout"]}')
    print(f'  grid: {len(r["x"])} (x) x {len(r["y"])} (y), x {r["x"][0]:.4f} .. {r["x"][-1]:.4f}, '
          f'y {r["y"][0]:.4f} .. {r["y"][-1]:.4f}  (expect 128 x 256 on [-0.5, 0.5] x [0, 2])')
    for k in ('u', 'v'):
        if r[k].min() >= 0:
            print(f'  WARNING: {k} is never negative (min {r[k].min():.3g}); a velocity component should be signed. '
                  f'Check that it is not a magnitude.')
    a = np.clip(r['alpha'], 0, 1)
    ag = gas_is_alpha(a[0], cfg['physics']['gas_area_frac'])
    print(f'  alpha: t = 0 mean {a[0].mean():.4f} -> alpha = 1 marks the {"gas" if ag else "liquid"}'
          f' (bubble area fraction {cfg["physics"]["gas_area_frac"]})')
    gas = a if ag else 1 - a
    xc = (gas[0] * r['x'][:, None]).sum() / gas[0].sum()
    yc = (gas[0] * r['y'][None, :]).sum() / gas[0].sum()
    print(f'  gas centroid at t = 0: x = {xc:.3f}, y = {yc:.3f} (Hysing: (0, 0.5))')
    kind = pressure_kind(cfg, r['names'][r['idx']['p']])
    ph = cfg['physics']
    p = true_pressure(r['p'], gas * ph['rho_gas'] + (1 - gas) * ph['rho_liquid'], r['y'], kind, cfg)
    c = case_checks(gas, p, r['x'], r['y'], ph['rho_liquid'], ph['g'], cfg['checks']['min_bubble_cells'])
    c_raw = case_checks(gas, r['p'], r['x'], r['y'], ph['rho_liquid'], ph['g'], cfg['checks']['min_bubble_cells'])['p_slope']
    print(f'  pressure channel read as {kind}. dp/dy in the liquid at t = 0, over -rho_l g: raw {c_raw:.3f}, '
          f'converted {c["p_slope"]:.3f} (expect about 1 after conversion)')
    print(f'  p (converted) range {p.min():.1f} .. {p.max():.1f}; with p_offset {cfg["p_offset"]}: min {p.min() + cfg["p_offset"]:.1f}')
    print(f'  checks: {c}')
    # walls: tangential and normal velocity next to each wall, over all times
    u, v = r['u'], r['v']
    print(f'  walls, max |normal| / max |tangential| velocity in the edge cells: '
          f'left/right |u| {np.abs(u[:, [0, -1]]).max():.3g} / |v| {np.abs(v[:, [0, -1]]).max():.3g}; '
          f'bottom/top |v| {np.abs(v[:, :, [0, -1]]).max():.3g} / |u| {np.abs(u[:, :, [0, -1]]).max():.3g}')

if __name__ == '__main__':
    main()