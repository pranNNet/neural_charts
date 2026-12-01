'''
How wide is the smeared alpha band across the interface, in cells? Reads the raw files (no build needed).

Usage (from neural-chart-2d-multiphase/):
    python -m checks.band_width                       # 5 cases spread over log10 nu1, 7 times each
    python -m checks.band_width --cases 0 17 900 --times 0 1 2 2.6 3

Per case and time it prints the mean band width normal to the interface: the number of cells with alpha strictly
between e and 1 - e, divided by the interface length in cells (alpha = 0.5 crossings on faces, times pi/4 to turn
the face count of a curve into its length: a curve crosses |n_x| + |n_y| faces per cell of length, 4/pi on average), for e = 1% and 0.1%. Satellite bubbles a few cells across are all band,
so the width after breakup is an upper bound. It also prints alpha along the vertical line through the gas
centroid, across the top of the bubble.

What to do with it (the summary line at the end): side_offset in the model config should put the read points past
the band, side_offset >= ceil(w / 2) + 1 with w the 1% width, and the preprocessing's flag_margin (cells marked -1
around the interface) about ceil(w / 2). width must stay >= side_offset.
'''

import argparse
import math

import numpy as np

from preprocessing.build_dataset import load_config, case_files, DEFAULT_CONFIG
from preprocessing.raw import read_case

def band_width(a, e):
    '''Mean band width in cells of alpha a [X, Y] at threshold e.'''
    s = a > 0.5
    faces = (s[1:] != s[:-1]).sum() + (s[:, 1:] != s[:, :-1]).sum()
    if faces == 0:
        return float('nan')
    return float(((a > e) & (a < 1 - e)).sum() / (faces * np.pi / 4))

def top_profile(a, gas, n=9):
    '''alpha along the vertical line through the gas centroid, n cells centred on the top crossing.'''
    if not (gas > 0.5).any():
        return None
    i = int(round(np.average(np.arange(a.shape[0]), weights=(gas > 0.5).sum(1) + 1e-12)))
    col = gas[i]
    above = np.nonzero(col > 0.5)[0]
    top = above.max()                                   # last gas cell going up
    lo = max(0, top - n // 2)
    return np.round(a[i, lo:lo + n], 3)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=DEFAULT_CONFIG)
    ap.add_argument('--cases', type=int, nargs='*', help='simulation ids (default: 5 spread over log10 nu1)')
    ap.add_argument('--times', type=float, nargs='*', default=[0, 0.5, 1, 1.5, 2, 2.5, 3])
    args = ap.parse_args()
    cfg = load_config(args.config)
    files = case_files(cfg['paths']['raw_dir'])

    if args.cases:
        ids = args.cases
    else:
        nu1 = {i: read_case(f, cfg, fields=False)['logvis'][0] for i, f in files.items()}
        order = sorted(nu1, key=nu1.get)
        ids = list(dict.fromkeys(order[k] for k in np.linspace(0, len(order) - 1, 5).round().astype(int)))

    print('case  log10 nu1  t (s)  width 1% (cells)  width 0.1% (cells)  alpha across the bubble top (gas centroid column)')
    widths = []
    for i in ids:
        r = read_case(files[i], cfg)
        a = np.clip(r['alpha'], 0, 1)                   # [T, X, Y]
        gas = a if a[0].mean() < 0.5 else 1 - a         # gas fraction (the bubble is ~10% of the area)
        for tq in args.times:
            n = int(np.argmin(np.abs(r['t'] - tq)))
            w1, w01 = band_width(a[n], 0.01), band_width(a[n], 0.001)
            widths.append(w1)
            print(f'{i:03d}   {r["logvis"][0]:8.3f}  {r["t"][n]:5.2f}  {w1:16.1f}  {w01:18.1f}  {top_profile(a[n], gas[n])}')

    w = float(np.nanmedian(widths))
    half = math.ceil(w / 2)
    print(f'\nmedian 1% band width {w:.1f} cells (max {np.nanmax(widths):.1f}). Suggested: side_offset >= {half + 1}, '
          f'flag_margin ~ {half}, width >= side_offset (model config now: side_offset 2, width 4; flag_margin 2)')

if __name__ == '__main__':
    main()