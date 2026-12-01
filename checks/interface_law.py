'''
Does the data obey the interface laws, and which pressure term matters? Reads the built file.

Usage (from neural-chart-2d-multiphase/):
    python -m checks.interface_law                           # 5 train cases spread over log10 nu1
    python -m checks.interface_law --cases 3 17 --times 0.5 1 2 2.6 3 --near 3 --far 6

For two immiscible incompressible fluids, with n from the gas into the liquid and kappa = div n (1/R for a circle):
    [v] = 0                                          velocity continuous, both components
    p_g - p_l = sigma kappa - 2 (mu_l - mu_g) dv_n/dn   normal-stress balance (dv_n/dn is the same on both sides)

Per snapshot:
1. The interface: alpha smoothed by a Gaussian (--smooth cells) gives the alpha = 0.5 points (one per crossing cell,
   projected onto the contour), the normal n = -grad(alpha)/|grad(alpha)| and kappa = div n.
2. p and v are sampled along the normal from --near to --far cells on each side (past the smeared band), fitted with
   a line on each side and extrapolated to the interface. Points whose samples are not pure liquid (alpha_gas < 0.01)
   or pure gas (> 0.99) are dropped (small satellites, walls). dv_n/dn is the slope of v.n on the liquid side.
3. The measured jump p_g - p_l is set against sigma kappa and the viscous term, and the residual of each candidate law
   is reported: [p] = 0, sigma kappa only, and the full balance. Also |[v]|, relative to |v| at the interface.

Pressure differences do not depend on the stored p_offset. mu_l = rho_l 10^logvis[0], mu_g = rho_g 10^logvis[1].
Columns are medians over the interface points of that snapshot; |res| is the median absolute residual (Pa).
'''

import argparse

import numpy as np
import h5py
from scipy import ndimage

def interface_points(a, dx, smooth):
    '''alpha_gas a [X, Y] -> contour points in index units [M, 2], unit normals gas -> liquid [M, 2] and kappa [M] (1/m).'''
    a_s = ndimage.gaussian_filter(a, smooth, mode='nearest')
    gx, gy = np.gradient(a_s, dx)
    g = np.hypot(gx, gy)
    nx, ny = -gx / np.maximum(g, 1e-12), -gy / np.maximum(g, 1e-12)
    kappa = np.gradient(nx, dx, axis=0) + np.gradient(ny, dx, axis=1)
    s = a_s > 0.5
    cross = np.zeros_like(s)
    cross[1:] |= s[1:] != s[:-1]
    cross[:-1] |= s[1:] != s[:-1]
    cross[:, 1:] |= s[:, 1:] != s[:, :-1]
    cross[:, :-1] |= s[:, 1:] != s[:, :-1]
    i, j = np.nonzero(cross & (g > 1e-3 / dx))
    n = np.stack([nx[i, j], ny[i, j]], -1)
    delta = (a_s[i, j] - 0.5) / (g[i, j] * dx)        # cells along n to the contour (a_s falls along n)
    keep = np.abs(delta) <= 1
    pts = np.stack([i, j], -1)[keep] + delta[keep, None] * n[keep]
    n = np.stack([ndimage.map_coordinates(c, pts.T, order=1, mode='nearest') for c in (nx, ny)], -1)   # at the contour
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    k = ndimage.map_coordinates(kappa, pts.T, order=1, mode='nearest')
    return pts, n, k

def sample(F, pts):
    return ndimage.map_coordinates(F, pts.T, order=1, mode='nearest')

def line_fit(s, Y):
    '''Least-squares line through Y [M, K] at offsets s [K] -> (value at s = 0, slope), each [M].'''
    sm, Ym = s.mean(), Y.mean(1)
    slope = ((s - sm) * (Y - Ym[:, None])).sum(1) / ((s - sm) ** 2).sum()
    return Ym - slope * sm, slope

def snapshot(W, a, dx, sigma, mu_l, mu_g, near, far, smooth):
    '''One snapshot -> dict of per-point arrays, or None if no usable interface point.'''
    pts, n, kappa = interface_points(a, dx, smooth)
    if len(pts) == 0:
        return None
    X, Y = a.shape
    k = np.arange(near, far + 1, dtype=float)                       # cells
    side = {}
    for name, sgn in (('l', 1.0), ('g', -1.0)):
        P = pts[:, None, :] + sgn * k[None, :, None] * n[:, None, :]  # [M, K, 2]
        inside = ((P >= 0) & (P <= np.array([X - 1, Y - 1]))).all((1, 2))
        flat = P.reshape(-1, 2)
        al = sample(a, flat).reshape(P.shape[:2])
        pure = (al < 0.01).all(1) if name == 'l' else (al > 0.99).all(1)
        vals = {c: sample(W[..., ci], flat).reshape(P.shape[:2]) for ci, c in enumerate('ruvp')}
        side[name] = (inside & pure, vals)
    ok = side['l'][0] & side['g'][0]
    if not ok.any():
        return None
    s = k * dx                                                      # metres from the interface
    fit = {}
    for name, sgn in (('l', 1.0), ('g', -1.0)):
        vals = side[name][1]
        for c in 'uvp':
            fit[name + c] = line_fit(sgn * s, vals[c][ok])     # signed offset along n
    nn = n[ok]
    vals_l = side['l'][1]
    vn_prof = vals_l['u'][ok] * nn[:, :1] + vals_l['v'][ok] * nn[:, 1:]
    dvn_dn = line_fit(s, vn_prof)[1]
    dp = fit['gp'][0] - fit['lp'][0]
    st = sigma * kappa[ok]
    visc = -2 * (mu_l - mu_g) * dvn_dn
    dv = np.hypot(fit['gu'][0] - fit['lu'][0], fit['gv'][0] - fit['lv'][0])
    vmag = np.hypot(fit['lu'][0], fit['lv'][0])
    return dict(n=int(ok.sum()), of=len(pts), kappa=kappa[ok], dp=dp, st=st, visc=visc,
                res0=dp, res_st=dp - st, res_full=dp - st - visc, dv=dv, vmag=vmag)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/rising_bubble.h5')
    ap.add_argument('--cases', type=int, nargs='*', help='simulation ids (default: 5 train cases spread over log10 nu1)')
    ap.add_argument('--times', type=float, nargs='*', help='seconds (default: 0.5, 1, 2, 3 and each case\'s breakup)')
    ap.add_argument('--near', type=int, default=3, help='first sample, cells from the interface')
    ap.add_argument('--far', type=int, default=6, help='last sample, cells from the interface')
    ap.add_argument('--smooth', type=float, default=2.0, help='Gaussian width (cells) for the normal and kappa')
    args = ap.parse_args()

    with h5py.File(args.data, 'r') as f:
        x, t = f['grid/x'][()], f['grid/t'][()]
        dx = float(x[1] - x[0])
        sigma, rho_l, rho_g = (float(f.attrs[k]) for k in ('sigma', 'rho_liquid', 'rho_gas'))
        if args.cases:
            ids = args.cases
        else:
            train = [int(i) for i in f['splits/train'][()]]
            nu1 = {i: f[f'cases/{i:03d}'].attrs['logvis'][0] for i in train}
            order = sorted(nu1, key=nu1.get)
            ids = list(dict.fromkeys(order[k] for k in np.linspace(0, len(order) - 1, 5).round().astype(int)))

        print(f'sigma {sigma} N/m, rho_l {rho_l}, rho_g {rho_g}; samples {args.near}-{args.far} cells out, dx {dx * 1e3:.2f} mm')
        print('case  log10 nu1  mu_l (Pa s)  t (s)  points  kappa (1/m)  p_g-p_l  sigma*kappa  viscous  '
              '|res| [p]=0  |res| sigma kappa  |res| full  |[v]|/|v|')
        rows = []
        for i in ids:
            g = f[f'cases/{i:03d}']
            lv = g.attrs['logvis']
            mu_l, mu_g = rho_l * 10 ** lv[0], rho_g * 10 ** lv[1]
            times = args.times if args.times else [0.5, 1.0, 2.0, 3.0] + (
                [float(t[g.attrs['t_breakup_idx']])] if g.attrs['t_breakup_idx'] >= 0 else [])
            for tq in sorted(set(times)):
                n = int(np.argmin(np.abs(t - tq)))
                r = snapshot(g['W'][n].astype(np.float64), g['alpha'][n].astype(np.float64), dx, sigma, mu_l, mu_g,
                             args.near, args.far, args.smooth)
                if r is None:
                    print(f'{i:03d}   {lv[0]:8.3f}  {mu_l:10.3f}  {t[n]:5.2f}  no usable interface points')
                    continue
                med = lambda v: float(np.median(v))
                mad = lambda v: float(np.median(np.abs(v)))
                row = (mad(r['res0']), mad(r['res_st']), mad(r['res_full']))
                rows.append(row)
                print(f'{i:03d}   {lv[0]:8.3f}  {mu_l:10.3f}  {t[n]:5.2f}  {r["n"]:4d}/{r["of"]:<4d} {med(r["kappa"]):9.2f}  '
                      f'{med(r["dp"]):8.2f}  {med(r["st"]):10.2f}  {med(r["visc"]):8.2f}  {row[0]:11.2f}  {row[1]:16.2f}  '
                      f'{row[2]:10.2f}  {med(r["dv"] / np.maximum(r["vmag"], 1e-9)):8.3f}')
        if rows:
            m = np.median(np.array(rows), 0)
            best = ['[p] = 0', 'sigma kappa', 'full balance'][int(np.argmin(m))]
            print(f'\nmedian |res| over snapshots: [p] = 0 {m[0]:.2f} Pa, sigma kappa {m[1]:.2f} Pa, full {m[2]:.2f} Pa '
                  f'-> closest: {best}. A residual near the scatter of p_g - p_l means the law is buried in noise.')

if __name__ == '__main__':
    main()