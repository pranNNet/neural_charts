'''
Labels from the volume fraction: jump flags at the faces where the gas fraction crosses 0.5, region
classes (0 liquid, 1 gas), and the per-case checks (breakup, gas volume, rise).

The VOF field is already the cell average of the gas indicator, so no sensor is needed: the interface
is the 0.5 crossing. A crossing face is unique per crossing along a grid line, so no band thinning is
needed either (unlike the shock and contact flags of preprocessing_riemann2d).
'''

import numpy as np
from scipy import ndimage

CLASS_TABLE = ['liquid', 'gas']


def jump_flags(gas, axis, t, t_min=0.0):
    '''
    :param gas: [T, X, Y] gas fraction in [0, 1]
    :param axis: 1 for faces normal to x, 2 for faces normal to y
    :return: int8, [T, X-1, Y] or [T, X, Y-1]: 1 where the two cells are on different sides of 0.5, else 0;
             -1 on snapshots with t < t_min
    '''
    g = gas >= 0.5
    a, b = [slice(None)] * 3, [slice(None)] * 3
    a[axis], b[axis] = slice(1, None), slice(None, -1)
    flags = (g[tuple(a)] != g[tuple(b)]).astype(np.int8)
    flags[t < t_min - 1e-12] = -1
    return flags


def near_flags(flags, m, axis):
    '''Cells within m cells of a flagged face along axis; face k touches cells k-m+1 .. k+m.'''
    f = np.moveaxis(flags == 1, axis, -1)
    cs = np.pad(np.cumsum(f, axis=-1), [(0, 0)] * (f.ndim - 1) + [(1, 0)])
    c, n = np.arange(cs.shape[-1]), cs.shape[-1]
    near = (cs[..., np.clip(c + m, 0, n - 1)] - cs[..., np.clip(c - m, 0, n - 1)]) > 0
    return np.moveaxis(near, -1, axis)


def region_classes(gas, flags_x, flags_y, margin):
    '''
    :return: [T, X, Y] int8: 1 gas (gas >= 0.5), 0 liquid; -1 within `margin` cells of a flagged face
             along x or y (the smeared VOF band), and on snapshots whose flags are -1
    '''
    classes = (gas >= 0.5).astype(np.int8)
    if margin > 0:
        classes[near_flags(flags_x, margin, 1) | near_flags(flags_y, margin, 2)] = -1
    classes[flags_x[:, 0, 0] < 0] = -1
    return classes


def gas_is_alpha(alpha0, gas_area_frac):
    '''True when alpha = 1 marks the gas: the t = 0 mean of alpha is nearer the bubble's area fraction than 1 - it.'''
    m = float(alpha0.mean())
    return abs(m - gas_area_frac) < abs(1 - m - gas_area_frac)


def case_checks(gas, p, x, y, rho_liquid, g, min_cells=4):
    '''
    Per-case numbers to eyeball in the printout.
    :return: dict
      n_bubbles_max / n_bubbles_end: connected gas components (gas >= 0.5, 4-connected) of at least min_cells cells,
                                     largest over time / at the end
      n_specks_max: components smaller than min_cells (VOF debris, or droplets below the grid), largest over time
      t_breakup: first time with more than one component (None if never)
      vol_drift: largest |V(t)/V(0) - 1| of the gas volume sum(gas) dA
      rise: centroid height at the end minus at t = 0 (m)
      p_slope: dp/dy fitted in the liquid at t = 0, over -rho_liquid g; about 1 means p includes the hydrostatic part,
               about 0 means it is p_rgh
    '''
    def count(s):
        lab, k = ndimage.label(s)
        size = np.bincount(lab.ravel())[1:]
        return (size >= min_cells).sum(), (size < min_cells).sum()
    n, specks = np.array([count(s) for s in gas >= 0.5]).T
    dA = (x[1] - x[0]) * (y[1] - y[0])
    V = gas.sum(axis=(1, 2)) * dA
    yc = (gas * y[None, None, :]).sum(axis=(1, 2)) * dA / V
    liq = gas[0] < 0.01
    Y = np.broadcast_to(y[None, :], liq.shape)
    slope = np.polyfit(Y[liq], p[0][liq], 1)[0] if liq.sum() > 10 else np.nan
    multi = np.flatnonzero(n > 1)
    return dict(n_bubbles_max=int(n.max()), n_bubbles_end=int(n[-1]), n_specks_max=int(specks.max()), t_breakup_idx=int(multi[0]) if len(multi) else None,
                vol_drift=float(np.abs(V / V[0] - 1).max()), rise=float(yc[-1] - yc[0]),
                p_slope=float(slope / (-rho_liquid * g)))
