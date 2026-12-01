'''
Reading one raw rising-bubble file (bubble_%03i.hdf5 from xc7ts/rising_bubble) into a fixed layout.

The dataset card gives the keys but not the array shapes, the axis order or the channel names, so this
module finds them from the file itself:
- the time axis and the channel axis of `snapshots` by their lengths (len(time), len(channel_names));
- which spatial axis is x from `xy` (x varies along it), whatever shape `xy` has;
- each field by its channel name (aliases in the config), or by an explicit index from the config.

Everything comes out as [T, X, Y] with x along the first spatial axis and both axes ascending, the
layout of preprocessing_riemann2d.
'''

import numpy as np
import h5py

def _decode(names):
    return [n.decode() if isinstance(n, bytes) else str(n) for n in np.asarray(names).ravel()]

def channel_names(h5):
    '''Channel names, from the channel_names dataset or attribute.'''
    if 'channel_names' in h5:
        return _decode(h5['channel_names'][()])
    if 'channel_names' in h5.attrs:
        return _decode(h5.attrs['channel_names'])
    raise KeyError('no channel_names in the file')

def resolve_channels(names, cfg):
    '''
    Index of each field in `names`.
    :param cfg: the channels section of the config: per field, either an int (index) or a list of aliases
    :return: {'alpha': i, 'p': i, 'u': i, 'v': i}
    '''
    low = [n.lower().strip() for n in names]
    out = {}
    for field, spec in cfg.items():
        if isinstance(spec, int):
            out[field] = spec
            continue
        hits = [i for i, n in enumerate(low) if n in [a.lower() for a in spec]]
        if len(hits) != 1:
            raise KeyError(f'field {field!r}: {"no" if not hits else "several"} channels match aliases {spec}; '
                           f'channels are {names}. Set channels.{field} to an index or add an alias in the config.')
        out[field] = hits[0]
    return out

def _grid_xy(xy, A, B):
    '''xy in any of [A, B, 2], [2, A, B], [B, A, 2], [A*B, 2], [2, A*B] -> (X [A, B], Y [A, B]) on the A x B grid.'''
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim == 3:
        xy = np.moveaxis(xy, int(np.flatnonzero(np.array(xy.shape) == 2)[0]), -1)
        if xy.shape[:2] == (A, B):
            return xy[..., 0], xy[..., 1]
        if xy.shape[:2] == (B, A):
            return xy[..., 0].T, xy[..., 1].T
    elif xy.ndim == 2 and A * B in xy.shape:
        pts = xy if xy.shape[1] == 2 else xy.T                         # [A*B, 2]
        X, Y = pts[:, 0].reshape(A, B), pts[:, 1].reshape(A, B)        # C order: row a*B + b
        if _is_tensor_grid(X, Y):
            return X, Y
        X, Y = pts[:, 0].reshape(B, A).T, pts[:, 1].reshape(B, A).T    # Fortran order
        if _is_tensor_grid(X, Y):
            return X, Y
    raise ValueError(f'cannot match xy {xy.shape} to the {A} x {B} grid of snapshots')

def _is_tensor_grid(X, Y):
    '''True when one of x, y is constant along each grid axis (a tensor-product grid in either orientation).'''
    c = lambda F, ax: np.allclose(np.diff(F, axis=ax), 0, atol=1e-9 * (np.ptp(F) + 1))
    return (c(X, 1) and c(Y, 0)) or (c(X, 0) and c(Y, 1))

def read_case(path, cfg, fields=True):
    '''
    :param cfg: the full config (channels section used)
    :param fields: False reads only time, grid, logvis and channel info (fast)
    :return: dict t [T], x [X], y [Y], logvis [2], names, units, idx, and if fields: alpha, p, u, v each [T, X, Y]
    '''
    with h5py.File(path, 'r') as h5:
        names = channel_names(h5)
        units = _decode(h5['channel_units'][()]) if 'channel_units' in h5 else []
        t = np.asarray(h5['time'][()], dtype=np.float64).ravel()
        logvis = np.asarray(h5['logvis'][()], dtype=np.float64).ravel()
        shape = h5['snapshots'].shape
        xy = h5['xy'][()]
        S = h5['snapshots'][()] if fields else None

    T, C = len(t), len(names)
    t_ax = next(a for a, n in enumerate(shape) if n == T)
    c_ax = next(a for a, n in enumerate(shape) if n == C and a != t_ax)
    sp = [a for a in range(len(shape)) if a not in (t_ax, c_ax)]
    if len(sp) != 2:
        raise ValueError(f'snapshots {shape}: expected 4 axes (time, channel, two spatial), T = {T}, C = {C}')
    A, B = shape[sp[0]], shape[sp[1]]
    X, Y = _grid_xy(xy, A, B)

    # x varies along the first spatial axis? Otherwise swap. Then make both axes ascending.
    swap = np.ptp(X[:, 0]) < np.ptp(X[0, :])
    if swap:
        X, Y = X.T, Y.T
    fx, fy = X[1, 0] < X[0, 0], Y[0, 1] < Y[0, 0]
    x, y = X[:, 0], Y[0, :]
    x, y = (x[::-1] if fx else x), (y[::-1] if fy else y)
    for c in (x, y):
        if not np.allclose(np.diff(c), np.diff(c).mean(), rtol=1e-4):
            raise ValueError(f'{path}: grid is not uniform')

    out = dict(t=t, x=x, y=y, logvis=logvis, names=names, units=units,
               idx=resolve_channels(names, cfg['channels']), layout=dict(shape=shape, t_axis=t_ax, c_axis=c_ax,
                                                                           xy_shape=np.shape(xy), swapped=bool(swap)))
    if fields:
        S = np.moveaxis(S, (t_ax, c_ax, sp[0], sp[1]), (0, 1, 2, 3))   # [T, C, A, B]
        if swap:
            S = np.swapaxes(S, 2, 3)
        if fx:
            S = S[:, :, ::-1]
        if fy:
            S = S[:, :, :, ::-1]
        for k, i in out['idx'].items():
            out[k] = np.ascontiguousarray(S[:, i], dtype=np.float32)   # [T, X, Y]
    return out