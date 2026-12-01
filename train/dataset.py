import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from model.geometry import cell_centres


# ======================================================================================
# PairDataset: one-step pairs (t_n -> t_n+1) from data/rising_bubble.h5 (preprocessing/build_dataset.py)
# ======================================================================================

def grid_coords(x, y, shape, ext):
    '''Cell centres x [Nx], y [Ny] (m, as stored) -> xy_cell [Nx*Ny, 2] in x~ (model.geometry.domain: one length
    scale, x~ in [-1, 1], y~ in [-Ly/Lx, Ly/Lx]); row i*Ny + j is cell (i, j), matching W[i, j].reshape.
    Checked against model.geometry.cell_centres, so the file's grid and the model config must agree.'''
    dx = x[1] - x[0]
    Lx = len(x) * dx
    assert (len(x), len(y)) == tuple(shape), f'file grid {len(x)} x {len(y)}, model config {shape}'
    assert np.allclose(np.diff(y), dx, rtol=1e-4), 'cells must be square'
    xt = 2 * (x - (x[0] - dx / 2)) / Lx - 1
    yt = 2 * (y - (y[0] - dx / 2)) / Lx - ext[1]
    X, Y = np.meshgrid(xt, yt, indexing='ij')
    xy = torch.from_numpy(np.stack([X, Y], -1).reshape(-1, 2)).float()
    assert torch.allclose(xy, cell_centres(shape, ext), atol=1e-5), 'file grid does not match the model box'
    return xy


class PairDataset(Dataset):
    '''
    Every pair (n, n+1) with t_n >= t0 and t_n+1 <= t_max (default the file's T_train) of every case in one split.
    t = 0 is used as an input: the bubble starts sharp and at rest.
    Fields stay as stored (SI, p with the preprocessing's p_offset); the model's heads carry the output scales and
    the loss divides by each variable's training std (helper.cell_L1).

    Shared:   xy_cell [Nx*Ny, 2] (x~, y~), t [S] (s), case_ids, logvis [C, 2], t_breakup [C] (snapshot index, -1 never)
    Per item: W_in, W_out [Nx, Ny, 4] (rho, u, v, p); alpha [Nx, Ny] gas fraction at n+1;
              classes [2, Nx, Ny] (0 liquid, 1 gas, -1 in the VOF band), flags_x [2, Nx-1, Ny], flags_y [2, Nx, Ny-1]
              at n, n+1 (int8 in memory, long here); logvis [2]; post [2] (bool: n, n+1 at or after breakup);
              case, n
    stride: keep every stride-th pair (cheaper validation). max_cases: only the first max_cases cases (quick runs).
    Memory: ~23 bytes per cell per snapshot, ~50 MB per case at 128 x 256 x 61.
    '''

    def __init__(self, path, split, shape, ext, t0=0.0, t_max=None, max_cases=None, stride=1):
        with h5py.File(path, 'r') as f:
            self.T_train = float(f.attrs['T_train'])
            x, y, t = f['grid/x'][()], f['grid/y'][()], f['grid/t'][()]
            use = t <= (self.T_train if t_max is None else t_max) + 1e-9
            self.case_ids = [f'{i:03d}' for i in f[f'splits/{split}'][()]][:max_cases]
            cases = [f['cases'][c] for c in self.case_ids]
            stack = lambda key, dt: torch.from_numpy(np.stack([c[key][()][use] for c in cases]).astype(dt))

            self.W = stack('W', np.float32)                         # [C, S, Nx, Ny, 4]
            self.alpha = stack('alpha', np.float32)                 # [C, S, Nx, Ny]
            self.classes = stack('classes', np.int8)
            self.flags_x = stack('jump_flags_x', np.int8)
            self.flags_y = stack('jump_flags_y', np.int8)
            self.logvis = torch.tensor(np.array([c.attrs['logvis'] for c in cases]), dtype=torch.float32)   # [C, 2]
            self.t_breakup = torch.tensor([int(c.attrs['t_breakup_idx']) for c in cases])
            self.constants = {k: float(f.attrs[k]) for k in ('sigma', 'rho_liquid', 'rho_gas') if k in f.attrs}

        self.xy_cell = grid_coords(x, y, shape, ext)
        self.t = t[use]
        self.C, self.S = self.W.shape[:2]
        n0 = int(np.sum(self.t < t0 - 1e-9))
        self.starts = list(range(n0, self.S - 1, stride))           # n per case

    def __len__(self):
        return self.C * len(self.starts)

    def __getitem__(self, i):
        c, k = divmod(i, len(self.starts))
        n = self.starts[k]
        tb = self.t_breakup[c]
        return {'W_in': self.W[c, n], 'W_out': self.W[c, n + 1], 'alpha': self.alpha[c, n + 1],
                'classes': self.classes[c, n:n + 2].long(),
                'flags_x': self.flags_x[c, n:n + 2].long(), 'flags_y': self.flags_y[c, n:n + 2].long(),
                'logvis': self.logvis[c], 'post': (tb >= 0) & (torch.tensor([n, n + 1]) >= tb),
                'case': c, 'n': n}

    def stats(self):
        '''Per-channel mean and std [6] of the model input (model.w_mean / w_std) over this split: rho, u, v, p over every cell and
        snapshot, then the two log10 nu (one value per case). Float64 sums, one variable at a time.'''
        m, s = [], []
        for v in range(4):
            w = self.W[..., v].double()
            m.append(w.mean()); s.append(w.std())
        m += list(self.logvis.double().mean(0)); s += list(self.logvis.double().std(0, correction=0).clamp_min(1e-6))
        return torch.stack(m).float(), torch.stack(s).float()


def load_splits(path, shape, ext, splits=('train', 'val'), **kw):
    '''One PairDataset per split name. kw goes to every split (t0, max_cases, ...).'''
    return tuple(PairDataset(path, s, shape, ext, **kw) for s in splits)
