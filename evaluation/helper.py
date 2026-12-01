'''
Shared by evaluation.animate and evaluation.evaluate: paths, the data (one case at a time from the h5), model
loading, the one-step map and the rollout. No figures here.

Every rollout starts from the reference at t = 0 and runs to the last snapshot (3 s, 60 steps), each step fed the
model's own output. There is no held-out time band (T_train = 3 s): the test is the parameter splits
(test_id inside the training range, test_ood the top 15% of log10 nu1) and, within a case, before / after breakup.

Gas fraction: the level-set arms have their own (the cut-cell blend weights, out['weights'][:, 1]); the baseline
has none. Wherever the arms are compared with each other, alpha is taken from rho instead,
alpha = (rho_l - rho) / (rho_l - rho_g), the same for every arm and exact for the data (rho is the alpha mix).
'''

from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from model.neural_chart import NeuralChart2D
from model.geometry import domain
from train.dataset import grid_coords
from train.helper import predict, full_points

ROOT = Path(__file__).parent.parent
DATA = ROOT / 'data' / 'rising_bubble.h5'
CFG = ROOT / 'configs' / 'models_cfg'
RUNS = ROOT / 'results' / 'models'
OUT = ROOT / 'results' / 'evaluation'

ARMS = {'main': 'localfield_2D_bubble_main',          # arm: run name (results/models/<name>/trained_model.pt)
        'free': 'localfield_2D_bubble_free',
        'baseline': 'localfield_2D_bubble_baseline'}
LABELS = {'main': 'constrained (main)', 'free': 'free jump', 'baseline': 'one region', 'ref': 'reference (VOF)'}
COLORS = {'main': 'C0', 'free': 'C1', 'baseline': 'C2', 'ref': 'k'}   # fixed per arm, as in the 1D plots
SPLITS = ('val', 'test_id', 'test_ood')
VARS = ('rho', 'u', 'v', 'p')

def device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'

# ======================================================================================
# Models
# ======================================================================================

def load_model(arm, runs=RUNS, cfg=CFG, dev=None):
    '''The trained model of one arm, in eval mode. The constrained arm gets its constraint on at full strength
    (as at the end of stage 3).'''
    dev = dev or device()
    with open(Path(cfg) / arm / 'model_config.yaml') as f:
        config = yaml.safe_load(f)
    model = NeuralChart2D(config).to(dev)
    state = torch.load(Path(runs) / config['name'] / 'trained_model.pt', map_location=dev)
    model.load_state_dict(state['model'])
    model.eval()
    if model.jump_mode == 'on':
        model.jump.apply, model.jump.ramp = True, 1.0
    model.config = config
    return model

def available_models(arms=ARMS, runs=RUNS, cfg=CFG, dev=None):
    '''{arm: model} for every arm with a checkpoint; the rest are skipped with a note.'''
    out = {}
    for arm in arms:
        ckpt = Path(runs) / ARMS[arm] / 'trained_model.pt'
        if ckpt.exists():
            out[arm] = load_model(arm, runs, cfg, dev)
        else:
            print(f'skipping {arm}: no checkpoint at {ckpt}')
    return out

# ======================================================================================
# Data
# ======================================================================================

class Data:
    '''The built file: grid, constants, splits. Cases are read one at a time (case()), ~48 MB each.'''

    def __init__(self, path=DATA, model_cfg=None):
        self.path = Path(path)
        with h5py.File(self.path, 'r') as f:
            self.x, self.y, self.t = f['grid/x'][()], f['grid/y'][()], f['grid/t'][()]
            a = f.attrs
            self.g, self.p_offset = float(a['g']), float(a['p_offset'])
            self.rho_l, self.rho_g, self.sigma = float(a['rho_liquid']), float(a['rho_gas']), float(a['sigma'])
            self.ood_edge = float(a['ood_edge']) if 'ood_edge' in a else None
            self.splits = {s: [int(i) for i in f[f'splits/{s}'][()]] for s in f['splits']}
        self.dx = float(self.x[1] - self.x[0])
        self.shape = (len(self.x), len(self.y))
        if model_cfg is None:
            with open(CFG / 'free' / 'model_config.yaml') as f:
                model_cfg = yaml.safe_load(f)
        shape, ext, _ = domain(model_cfg)
        self.xy_cell = grid_coords(self.x, self.y, shape, ext)              # [Nx*Ny, 2] in x~

    def case(self, sim):
        '''One case by simulation id: W [S, Nx, Ny, 4], alpha [S, Nx, Ny], classes [S, Nx, Ny], logvis [2],
        t_breakup (snapshot index, -1 never).'''
        with h5py.File(self.path, 'r') as f:
            g = f[f'cases/{sim:03d}']
            return {'sim': sim, 'W': g['W'][()], 'alpha': g['alpha'][()], 'classes': g['classes'][()],
                    'logvis': np.asarray(g.attrs['logvis'], np.float32), 't_breakup': int(g.attrs['t_breakup_idx'])}

    def logvis(self, sim):
        with h5py.File(self.path, 'r') as f:
            return np.asarray(f[f'cases/{sim:03d}'].attrs['logvis'], np.float32)

    def mid_case(self, split):
        '''The case of the split at the median log10 nu1.'''
        ids = self.splits[split]
        nu1 = [self.logvis(i)[0] for i in ids]
        return ids[int(np.argsort(nu1)[len(ids) // 2])]

    def alpha_from_rho(self, rho):
        return np.clip((self.rho_l - rho) / (self.rho_l - self.rho_g), 0, 1)

    def p_dyn(self, p):
        '''p + rho_l g y - p_offset: p_rgh in the liquid (the stored p is the real pressure + p_offset), so the
        hydrostatic ramp (~1960 Pa over the box) drops out and the flow-induced part (tens of Pa) shows.'''
        return p + self.rho_l * self.g * self.y - self.p_offset

# ======================================================================================
# One step and rollouts
# ======================================================================================

@torch.no_grad
def step(model, W, logvis, xy_cell):
    '''One model step on every cell. W [B, Nx, Ny, 4] (torch, SI), logvis [B, 2] ->
    W [B, Nx, Ny, 4], gas [B, Nx, Ny] (the blend's gas fraction; None in the baseline), labels [B, Nx, Ny]
    (advected zones; None in the baseline), jump (the hooks dict, or None).'''
    B, Nx, Ny, _ = W.shape
    out = predict(model, W, logvis, xy_cell, full_points(B, Nx * Ny, W.device))
    level = out['weights'].shape[-1] > 1
    return {'W': out['W'].view(B, Nx, Ny, 4),
            'gas': out['weights'][:, 1].view(B, Nx, Ny) if level else None,
            'labels': out['labels'].view(B, Nx, Ny) if level else None,
            'jump': out['jump']}

def to_dev(a, dev):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)

def rollout_iter(model, W0, logvis, xy_cell, n_steps):
    '''Rollout of B cases from W0 [B, Nx, Ny, 4] (numpy) on the model's own output. Yields, for n = 1 .. n_steps,
    (n, step dict) with torch tensors on the model's device. A case that goes non-finite stays non-finite.'''
    dev = xy_cell.device
    W, lv = to_dev(W0, dev), to_dev(logvis, dev)
    for n in range(1, n_steps + 1):
        s = step(model, W, lv, xy_cell)
        W = s['W']
        yield n, s

def rollout(model, data, case, n_steps=None):
    '''One case from t = 0 -> W [S, Nx, Ny, 4] and gas [S, Nx, Ny] (numpy; snapshot 0 is the reference input,
    gas is alpha from rho in the baseline).'''
    xy = data.xy_cell.to(next(model.parameters()).device)
    S = (n_steps or len(data.t) - 1) + 1
    W = np.empty((S,) + case['W'].shape[1:], np.float32)
    gas = np.empty(W.shape[:-1], np.float32)
    W[0], gas[0] = case['W'][0], case['alpha'][0]
    for n, s in rollout_iter(model, case['W'][None, 0], case['logvis'][None], xy, S - 1):
        W[n] = s['W'][0].cpu().numpy()
        gas[n] = s['gas'][0].cpu().numpy() if s['gas'] is not None else data.alpha_from_rho(W[n, ..., 0])
    return W, gas

def onestep(model, data, case, batch=4):
    '''Teacher-forced: snapshot n predicted from the reference at n - 1 -> W, gas as rollout (snapshot 0 the
    reference).'''
    xy = data.xy_cell.to(next(model.parameters()).device)
    S = len(case['W'])
    W = np.empty_like(case['W'])
    gas = np.empty(W.shape[:-1], np.float32)
    W[0], gas[0] = case['W'][0], case['alpha'][0]
    for n0 in range(0, S - 1, batch):
        ns = list(range(n0, min(n0 + batch, S - 1)))
        s = step(model, to_dev(case['W'][ns], xy.device), to_dev(np.repeat(case['logvis'][None], len(ns), 0), xy.device), xy)
        Wn = s['W'].cpu().numpy()
        for k, n in enumerate(ns):
            W[n + 1] = Wn[k]
            gas[n + 1] = s['gas'][k].cpu().numpy() if s['gas'] is not None else data.alpha_from_rho(Wn[k, ..., 0])
    return W, gas

# ======================================================================================
# Cuts and bubble measures
# ======================================================================================

def column(F, x, x0):
    '''F [..., Nx, Ny] along y at x = x0 (linear between the two nearest columns) -> [..., Ny].'''
    f = np.clip((x0 - x[0]) / (x[1] - x[0]), 0, len(x) - 1)
    i = min(int(np.floor(f)), len(x) - 2)
    w = f - i
    return (1 - w) * F[..., i, :] + w * F[..., i + 1, :]

def row(F, y, y0):
    '''F [Nx, Ny] along x at y = y0 (linear between the two nearest rows) -> [Nx].'''
    f = np.clip((y0 - y[0]) / (y[1] - y[0]), 0, len(y) - 1)
    j = min(int(np.floor(f)), len(y) - 2)
    w = f - j
    return (1 - w) * F[:, j] + w * F[:, j + 1]

def centroid(alpha, x, y):
    '''Gas centroid (x_c, y_c) of alpha [..., Nx, Ny] (m) and the gas area (m^2).'''
    dx = x[1] - x[0]
    area = alpha.sum((-2, -1))
    xc = (alpha * x[:, None]).sum((-2, -1)) / np.maximum(area, 1e-12)
    yc = (alpha * y[None, :]).sum((-2, -1)) / np.maximum(area, 1e-12)
    return xc, yc, area * dx * dx