import torch
import torch.nn.functional as F

from model.neural_chart import input_grid

from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

# ======================================================================================
# Inputs
# ======================================================================================

def to_grid(W):
    '''W [B, Nx, Ny, C] as stored -> [B, C, Nx, Ny], the layout of W_grid in the model.'''
    return W.permute(0, 3, 1, 2)

def model_input(W, logvis):
    '''The model's input [B, 6, Nx, Ny] from W [B, Nx, Ny, 4] as stored: rho, u, v, p and the case's two log10 nu
    (logvis [B, 2]) as constant fields. LOCAL: both CNNs see this; the jump layer reads the first 4 channels.'''
    return input_grid(to_grid(W), logvis)

def full_points(B, n_cells, device):
    '''Every cell of B snapshots, in the sample_points format (weights 1).'''
    return {'idx': torch.arange(n_cells, device=device).expand(B, n_cells), 'w_pt': torch.ones(B, n_cells, device=device)}

def gather(F_, idx):
    '''F_ [B, Nx, Ny, ...] -> [B, P, ...] at the flat cell indices idx [B, P] (i*Ny + j).'''
    B = F_.shape[0]
    F_ = F_.reshape(B, -1, *F_.shape[3:])
    return F_.gather(1, idx.view(B, -1, *[1] * (F_.dim() - 2)).expand(-1, -1, *F_.shape[2:]))

def predict(model, W_in, logvis, xy_cell, pts):
    '''One step from W_in [B, Nx, Ny, 4] at the cells pts['idx'] [B, P]. -> the model's output dict ([B*P, ...]).'''
    B, P = pts['idx'].shape
    x = xy_cell[pts['idx'].reshape(-1)]
    group = torch.arange(B, device=x.device).repeat_interleave(P)
    return model(x, model_input(W_in, logvis), group, logvis)

def make_scheduler(optimizer, steps, lr_min, warmup=0):
    '''Linear warmup (from 1% of lr) then cosine to lr_min, over `steps` optimizer steps. warmup is capped at
    steps // 10, so short runs (--epochs) still get a cosine phase.'''
    warmup = min(warmup, steps // 10)
    cos = CosineAnnealingLR(optimizer, max(steps - warmup, 1), eta_min=lr_min)
    if warmup == 0:
        return cos
    return SequentialLR(optimizer, [LinearLR(optimizer, 0.01, 1.0, warmup), cos], [warmup])

# ======================================================================================
# Losses
# ======================================================================================

def _pair_logs(a, b):
    '''log P(same zone) and log P(different zones) for neighbour pairs with log zone weights a, b [..., K].'''
    K = a.shape[-1]
    pair = a[..., :, None] + b[..., None, :]                                   # [..., K, K]
    log_same = pair.diagonal(dim1=-2, dim2=-1).logsumexp(-1)
    eye = torch.eye(K, dtype=torch.bool, device=pair.device)
    log_diff = pair.masked_fill(eye, float('-inf')).logsumexp((-2, -1))
    return log_same, log_diff

def _face_pairs(logw, dim):
    return _pair_logs(logw.narrow(dim, 0, logw.shape[dim] - 1), logw.narrow(dim, 1, logw.shape[dim] - 1))

def boundary_loss(phi, flags_x, flags_y):
    '''Raw zone scores phi [B*Nx*Ny, K]; face flags along x [B, Nx-1, Ny] and y [B, Nx, Ny-1] (1 at a 0.5 crossing
    of the gas fraction). One mean over every smooth face, one over every jump face.'''
    B, Nx, Ny = flags_y.shape[0], flags_y.shape[1], flags_x.shape[2]
    logw = torch.log_softmax(phi.view(B, Nx, Ny, -1), dim=-1)
    same_x, diff_x = _face_pairs(logw, 1)
    same_y, diff_y = _face_pairs(logw, 2)
    smooth = -torch.cat([same_x[flags_x == 0], same_y[flags_y == 0]]).mean()
    jump = -torch.cat([diff_x[flags_x == 1], diff_y[flags_y == 1]]).mean()
    return smooth + jump, smooth, jump

def class_ce(phi, classes):
    '''CE of the raw zone scores against the classes [B, Nx, Ny] (-1, the VOF band, ignored).'''
    return F.cross_entropy(phi, classes.reshape(-1), ignore_index=-1)

def geometry_loss(model, batch, xy_cell, lambda_ce):
    '''Stage 1: lambda_ce * CE on the classes + boundary loss on the flags, both at t_n, every cell.
    LOCAL GEOMETRY: no encoder; the geometry reads W^n (6 channels) through LevelSetsNet's conv features.'''
    B = batch['W_in'].shape[0]
    x = xy_cell.repeat(B, 1)
    group = torch.arange(B, device=x.device).repeat_interleave(len(xy_cell))
    phi = model.geometry(x, model_input(batch['W_in'], batch['logvis']), group)
    ce = class_ce(phi, batch['classes'][:, 0])
    bnd, smooth, jump = boundary_loss(phi, batch['flags_x'][:, 0], batch['flags_y'][:, 0])
    return lambda_ce * ce + bnd, {'ce': ce, 'smooth': smooth, 'jump': jump, 'phi': phi}

def cell_L1(out, batch, pts, w_std):
    '''L1 at t_n+1, each variable divided by its training std w_std [4] (the model's w_std[:4]), averaged over
    the 4 variables, weighted by pts['w_pt'] so a sampled batch stays an unbiased full-grid average.'''
    target = gather(batch['W_out'], pts['idx'])                                # [B, P, 4]
    err = ((out['W'].view_as(target) - target).abs() / w_std).mean(-1)         # [B, P]
    return (pts['w_pt'] * err).mean()

def alpha_L1(out, batch, pts):
    '''L1 between the model's gas fraction (cut-cell weights, out['weights'][:, 1]) and the data's alpha at t_n+1.
    A data loss: the file stores the cell-average gas fraction. None in the one-region arm (no zones).'''
    if out['weights'].shape[-1] < 2:
        return None
    a = gather(batch['alpha'], pts['idx'])                                     # [B, P]
    return (pts['w_pt'] * (out['weights'][:, 1].view_as(a) - a).abs()).mean()

def front_loss(out, batch):
    '''CE on the classes + boundary loss on the flags, on the scores at t_n and the advected ones at t_n+1, every cell.'''
    return sum(class_ce(phi, batch['classes'][:, i]) + boundary_loss(phi, batch['flags_x'][:, i], batch['flags_y'][:, i])[0]
               for i, phi in enumerate((out['phi_hat_now'], out['phi_hat'])))

# ======================================================================================
# Point subsampling (stages 2 and 3)
# ======================================================================================

def sample_points(flags_x, flags_y, n_points, near=3, frac_near=0.5):
    '''
    Draw n_points cells per snapshot as n_points / 4 blocks of 2 x 2 cells, so every sampled cell comes with its x and
    y neighbours and the boundary loss still has faces. frac_near of the blocks are drawn from blocks within `near`
    cells of a flagged face (the interface) at n or n+1, the rest uniformly; each block carries the weight
    1 / (N_blocks q), so weighted means are unbiased block averages of the full grid.
    flags_x [B, 2, Nx-1, Ny], flags_y [B, 2, Nx, Ny-1].
    Returns idx [B, P] (flat cell index i*Ny + j; cells of a block in the order (0,0), (0,1), (1,0), (1,1)),
    w [B, nb] per block, w_pt [B, P] per point, and the block origins i, j [B, nb].
    '''
    B, Nx, Ny = flags_y.shape[0], flags_y.shape[-2], flags_x.shape[-1]
    nb, Nb = n_points // 4, (Nx - 1) * (Ny - 1)

    jx, jy = (flags_x == 1).any(1), (flags_y == 1).any(1)
    m = torch.zeros(B, Nx, Ny, dtype=torch.bool, device=flags_x.device)
    m[:, :-1] |= jx; m[:, 1:] |= jx; m[:, :, :-1] |= jy; m[:, :, 1:] |= jy
    m = F.max_pool2d(m.float()[:, None], 2 * near + 1, 1, near)[:, 0] > 0
    blk = (m[:, :-1, :-1] | m[:, :-1, 1:] | m[:, 1:, :-1] | m[:, 1:, 1:]).reshape(B, -1).float()

    n_near = blk.sum(1, keepdim=True)
    f = frac_near * (n_near > 0).float()
    q = (1 - f) / Nb + f * blk / n_near.clamp(min=1)
    k = torch.multinomial(q, nb, replacement=True)
    w = 1 / (Nb * q.gather(1, k))
    i, j = k // (Ny - 1), k % (Ny - 1)
    idx = torch.stack([(i + a) * Ny + (j + b) for a in (0, 1) for b in (0, 1)], -1).reshape(B, -1)
    return {'idx': idx, 'w': w, 'w_pt': w.repeat_interleave(4, dim=1), 'i': i, 'j': j}

def front_loss_sampled(out, batch, pts):
    '''front_loss on the sampled blocks: weighted CE on the classes, and the boundary loss on the 4 faces inside
    each block (2 normal to x, 2 normal to y), at n and n+1.'''
    classes, flags_x, flags_y = batch['classes'], batch['flags_x'], batch['flags_y']
    B, nb = pts['w'].shape
    i, j, Ny = pts['i'], pts['j'], classes.shape[-1]
    loss = 0
    for t, phi in enumerate((out['phi_hat_now'], out['phi_hat'])):
        cls = classes[:, t].reshape(B, -1).gather(1, pts['idx'])
        ce = F.cross_entropy(phi, cls.reshape(-1).clamp(min=0), reduction='none').view(B, -1)
        wc = pts['w_pt'] * (cls >= 0)
        ce = (wc * ce).sum() / wc.sum().clamp(min=1e-12)

        logw = torch.log_softmax(phi, -1).view(B, nb, 2, 2, -1)                        # [B, nb, a, b, K]
        same_x, diff_x = _pair_logs(logw[:, :, 0], logw[:, :, 1])                      # faces (i, j+b)|(i+1, j+b)
        same_y, diff_y = _pair_logs(logw[:, :, :, 0], logw[:, :, :, 1])                # faces (i+a, j)|(i+a, j+1)
        fx = torch.stack([flags_x[:, t].reshape(B, -1).gather(1, i * Ny + j + b) for b in (0, 1)], -1)
        fy = torch.stack([flags_y[:, t].reshape(B, -1).gather(1, (i + a) * (Ny - 1) + j) for a in (0, 1)], -1)
        same, diff, fl = torch.cat([same_x, same_y], -1), torch.cat([diff_x, diff_y], -1), torch.cat([fx, fy], -1)
        w = pts['w'][..., None].expand_as(fl)
        smooth = -(w * same)[fl == 0].sum() / w[fl == 0].sum().clamp(min=1e-12)
        jump = -(w * diff)[fl == 1].sum() / w[fl == 1].sum().clamp(min=1e-12)
        loss = loss + ce + smooth + jump
    return loss

# ======================================================================================
# Validation (every cell)
# ======================================================================================

def misclass_counts(phi, classes, post, acc):
    '''Adds to acc the wrong / total cells (class >= 0) before and after breakup. phi [B*Nx*Ny, K],
    classes [B, Nx, Ny], post [B] (bool).'''
    wrong = (phi.argmax(-1).view_as(classes) != classes) & (classes >= 0)
    for name, sel in (('pre', ~post), ('post', post)):
        acc[f'wrong_{name}'] = acc.get(f'wrong_{name}', 0) + wrong[sel].sum().item()
        acc[f'cells_{name}'] = acc.get(f'cells_{name}', 0) + (classes[sel] >= 0).sum().item()

def finish(acc, n):
    '''Means from validate's sums. misclass_pre / _post are nan when no snapshot falls on that side.'''
    out = {k[4:]: v / n for k, v in acc.items() if k.startswith('sum_')}
    for name in ('pre', 'post'):
        if f'cells_{name}' in acc:
            out[f'misclass_{name}'] = acc[f'wrong_{name}'] / acc[f'cells_{name}'] if acc[f'cells_{name}'] else float('nan')
    return out

@torch.no_grad
def validate_geometry(model, loader, xy_cell, lambda_ce):
    '''Stage 1 on the val pairs: the stage 1 loss, and misclassification at t_n before and after breakup.'''
    acc, n = {}, 0
    for batch in loader:
        batch = {k: v.to(xy_cell.device) for k, v in batch.items()}
        loss, parts = geometry_loss(model, batch, xy_cell, lambda_ce)
        acc['sum_loss'] = acc.get('sum_loss', 0) + loss.item()
        misclass_counts(parts['phi'], batch['classes'][:, 0], batch['post'][:, 0], acc)
        n += 1
    return finish(acc, n)

@torch.no_grad
def validate(model, loader, xy_cell):
    '''One-step metrics on every cell of the val pairs:
        L1          normalized L1 (the training loss, the checkpoint criterion)
        L1_away     the same on cells outside the VOF band (class >= 0 at n+1)
        L1_band     the same on the band cells (class -1 at n+1)
        L1_rho .. L1_p   plain L1 per variable, in SI
        alpha       L1 of the gas fraction against alpha (level-set arm only)
        misclass_pre / _post   advected zones at n+1 against the classes, before / after breakup'''
    w_std = model.w_std.view(-1)[:4]
    acc, n = {}, 0
    for batch in loader:
        batch = {k: v.to(xy_cell.device) for k, v in batch.items()}
        B = batch['W_in'].shape[0]
        pts = full_points(B, len(xy_cell), xy_cell.device)
        out = predict(model, batch['W_in'], batch['logvis'], xy_cell, pts)
        target = batch['W_out'].reshape(B, -1, 4)
        err = (out['W'].view_as(target) - target).abs()                         # [B, P, 4] SI
        e = (err / w_std).mean(-1)
        band = (batch['classes'][:, 1] < 0).reshape(B, -1)
        vals = {'L1': e.mean(), 'L1_away': e[~band].mean(), 'L1_band': e[band].mean() if band.any() else e.new_tensor(0.)}
        vals.update({f'L1_{v}': err[..., i].mean() for i, v in enumerate(('rho', 'u', 'v', 'p'))})
        a = alpha_L1(out, batch, pts)
        if a is not None:
            vals['alpha'] = a
            misclass_counts(out['phi_hat'], batch['classes'][:, 1], batch['post'][:, 1], acc)
        for k, v in vals.items():
            acc[f'sum_{k}'] = acc.get(f'sum_{k}', 0) + v.item()
        n += 1
    return finish(acc, n)

# ======================================================================================
# Arms
# ======================================================================================

def geo_net(model):
    '''The geometry net, or None in the one-region arm (architecture.ablation.geometry = none).'''
    return model.LevelSetsNet if model.geo_mode == 'levelset' else None