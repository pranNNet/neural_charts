'''
Training loop for the localfield arms on the rising bubble: the neural-chart-2d-multiphase loop with the encoder
removed. Run from neural-chart-2d-localfield/:

    python -m train.trainloop --cfg free                 # configs/models_cfg/free/{model,train}_config.yaml
    python -m train.trainloop --cfg main                 # the constrained arm (jump_mode on, normal_stress)
    python -m train.trainloop --cfg baseline             # the one-region baseline (no stage 1)
    python -m train.trainloop --cfg free --max_cases 4 --epochs 2      # quick run

Stages:
    1  geometry        LevelSetsNet (its CNN included): CE on the classes + boundary loss on the flags at t_n, every cell
    2  field           FieldNet (its CNN included): normalized L1 at t_n+1 on sampled points; geometry frozen
    3  finetune        LevelSetsNet (geo_lr) + FieldNet (field_lr): L1 + lambda_ce (CE + boundary at n and n+1)
                       + lambda_alpha alpha L1
The baseline (architecture.ablation.geometry: none) runs stages 2 and 3 only, with the same epochs and lr.

Changes from the multiphase loop (LOCAL FIELDS, PLAN.md section 1):
  - no encoder, no latents: each CNN reads the 6-channel input (rho, u, v, p and the two log10 nu as constant
    fields, helper.model_input) and the model reads its features at each point
  - no geometry refit and no frozen z_geo copy: nothing is shared between the geometry and the fields any more
  - the input standardization lives in the model (model.w_mean / w_std [6]); the L1 divides by model.w_std[:4]
  - checkpoints hold {'model': ...} only
'''
from pathlib import Path
import os
import math
import yaml

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from model.neural_chart import NeuralChart2D
from model.geometry import domain
from train.dataset import PairDataset
from train.helper import (predict, make_scheduler, geometry_loss, cell_L1, alpha_L1, front_loss,
                          front_loss_sampled, sample_points, full_points, validate, validate_geometry, geo_net)
from train.nan_guard import bad_step

torch.backends.cuda.matmul.allow_tf32 = True
ROOT = Path(__file__).parent.parent

# ======================================================================================
# One stage: the shared loop (optimizer step, NaN guard, logging, validation, best checkpoint)
# ======================================================================================

def run_stage(tag, model, params, optimizer, scheduler, step_fn, train_loader, val_fn, select,
              epochs, config, writer, checkpoint, x_cell, min_epoch=0):
    '''
    step_fn(batch) -> (loss, logs, W_in, pts): the loss to minimize (without lambda_z), scalars to log, and what the
    NaN guard saves. val_fn() -> dict of val metrics; select is the key that picks the best checkpoint (lowest).
    Saves the incoming state first, so a checkpoint exists even if every val is NaN; reloads the best at the end.
    min_epoch: no best-checkpoint update before this epoch (the constrained arm's ramp); the last epoch always counts.
    '''
    misc = config['misc']
    every = misc.get('val_every', 10)
    os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
    save = lambda: torch.save({'model': model.state_dict()}, checkpoint)
    save()
    step, best = 0, math.inf
    print(f'Beginning {tag} ({epochs} epochs, {len(train_loader)} steps each)')
    for epoch in range(epochs):
        tot, n_ok = 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(misc['device']) for k, v in batch.items()}
            loss, logs, W_in, pts = step_fn(batch)
            total = loss

            optimizer.zero_grad(set_to_none=True)
            total.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, misc['grad_clip'])
            if bad_step(total, gn, step, tag, model, optimizer, batch, W_in, pts, x_cell, writer):
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
                continue
            optimizer.step()
            scheduler.step()

            if step % misc.get('log_every', 10) == 0:
                writer.add_scalar(f'{tag}/train_loss', loss.item(), step)
                writer.add_scalar(f'{tag}/grad_norm', gn.item(), step)
                writer.add_scalar(f'{tag}/lr', scheduler.get_last_lr()[0], step)
                for k, v in logs.items():
                    writer.add_scalar(f'{tag}/loss/{k}', float(v), step)
            tot, n_ok, step = tot + loss.item(), n_ok + 1, step + 1

        print(f'{tag} epoch {epoch + 1}: train loss {tot / max(n_ok, 1):.5f}', flush=True)
        jl = {k[5:]: v for k, v in logs.items() if k.startswith('jump/')}   # constrained arm, last step of the epoch
        if jl:
            print(f'{tag} epoch {epoch + 1} jump (last step): ' + ', '.join(f'{k} {v:.3g}' for k, v in jl.items()), flush=True)
        if (epoch + 1) % every == 0 or epoch + 1 == epochs:
            model.eval()
            val = val_fn()
            model.train()
            for k, v in val.items():
                writer.add_scalar(f'{tag}/val/{k}', v, step)
            print(f'{tag} VAL epoch {epoch + 1}: ' + ', '.join(f'{k} {v:.4g}' for k, v in val.items()), flush=True)
            if epoch + 1 >= min_epoch and val[select] < best:
                best = val[select]
                save()

    optimizer.zero_grad(set_to_none=True)
    state = torch.load(checkpoint, map_location=misc['device'])
    model.load_state_dict(state['model'])
    print(f'{tag} complete, best val {select} {best:.5g}\n')

def jump_logs(out):
    '''Constrained arm only: the size of the pressure jump and the liquid slope at the band, and how often dp_max
    bites. Empty otherwise.'''
    j = out.get('jump')
    if not j or 'dp' not in j or len(j['dp']) == 0:
        return {}
    dp, dv = j['dp_raw'].detach().abs(), j['dvn_dn'].detach().abs()
    return {'jump/dp_median': dp.median().item(), 'jump/dp_max': dp.max().item(),
            'jump/dvn_dn_median': dv.median().item(), 'jump/dvn_dn_max': dv.max().item(),
            'jump/dp_clamped': float(j['dp_clamped'])}

def draw_points(batch, config):
    '''The sampled cells for this batch (data.points_per_snapshot), or every cell when it is null.'''
    d = config['data']
    if not d.get('points_per_snapshot'):
        return None
    return sample_points(batch['flags_x'], batch['flags_y'], d['points_per_snapshot'],
                         near=d.get('near_cells', 3), frac_near=d.get('near_frac', 0.5))

# ======================================================================================
# Stages
# ======================================================================================

def train_geometry(model, loaders, x_cell, writer, config, checkpoint, tag='stage1'):
    '''Stage 1: LevelSetsNet, its CNN included.'''
    cfg = config['geometry']
    model.requires_grad_(False)
    model.LevelSetsNet.requires_grad_(True)
    params = list(model.LevelSetsNet.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg['lr'])
    scheduler = make_scheduler(optimizer, cfg['epochs'] * len(loaders[0]), cfg['lr_min'], cfg.get('warmup_steps', 0))

    def step_fn(batch):
        loss, parts = geometry_loss(model, batch, x_cell, cfg['lambda_ce'])
        return loss, {k: v.item() for k, v in parts.items() if k != 'phi'}, batch['W_in'], None

    run_stage(tag, model, params, optimizer, scheduler, step_fn, loaders[0],
              lambda: validate_geometry(model, loaders[1], x_cell, cfg['lambda_ce']), 'loss',
              cfg['epochs'], config, writer, checkpoint, x_cell)

def train_field(model, loaders, x_cell, writer, config, checkpoint, tag='stage2'):
    '''Stage 2: FieldNet (its CNN included) on the normalized L1; geometry frozen.
    The alpha loss is logged only: with the geometry frozen it has no gradient.
    Constrained arm: the constraint is off here unless field.constraint is true (untrained fields give noise slopes,
    and targets built from them wrecked the first main-arm runs); it comes on in stage 3.'''
    cfg = config['field']
    c = constraint(model)
    if c is not None:
        c.apply = bool(cfg.get('constraint', False))
        print(f'{tag}: interface constraint {"on" if c.apply else "off"}')
    model.requires_grad_(False)
    model.FieldNet.requires_grad_(True)
    params = list(model.FieldNet.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg['lr'])
    scheduler = make_scheduler(optimizer, cfg['epochs'] * len(loaders[0]), cfg['lr_min'], cfg.get('warmup_steps', 0))
    noise_std = config['misc']['noise_std']

    def step_fn(batch):
        w_std = model.w_std.view(-1)[:4]
        W_in = batch['W_in'] + noise_std * w_std * torch.randn_like(batch['W_in'])
        pts = draw_points(batch, config) or full_points(len(W_in), len(x_cell), x_cell.device)
        out = predict(model, W_in, batch['logvis'], x_cell, pts)
        loss = cell_L1(out, batch, pts, w_std)
        logs = {'L1': loss.item()}
        a = alpha_L1(out, batch, pts)
        if a is not None:
            logs['alpha'] = a.item()
        logs.update(jump_logs(out))
        return loss, logs, W_in, pts

    run_stage(tag, model, params, optimizer, scheduler, step_fn, loaders[0],
              lambda: validate(model, loaders[1], x_cell), 'L1', cfg['epochs'], config, writer, checkpoint, x_cell)

def constraint(model):
    '''The jump rule of a constrained arm (jump_mode on), or None.'''
    return model.jump if getattr(model, 'jump_mode', None) == 'on' else None

def finetune(model, loaders, x_cell, writer, config, checkpoint, tag='stage3'):
    '''Stage 3: geometry (geo_lr) and FieldNet (field_lr) together, CNNs included.
    Loss: L1 + lambda_ce * front loss (CE + boundary at n and on the advected scores at n+1) + lambda_alpha * alpha L1.
    Constrained arm: the constraint is on, its strength ramped linearly from 0 to 1 over the first
    finetune.constraint_ramp of the steps; no best checkpoint is taken before the ramp is done.'''
    cfg = config['finetune']
    c = constraint(model)
    n_steps = cfg['epochs'] * len(loaders[0])
    ramp_steps = int(cfg.get('constraint_ramp', 0.0) * n_steps) if c is not None else 0
    min_epoch = math.ceil(ramp_steps / len(loaders[0])) if ramp_steps else 0
    count = {'k': 0}
    if c is not None:
        c.apply = True
        c.ramp = 0.0 if ramp_steps else 1.0
        print(f'{tag}: interface constraint on, ramp over {ramp_steps} steps; best checkpoint from epoch {max(min_epoch, 1)}')
    model.requires_grad_(True)
    geo_params = list(geo_net(model).parameters()) if geo_net(model) is not None else []
    field_params = list(model.FieldNet.parameters())
    optimizer = torch.optim.Adam([{'params': geo_params, 'lr': cfg['geo_lr']},
                                  {'params': field_params, 'lr': cfg['field_lr']}])
    scheduler = make_scheduler(optimizer, cfg['epochs'] * len(loaders[0]), cfg['lr_min'], cfg.get('warmup_steps', 0))
    noise_std = config['misc']['noise_std']

    def step_fn(batch):
        if ramp_steps:
            count['k'] += 1
            c.ramp = min(1.0, count['k'] / ramp_steps)
        w_std = model.w_std.view(-1)[:4]
        W_in = batch['W_in'] + noise_std * w_std * torch.randn_like(batch['W_in'])
        sampled = draw_points(batch, config)
        pts = sampled or full_points(len(W_in), len(x_cell), x_cell.device)
        out = predict(model, W_in, batch['logvis'], x_cell, pts)
        l1 = cell_L1(out, batch, pts, w_std)
        loss, logs = l1, {'L1': l1.item()}
        if out['phi_hat'] is not None:                                  # level-set arm
            front = front_loss_sampled(out, batch, pts) if sampled else front_loss(out, batch)
            a = alpha_L1(out, batch, pts)
            loss = loss + cfg['lambda_ce'] * front + cfg.get('lambda_alpha', 0.0) * a
            logs.update(front=front.item(), alpha=a.item(), **jump_logs(out))
            if c is not None:
                logs['jump/ramp'] = c.ramp
        return loss, logs, W_in, pts

    run_stage(tag, model, geo_params + field_params, optimizer, scheduler, step_fn, loaders[0],
              lambda: validate(model, loaders[1], x_cell), 'L1', cfg['epochs'], config, writer, checkpoint, x_cell,
              min_epoch=min_epoch)
    if c is not None:
        c.ramp = 1.0

# ======================================================================================
# Master
# ======================================================================================

def build(model_cfg, device):
    '''The model from the model config. Its CNNs take 6 channels: rho, u, v, p, log10 nu1, log10 nu2.'''
    return NeuralChart2D(model_cfg).to(device)

def count_parameters(model):
    '''Total, and per module: the two CNNs and the INR parts. Printed by the train loop (PLAN.md D3-D6).'''
    n = lambda m: sum(p.numel() for p in m.parameters()) if m is not None else 0
    out = {'total': n(model), 'field_cnn': n(model.FieldNet.features)}
    out['field_inr'] = n(model.FieldNet) - out['field_cnn']
    if model.LevelSetsNet is not None:
        out['geo_cnn'] = n(model.LevelSetsNet.features)
        out['geo_inr'] = n(model.LevelSetsNet) - out['geo_cnn']
    return out

def train_bubble(model_cfg, train_cfg, log_dir=ROOT / 'logs',
                 device='cuda' if torch.cuda.is_available() else 'cpu', max_cases=None, epochs=None):
    '''max_cases, epochs: overrides for a quick run (cases per split; epochs of every stage).'''
    print(f'Using {device}\n')
    with open(model_cfg) as f:
        model_cfg = yaml.safe_load(f)
    with open(train_cfg) as f:
        train_cfg = yaml.safe_load(f)
    train_cfg['misc']['device'] = device
    if epochs is not None:
        for s in ('geometry', 'field', 'finetune'):
            if s in train_cfg:
                train_cfg[s]['epochs'] = epochs
        train_cfg['misc']['val_every'] = epochs
    baseline = model_cfg['architecture']['ablation']['geometry'] == 'none'

    savepth = os.path.join(train_cfg['path']['save_path'], model_cfg['name'])
    checkpth = os.path.join(savepth, 'checkpoint')
    os.makedirs(checkpth, exist_ok=True)

    # data: one-step pairs; validation on every val_stride-th pair, every cell
    shape, ext, _ = domain(model_cfg)
    d, sp = train_cfg['data'], train_cfg['split']
    max_cases = max_cases or d.get('max_cases')
    kw = dict(path=train_cfg['path']['data_path'], shape=shape, ext=ext, t0=d.get('t0', 0.0), max_cases=max_cases)
    train_ds = PairDataset(split='train', **kw)
    val_ds = PairDataset(split='val', stride=d.get('val_stride', 1), **kw)
    print(f'train: {train_ds.C} cases, {len(train_ds)} pairs; val: {val_ds.C} cases, {len(val_ds)} pairs')
    loaders = (DataLoader(train_ds, batch_size=sp['train']['batch_size'], shuffle=True, drop_last=True),
               DataLoader(val_ds, batch_size=sp['validate']['batch_size']))
    x_cell = train_ds.xy_cell.to(device)

    model = build(model_cfg, device)
    for k, v in train_ds.constants.items():                   # the model's SI constants must match the file's
        c = model_cfg['physics'].get('constants', {}).get(k)
        assert c is None or abs(c - v) < 1e-6 * abs(v), f'physics.constants.{k} = {c}, file has {v}'
    mean, std = train_ds.stats()                              # buffers: every checkpoint keeps them
    model.w_mean.copy_(mean.view_as(model.w_mean))
    model.w_std.copy_(std.view_as(model.w_std))
    print('input mean ' + ', '.join(f'{v:.4g}' for v in mean) + '\ninput std  ' + ', '.join(f'{v:.4g}' for v in std))
    print('parameters: ' + ', '.join(f'{k} {v:,}' for k, v in count_parameters(model).items()) + '\n')

    writer = SummaryWriter(os.path.join(log_dir, model_cfg['name']))
    args = (model, loaders, x_cell, writer, train_cfg)
    ck = lambda name: os.path.join(checkpth, name)

    if not baseline:
        train_geometry(*args, ck('stage1.pt'))
    train_field(*args, ck('stage2.pt'))
    finetune(*args, ck('stage3.pt'))
    writer.close()

    torch.save({'model': model.state_dict()}, os.path.join(savepth, 'trained_model.pt'))
    return model

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='free', help='folder under configs/models_cfg/ (free | main | baseline)')
    ap.add_argument('--max_cases', type=int, default=None, help='quick run: only the first N cases of each split')
    ap.add_argument('--epochs', type=int, default=None, help='quick run: epochs of every stage')
    a = ap.parse_args()
    cfg_dir = ROOT / 'configs' / 'models_cfg' / a.cfg
    train_bubble(cfg_dir / 'model_config.yaml', cfg_dir / 'train_config.yaml', max_cases=a.max_cases, epochs=a.epochs)