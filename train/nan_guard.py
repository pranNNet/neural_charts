'''
NaN guard for the training loop (from training-2d/nan_guard.py; localfield: no encoder state).
trainloop.py calls bad_step after clip_grad_norm_ and before optimizer.step(), in every stage.

What it does: when the loss or the total grad norm is not finite, it saves everything needed to redo that exact
step (the noisy W_in actually fed in, the sampled points, the batch, x_cell, and the model / optimizer
state, which optimizer.step() has not touched yet) to DUMP_DIR, prints one line, and returns True so the loop
skips the step. (training-2d/replay_nan.py was written for neural-chart-2d; it needs the bubble's imports to replay these dumps.) Only the first MAX_DUMPS bad steps are saved
(~100 MB each at batch 64); later ones are still skipped and counted.
'''
import os
import torch

DUMP_DIR = 'results/nan_dumps'
MAX_DUMPS = 3
_count = {'bad': 0}


def _cpu(v):
    if torch.is_tensor(v):
        return v.detach().cpu()
    if isinstance(v, dict):
        return {k: _cpu(x) for k, x in v.items()}
    return v


def bad_step(loss, grad_norm, step, stage, model, optimizer, batch, W_in, pts, x_cell, writer=None):
    '''True if this step is non-finite (and it was saved, up to MAX_DUMPS). Call after clip_grad_norm_, before optimizer.step().'''
    loss_ok, grad_ok = bool(torch.isfinite(loss)), bool(torch.isfinite(grad_norm))
    if loss_ok and grad_ok:
        return False

    _count['bad'] += 1
    what = 'loss' if not loss_ok else 'gradient (loss finite)'
    msg = f'*** NaN guard: {stage} step {step}: non-finite {what}, loss {loss.item():.4g}, grad norm {grad_norm.item():.4g}; step skipped (#{_count["bad"]})'

    if _count['bad'] <= MAX_DUMPS:
        os.makedirs(DUMP_DIR, exist_ok=True)
        path = os.path.join(DUMP_DIR, f'{stage}_step{step}.pt')
        torch.save({'stage': stage, 'step': step, 'loss': loss.item(), 'grad_norm': grad_norm.item(),
                    'W_in': _cpu(W_in), 'pts': _cpu(pts), 'batch': _cpu(batch), 'x_cell': _cpu(x_cell),
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict()}, path)
        msg += f', saved to {path}'
    print(msg, flush=True)
    if writer is not None:
        writer.add_scalar(f'{stage}/skipped_steps', _count['bad'], step)
    return True
