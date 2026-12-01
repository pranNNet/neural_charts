'''
2D field animations of the rising bubble, one per model: the model's fields (bottom row) under the reference
(top row), over t = 0 to 3 s. Columns: alpha (from rho, the same for every arm and exact for the data), u, v, and
p + rho_l g y - p_offset (p_rgh in the liquid, so the hydrostatic ramp drops out). The reference's alpha = 0.5
contour is drawn on the model's alpha map. Colour scales are fixed per column from the reference over the whole
run, so a model that drifts saturates instead of rescaling the reference.

    python -m evaluation.animate --model main                    (median-nu1 case of test_id and test_ood, rollout)
    python -m evaluation.animate --model main free baseline      (one animation per model)
    python -m evaluation.animate                                 (every model with a checkpoint)
    python -m evaluation.animate --model free --split val --sim 17
    python -m evaluation.animate --model main --split test_ood --all
    python -m evaluation.animate --model main --mode onestep     (each frame predicted from the reference one step back)

Rollout: from the reference at t = 0, each step fed the model's own output (60 steps).
Output: results/evaluation/animations/<model>_<split>_<sim>_<mode>.mp4 (needs ffmpeg; falls back to a .gif).
'''

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import animation

import evaluation.helper as H

COLS = (('alpha', 'gas fraction α'), ('u', 'u (m/s)'), ('v', 'v (m/s)'), ('pd', 'p + ρ_l g y − p_off (Pa)'))

def fields(data, W):
    '''The plotted fields [S, Nx, Ny] of a state sequence W [S, Nx, Ny, 4].'''
    return {'alpha': data.alpha_from_rho(W[..., 0]), 'u': W[..., 1], 'v': W[..., 2], 'pd': data.p_dyn(W[..., 3])}

def scale(var, ref):
    '''(cmap, vmin, vmax) from the reference over every frame.'''
    if var == 'alpha':
        return 'Blues', 0.0, 1.0
    if var in ('u', 'v'):
        m = float(np.nanpercentile(np.abs(ref), 99.5)) or 1e-3
        return 'RdBu_r', -m, m
    lo, hi = (float(q) for q in np.nanpercentile(ref, [0.5, 99.5]))
    return 'viridis', lo, hi if hi > lo else lo + 1.0

def save(anim, path, fps):
    try:
        anim.save(path, writer=animation.FFMpegWriter(fps=fps), dpi=110)
    except (FileNotFoundError, RuntimeError):
        path = path.with_suffix('.gif')
        anim.save(path, writer=animation.PillowWriter(fps=fps), dpi=80)
    print(f'saved {path}')

def predict_case(model, data, case, mode):
    W = (H.rollout if mode == 'rollout' else H.onestep)(model, data, case)[0]
    bad = ~np.isfinite(W).all((1, 2, 3))
    if bad.any():
        n = int(np.argmax(bad))
        print(f'  non-finite from snapshot {n} (t = {data.t[n]:.2f} s) on; those cells show blank')
    return W

def animate_model(arm, W_model, data, case, mode='rollout', fps=8, out=None):
    out = Path(out or H.OUT / 'animations')
    out.mkdir(parents=True, exist_ok=True)
    ref, mod = fields(data, case['W']), fields(data, W_model)
    ext = (data.x[0] - data.dx / 2, data.x[-1] + data.dx / 2, data.y[0] - data.dx / 2, data.y[-1] + data.dx / 2)
    X, Y = np.meshgrid(data.x, data.y, indexing='ij')

    fig, axes = plt.subplots(2, len(COLS), figsize=(2.9 * len(COLS), 10.5), squeeze=False)
    ims = []
    for c, (var, label) in enumerate(COLS):
        cmap, lo, hi = scale(var, ref[var])
        for r, (F, who) in enumerate(((ref, 'reference (VOF)'), (mod, H.LABELS[arm]))):
            ax = axes[r, c]
            im = ax.imshow(F[var][0].T, origin='lower', extent=ext, cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
            ims.append((im, F[var]))
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(who, fontsize=10)
        fig.colorbar(im, ax=axes[:, c].tolist(), orientation='horizontal', fraction=0.035, pad=0.02, label=label)
    title = fig.suptitle('')
    contour = {}
    tb, lv = case['t_breakup'], case['logvis']

    def frame(j):
        for im, F in ims:
            im.set_data(F[j].T)
        if contour.get('c') is not None:
            contour['c'].remove()
        a = ref['alpha'][j]
        contour['c'] = (axes[1, 0].contour(X, Y, a, levels=[0.5], colors='C3', linewidths=0.9)
                        if a.min() < 0.5 < a.max() else None)
        post = tb >= 0 and j >= tb
        title.set_text(f'{H.LABELS[arm]}, {case["split"]} sim {case["sim"]:03d}: log10 ν1 = {lv[0]:.2f}, '
                       f'log10 ν2 = {lv[1]:.2f}\nt = {data.t[j]:.2f} s ({mode})' + ('   after breakup' if post else '')
                       + '      red: reference α = 0.5')
        return [im for im, _ in ims] + [title]

    anim = animation.FuncAnimation(fig, frame, frames=len(data.t), blit=False)
    save(anim, out / f'{arm}_{case["split"]}_{case["sim"]:03d}_{mode}.mp4', fps)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', nargs='*', choices=list(H.ARMS), help='one animation per model (default: every '
                    'model with a checkpoint)')
    ap.add_argument('--split', choices=H.SPLITS + ('train',), help='default: test_id and test_ood')
    ap.add_argument('--sim', type=int, nargs='*', help='simulation ids (default: the median-nu1 case of each split)')
    ap.add_argument('--all', action='store_true', help='every case of the split')
    ap.add_argument('--mode', choices=('rollout', 'onestep'), default='rollout')
    ap.add_argument('--fps', type=int, default=8)
    ap.add_argument('--data', default=str(H.DATA))
    ap.add_argument('--runs', default=str(H.RUNS), help='folder with <name>/trained_model.pt')
    ap.add_argument('--out', help='default results/evaluation/animations')
    a = ap.parse_args()

    data = H.Data(a.data)
    jobs = [(split, sim) for split in ([a.split] if a.split else ['test_id', 'test_ood'])
            if data.splits.get(split) for sim in (data.splits[split] if a.all else a.sim or [data.mid_case(split)])]
    for arm in a.model or list(H.ARMS):          # one model in memory at a time
        models = H.available_models([arm], a.runs)
        if not models:
            continue
        for split, sim in jobs:
            print(f'{arm}: {split} sim {sim:03d} ({a.mode})', flush=True)
            case = {**data.case(sim), 'split': split}
            animate_model(arm, predict_case(models[arm], data, case, a.mode), data, case, a.mode, a.fps, a.out)

if __name__ == '__main__':
    main()