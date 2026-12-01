import torch
import torch.nn as nn

from model.features import FeatureCNN

# ======================================================================================
# Geometry net (LOCAL GEOMETRY): raw zone scores phi [N, K] from the input field near each point.
# A point's zone is the argmax
# ======================================================================================

class LevelSetsNet(nn.Module):
    '''
    Local level sets: raw zone scores phi(u) from the input field near u.
        - features: FeatureCNN on the standardized W(t_n) -> feat_grid [B, N_feat, Nx, Ny] (+-8 cells with 4 layers
          of kernel 5). The model standardizes (NeuralChart2D.w_mean / w_std, shared with FieldNet's CNN).
        - net: INR MLP on f(u) [P, N_feat], the features read at u (sample_grid in neural_chart.py, bilinear) -> phi [P, K].
    No x~, no Fourier features, no latent: the same weights at every x, so phi depends only on W near u.
    '''

    def __init__(self, N_channels, N_out,
                 conv_channels = [32, 32, 32], N_feat = 32, kernel = 5,
                 hidden_layers = [128, 128, 128],
                 act = nn.SiLU):
        super().__init__()

        self.features = FeatureCNN(N_channels, conv_channels, N_feat, kernel, act)

        # INR head on the local features
        dims = [N_feat] + hidden_layers + [N_out]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims) - 2:
                layers.append(act())
        self.net = nn.Sequential(*layers)

        # ⚑ He init, zero bias, as in the CNN
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity = 'relu')
                nn.init.zeros_(m.bias)

    def feat_grid(self, W_std):
        """Standardized input [B, C, Nx, Ny] -> feat_grid [B, N_feat, Nx, Ny]. Once per step."""
        return self.features(W_std)

    def forward(self, f):
        """f [P, N_feat] features read at the query points -> phi [P, K]."""
        return self.net(f)

# ======================================================================================
# Domain: a box scaled by one length, so normals and distances stay physical
#   x~ = 2x/Lx - 1 in [-1, 1],  y~ = 2y/Lx - Ly/Lx in [-Ly/Lx, Ly/Lx]   (ext = [1, Ly/Lx])
#   Square cells (Lx/Nx = Ly/Ny), so the cell size is dx = 2/Nx on both axes
# ======================================================================================

def domain(config):
    """-> (grid [Nx, Ny], ext [1, Ly/Lx], dx) from architecture.N_grid and physics.scaling."""
    Nx, Ny = config['architecture']['N_grid']
    Lx, Ly = config['physics']['scaling']['Lx'], config['physics']['scaling']['Ly']
    assert abs(Lx / Nx - Ly / Ny) < 1e-9 * Lx, "cells must be square"
    return [Nx, Ny], [1.0, Ly / Lx], 2 / Nx

def cell_centres(shape, ext, device=None):
    """Cell centres in x~ [Nx*Ny, 2]; row i*Ny + j is cell (i, j), x along the first axis."""
    cx = ext[0] * (-1 + (2 * torch.arange(shape[0], device=device) + 1) / shape[0])
    cy = ext[1] * (-1 + (2 * torch.arange(shape[1], device=device) + 1) / shape[1])
    return torch.stack(torch.meshgrid(cx, cy, indexing='ij'), -1).view(-1, 2)

def clamp_box(u, ext):
    """Clamp points u [P, 2] into the box [-ext, ext]."""
    hi = u.new_tensor(ext)
    return torch.maximum(torch.minimum(u, hi), -hi)

# ======================================================================================
# Front frame (physics-agnostic: depends only on the level sets)
# ======================================================================================

def newton_step(phi_fn, u, d, j, create_graph: bool = False):
    """One Newton step on psi = phi_d - phi_j from u [P, 2] toward psi = 0. Returns (foot, n, |grad psi|),
    n the unit normal from d toward j at u. Detached unless create_graph."""
    with torch.enable_grad():
        u = u.detach().requires_grad_(True)
        phi = phi_fn(u)
        psi = (phi.gather(1, d[:, None]) - phi.gather(1, j[:, None])).squeeze(1)
        grad = torch.autograd.grad(psi.sum(), u, create_graph=create_graph)[0]     # [P, 2]
    norm = grad.norm(dim=-1).clamp_min(1e-12)
    n = -grad / norm[:, None]
    foot = u.detach() + (psi / norm)[:, None] * n
    return (foot, n, norm) if create_graph else (foot.detach(), n.detach(), norm.detach())

def front_frame(phi_fn, x, d, j, create_graph: bool = False, steps: int = 8, start=None) -> dict:
    """Frame of each point's nearest front: the front between its own zone d and zone j.

    x [P, 2] (space only); d, j [P]. psi = phi_d - phi_j is >= 0 in d and 0 on the front.
    The foot is found by `steps` Newton steps on psi from x; only the last carries the graph (in 1D, 3 steps left
    the foot ~3 cells off for band points ~11 cells out; 8 removed it).
    Returns per point:
        dist    distance to the front along n, (x_foot - x).n                    [P]
        n       unit normal from d toward j at the foot                          [P, 2]
        norm    psi(x) / dist, so a change of psi at x converts to a change of dist (|grad psi| on the front)  [P]
        x_foot  front point                                                      [P, 2]
    The only place distances come from: the raw scores phi are not distances.
    create_graph=True when the geometry trains; otherwise the outputs are detached.
    start [P, 2]: begin Newton there instead of at x (jump_step passes front_distances' feet with steps=1, so the
    band frame is the one the label check accepted, plus one step that carries the graph).
    """
    x = x.detach()
    foot = x if start is None else start.detach()
    for _ in range(steps - 1):
        foot = newton_step(phi_fn, foot, d, j)[0]
    foot, n, slope = newton_step(phi_fn, foot, d, j, create_graph)
    dist = ((foot - x) * n).sum(-1)
    with torch.set_grad_enabled(create_graph):
        phi = phi_fn(x)
    psi = (phi.gather(1, d[:, None]) - phi.gather(1, j[:, None])).squeeze(1)
    # detached: only converts a shift to a psi change; its gradient has 1/dist^2 and blows up near the front
    norm = torch.where(dist.abs() > 1e-9, psi / torch.where(dist.abs() > 1e-9, dist, 1.0), slope).detach()
    frame = {'dist': dist, 'n': n, 'norm': norm, 'x_foot': foot}
    if not create_graph:
        frame = {k: v.detach() for k, v in frame.items()}
    return frame

def front_distances(phi_fn, x, z, d, offset: float, ext, steps: int = 8, return_feet: bool = False):
    """Distance from each point to the front between its own zone d and every other zone k, from front_frame.
    A front counts only if it is there: zone d wins at x_foot - offset*n and zone k at x_foot + offset*n.
    phi_fn(u, z) -> phi; x [P, 2], z [P, .], d [P] -> [P, K], inf at k = d and where no front. Detached.
    LOCAL GEOMETRY: z is each point's row in W_grid as [P, 1] (NeuralChart2D.geo_phi), not a latent.
    One front_frame call per other zone (one call for K = 2).
    return_feet: also return the feet [P, K, 2] (x where there is no front), to reuse instead of a second Newton
    solve. A second solve is not the same solve: where |grad phi| is ~0 (uniform input far from the bubble, or past
    the outer cell centres, where the bilinear read is clamped) Newton is chaotic, and a different batch size or
    TF32 can send the same point elsewhere, with n = 0 (cut_fraction then gives 0/0)."""
    P, K = len(d), phi_fn(x[:1], z[:1]).shape[-1]
    dist = x.new_full((P, K), float('inf'))
    feet = x.detach()[:, None, :].repeat(1, K, 1)
    for k in range(K):
        s = torch.nonzero(d != k).squeeze(1)
        if len(s) == 0:
            continue
        zs, ds = z[s], d[s]
        fr = front_frame(lambda u: phi_fn(u, zs), x[s], ds, torch.full_like(ds, k), steps=steps)
        v = clamp_box(torch.cat([fr['x_foot'] - offset * fr['n'], fr['x_foot'] + offset * fr['n']]), ext)
        with torch.no_grad():
            lab = phi_fn(v, zs.detach().repeat(2, 1)).argmax(-1)
        there = (lab[:len(s)] == ds) & (lab[len(s):] == k)
        dist[s, k] = torch.where(there, fr['dist'], dist[s, k])
        feet[s, k] = torch.where(there[:, None], fr['x_foot'], feet[s, k])
    return (dist, feet) if return_feet else dist

def advect(frame, d, j, s, dt_x: float, reach: float):
    """Move each band point's front one time step: by s * dt_x along n (x~), s [P] in field units along n.

    The point stays put; its distance to the front grows by the shift. A point the front passed over
    (new dist < 0) changes owner: d and j swap, and n, dist and s flip sign, so the frame is again seen
    from the owner. Returns (frame, d, j, s, flipped); frame['shift'] is the shift along the time-n normal.
    """
    s = s.clamp(-reach / dt_x, reach / dt_x)     # ⚑ front moves at most width + taper per step (bounds s in rollouts)
    shift = s * dt_x
    dist = frame['dist'] + shift
    flipped = dist < 0
    sign = 1 - 2 * flipped.to(dist)               # -1 where the owner changed
    frame = {'dist': sign * dist, 'n': sign[:, None] * frame['n'], 'norm': frame['norm'],
             'x_foot': frame['x_foot'] + shift[:, None] * frame['n'], 'shift': shift}
    return frame, torch.where(flipped, j, d), torch.where(flipped, d, j), sign * s, flipped

def advect_scores(phi, idx, d, j, dpsi):
    """phi at t_n+1: at band points idx (time-n zones d, j), psi = phi_d - phi_j grows by dpsi,
    split evenly between the two scores. Use dpsi = shift * norm, so that the new owner matches advect's
    `flipped` exactly. Out of place; other points and zones are unchanged."""
    return phi + torch.zeros_like(phi).index_put((idx, d), dpsi / 2).index_put((idx, j), -dpsi / 2)

def cut_fraction(dist, n, h):
    """Fraction of a square cell (side h, centred on the point) on the near side of a straight front at
    distance dist [P] along the unit normal n [P, 2]: the area where n.x <= dist (the standard VOF line-to-area
    formula). 0.5 at dist = 0, 1 once the front is clear of the cell. Differentiable in dist and n."""
    a = n.abs().max(-1).values * h
    b = (n.abs().min(-1).values * h).clamp_min(1e-3 * h)       # a front along a grid line: tilt it by 1e-3
    s = dist + 0.5 * (a + b)                                   # distance from the far corner
    R2 = lambda v: v.clamp_min(0) ** 2
    return ((R2(s) - R2(s - a) - R2(s - b) + R2(s - a - b)) / (2 * a * b)).clamp(0, 1)