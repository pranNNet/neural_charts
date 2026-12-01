import torch
import torch.nn as nn
import torch.nn.functional as F

from model.geometry import (LevelSetsNet, front_frame, front_distances, advect, advect_scores,
                            domain, clamp_box, cut_fraction)
from model.region import FieldNet, positive_clamp
from model.phase_interface import JUMP_RULES

def sample_grid(W_grid, rows, u, ext):
    """Input field at (x~, y~) points u [P, 2] of batch rows [P], bilinear between cell centres and clamped to the
    edge cells. W_grid [B, C, Nx, Ny], x along the first axis; ext the box half-widths -> [P, C]."""
    def index(v, N, e):
        f = ((v / e + 1) * N / 2 - 0.5).clamp(0, N - 1)               # continuous cell index
        i0 = f.floor().long().clamp(max = N - 2)
        return i0, (f - i0)[:, None]
    i0, wx = index(u[:, 0], W_grid.shape[-2], ext[0])
    j0, wy = index(u[:, 1], W_grid.shape[-1], ext[1])
    W = lambda i, j: W_grid[rows, :, i, j]
    return ((1 - wx) * ((1 - wy) * W(i0, j0) + wy * W(i0, j0 + 1))
            + wx * ((1 - wy) * W(i0 + 1, j0) + wy * W(i0 + 1, j0 + 1)))

def sample_grid_bspline(G, rows, u, ext):
    """Feature grid G [B, C, Nx, Ny] read at points u [P, 2] of rows [P] with the uniform cubic B-spline on the
    4 x 4 cell centres around u (indices clamped to the edge cells, the cell-index clamp as in sample_grid) -> [P, C].
    C2 in u: grad phi and kappa are continuous (the bilinear read is only C0, so grad phi jumps on every grid line,
    PLAN.md C1, C2). Not interpolating: at a cell centre it gives (G[i-1] + 4 G[i] + G[i+1]) / 6 per axis, which
    is fine for learned features. Reproduces linear fields exactly."""
    def taps(v, N, e):
        f = ((v / e + 1) * N / 2 - 0.5).clamp(0, N - 1)               # continuous cell index
        i = f.detach().floor()
        t = (f - i)[:, None]                                         # [P, 1], gradient flows through f
        w = torch.cat([(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3], -1) / 6
        idx = (i.long()[:, None] + torch.arange(-1, 3, device=v.device)).clamp(0, N - 1)
        return idx, w                                                # [P, 4] each
    ix, wx = taps(u[:, 0], G.shape[-2], ext[0])
    jy, wy = taps(u[:, 1], G.shape[-1], ext[1])
    T = G[rows[:, None, None], :, ix[:, :, None], jy[:, None, :]]    # [P, 4, 4, C]
    return torch.einsum('pa,pb,pabc->pc', wx, wy, T)

def cell_offset(u, shape, ext):
    """delta = (u - nearest cell centre) / dx in [-0.5, 0.5]^2, per axis. u [P, 2] in x~ -> [P, 2]. LOCAL FIELDS:
    the FieldNet trunk input, which only matters at off-grid reads (0 at every cell centre)."""
    N, e = u.new_tensor(shape), u.new_tensor(ext)
    f = (u / e + 1) * N / 2 - 0.5                                    # continuous cell index per axis
    return f - f.round()

def input_grid(W, logvis):
    """The CNN input [B, 6, Nx, Ny]: the primitives W [B, 4, Nx, Ny] and the two log10 nu of each row
    (logvis [B, 2]) as constant fields. NeuralChart2D.forward reads the primitives back as W_grid[:, :4]."""
    B, _, Nx, Ny = W.shape
    return torch.cat([W, logvis[:, :, None, None].to(W).expand(B, 2, Nx, Ny)], dim=1)

# ======================================================================================
# Step map W(t_n) -> W(t_n+1):  GEOMETRY -> FIELD -> JUMP (speed, advect, constrain) -> BLEND (cut cell)
# The jump condition is the one physics piece: physics.jump.rule picks a rule from model/phase_interface.py
# ======================================================================================

class NeuralChart2D(nn.Module):

    def __init__(self, config: dict):
        super().__init__()
        arch, abl = config['architecture'], config['architecture']['ablation']
        geo_cfg, field_cfg, phys = config['geometry'], config['field'], config['physics']

        self.geo_mode = abl['geometry'].lower()            # levelset | none (one-region baseline)
        self.jump_mode = abl['jump_mode'].lower()          # on | free (fronts move with the rule's speed, no constraint)
        self.head = abl['head']                            # softplus | linear (positivity ablation)
        assert self.geo_mode in ('levelset', 'none') and self.jump_mode in ('on', 'free')
        assert self.head in ('softplus', 'linear')

        self.grid_shape, self.ext, self.dx = domain(config)
        # output scales: the heads give O(1) numbers, W = w_scale * head is in SI (rho ~1000, p ~2000-4000 Pa).
        # A pure scale, no shift, so softplus keeps rho, p > 0 and phase_interface stays in SI
        sc = phys['scaling']
        self.register_buffer('w_scale', torch.tensor([sc['rho_ref']] + [sc['u_ref']] * 2 + [sc['p_ref']]),
                             persistent=False)

        # LOCAL FIELDS: one standardization of the CNN input (rho, u, v, p, log10 nu1, log10 nu2) for both CNNs,
        # set once from the training data (train loop); saved with the checkpoint
        C_in = arch.get('input_channels', 6)
        self.register_buffer('w_mean', torch.zeros(C_in, 1, 1))
        self.register_buffer('w_std', torch.ones(C_in, 1, 1))
        self.feat_grid = None              # geometry features [B, N_feat, Nx, Ny], set once per step
        self.g_grid = None                 # field features [B, C_f, Nx, Ny], set once per step

        # FIELD: the same local FieldNet in every arm; K = 1, N_e = 1 in the one-region baseline
        f, fcnn = field_cfg['fieldnet'], field_cfg['feature_cnn']
        one = self.geo_mode == 'none'
        self.FieldNet = FieldNet(N_channels = C_in,
                                 N_regions = 1 if one else f['regions'],
                                 N_e_field = 1 if one else f['N_e'],
                                 hidden_layers = f['hidden_layers'],
                                 N_out = f['field_output'],
                                 N_bases = f['n_bases'],
                                 N_in = 2,
                                 conv_channels = fcnn['conv_channels'],
                                 N_feat = fcnn['N_feat'],
                                 kernel = fcnn['kernel'])
        if one:
            self.LevelSetsNet = None
            return

        gcnn = geo_cfg['feature_cnn']
        self.LevelSetsNet = LevelSetsNet(N_channels = C_in,
                                         N_out = geo_cfg['geometrynet']['phi_output'],
                                         conv_channels = gcnn['conv_channels'],
                                         N_feat = gcnn['N_feat'],
                                         kernel = gcnn['kernel'],
                                         hidden_layers = geo_cfg['geometrynet']['hidden_layers'])
        self.geo_read = geo_cfg.get('read', 'bilinear').lower()     # bilinear | bspline: how geo_phi reads feat_grid
        assert self.geo_read in ('bilinear', 'bspline')
        self._read_geo = sample_grid if self.geo_read == 'bilinear' else sample_grid_bspline

        # JUMP: the rule gets physics.constants, .jump and .fronts in one dict, lengths converted from cells to x~
        cfg = {**phys.get('constants', {}), **phys['jump'], **phys['fronts']}
        for key in ('side_offset', 'width', 'taper'):      # plateau read distance, full strength, cosine taper
            cfg[key] = cfg[key] * self.dx
        cfg.update(ext=self.ext, dx=self.dx, Lx=phys['scaling']['Lx'])
        assert cfg['width'] >= cfg['side_offset'] and cfg['taper'] > 0, "pin point must lie inside width"
        self.jump = JUMP_RULES[cfg['rule'].lower()](cfg, apply = self.jump_mode == 'on')
        self.dt_x = 2 * phys['time']['dt'] / phys['scaling']['Lx']       # x~ per unit speed per step

    def standardize(self, W_in):
        return (W_in.to(torch.float32) - self.w_mean) / self.w_std

    def set_features(self, W_in):
        """The conv features of the CNN input W_in [B, 6, Nx, Ny], once per step: g_grid for the fields and, in the
        level-set arm, feat_grid for the geometry. Every geo_phi / field_at call reads them."""
        W_std = self.standardize(W_in)
        self.g_grid = self.FieldNet.feat_grid(W_std)
        self.feat_grid = self.LevelSetsNet.feat_grid(W_std) if self.LevelSetsNet is not None else None

    def geo_phi(self, u, rows):
        """u [P, 2] in x~, rows [P] or [P, 1] each point's row in the input -> raw scores phi [P, K].
        phi = LevelSetsNet(f(u)), f the features at u, bilinear between cell centres or a cubic B-spline
        (geometry.read): the gradient in u (Newton normals, kappa) flows through the interpolation. Needs set_features (or geometry) first. front_distances passes
        rows as [P, 1], in the place of the old per-point z_geo."""
        return self.LevelSetsNet(self._read_geo(self.feat_grid, rows.reshape(-1).long(), u, self.ext))

    def heads_fn(self, h):
        return (positive_clamp(h) if self.head == 'softplus' else h) * self.w_scale

    def field_at(self, u, rows, use_delta=True):
        """Every zone's field W_regions [P, K, 4] at u [P, 2] of input rows [P], heads applied. Needs set_features.
        use_delta=False feeds delta = 0 to the trunk, so W depends on u only through the bilinear read of g. The jump
        rule's reads use that: every training point is a cell centre (delta = 0), so nothing trains dW/d(delta), and
        through it the JVP slopes of the constraint ran away (main arm, stage 2: L1_p ~1e7). With delta = 0 a slope
        is a cell-to-cell difference of g, which the data trains."""
        g = sample_grid(self.g_grid, rows.reshape(-1).long(), u, self.ext)
        delta = cell_offset(u, self.grid_shape, self.ext) if use_delta else torch.zeros_like(u)
        return self.heads_fn(self.FieldNet(delta, g))

    def geometry(self, x, W_in, group):
        """GEOMETRY at t_n: phi [N, K] from the CNN input W_in [B, 6, Nx, Ny] (group [N] each point's row), detached
        unless the geometry trains. Used alone in stage 1: runs only the geometry CNN."""
        train_geo = torch.is_grad_enabled() and any(p.requires_grad for p in self.LevelSetsNet.parameters())
        self.feat_grid = self.LevelSetsNet.feat_grid(self.standardize(W_in))
        phi = self.geo_phi(x, group)
        return phi if train_geo else phi.detach()

    def jump_step(self, x, rows, phi, W_regions, W_grid, train_geo, logvis=None):
        """Band points get their front frame at t_n and the front speed from the input field; fronts and scores are
        advected to t_n+1, where the jump rule constrains the zone fields. LOCAL: each point's row in the input
        (rows [N]) takes the place of the latents. W_grid [B, 4, Nx, Ny], the primitives. Returns
        (W_regions, jump, phi_next)."""
        cfg = self.jump.cfg
        reach = cfg['width'] + cfg['taper']
        d = phi.detach().argmax(dim=-1)                                    # own zone

        # j: the zone across the nearest front that is there. A front moves at most reach per step, so points
        # within 2 reach at t_n can be within reach at t_n+1
        dist_all, feet = front_distances(self.geo_phi, x, rows[:, None], d, cfg['side_offset'], self.ext,
                                         return_feet=True)
        near, zones = dist_all.topk(2, dim=-1, largest=False)
        j = zones[:, 0]
        idx = torch.nonzero(near[:, 0] <= 2 * reach).squeeze(1)
        # the band frame: one Newton step from the foot front_distances found and checked (not a fresh solve,
        # which can land elsewhere, see front_distances); that step carries the graph when the geometry trains
        frame = front_frame(lambda u: self.geo_phi(u, rows[idx]), x[idx], d[idx], j[idx], train_geo,
                            steps=1, start=feet[idx, j[idx]])
        ok = frame['n'].detach().norm(dim=-1) > 0.5            # safety: drop points whose normal degenerated
        if not ok.all():
            idx, frame = idx[ok], {k: v[ok] for k, v in frame.items()}
        rows_band = rows[idx]
        phi_band = lambda u: self.geo_phi(u, rows_band)
        terms = self.jump.front_terms(phi_band, frame, None if logvis is None else logvis[rows[idx]])

        # input states at t_n on both sides of the front (reads only: no gradient through where they sit)
        P = len(idx)
        step = cfg['side_offset'] * frame['n']
        u = clamp_box(torch.cat([frame['x_foot'] - step, frame['x_foot'] + step]), self.ext).detach()
        W_in = sample_grid(W_grid, rows[idx].repeat(2), u, self.ext)
        W_in_d, W_in_j = W_in[:P], W_in[P:]

        # speed, then advect the fronts and the scores to t_n+1
        s = self.jump.speed(W_in_d, W_in_j, frame['n'])
        frame_next, d_next, j_next, s_next, flipped = advect(frame, d[idx], j[idx], s, self.dt_x, reach)
        phi_next = advect_scores(phi, idx, d[idx], j[idx], frame_next['shift'] * frame['norm'])

        # constrain band points within reach at t_n+1, not at a junction (2nd-nearest front within reach)
        junction = near[idx, 1] <= reach
        keep = (frame_next['dist'].detach() <= reach) & ~junction
        W_regions, jump = self.jump.constrain(W_regions, idx[keep], d_next[keep], j_next[keep],
                                              {k: v[keep] for k, v in frame_next.items()}, s_next[keep],
                                              lambda v, r: self.field_at(v, rows[r], use_delta=False),
                                              {k: v[keep] for k, v in terms.items()})
        jump.update(flipped=flipped[keep], junction_frac=junction.float().mean())
        return W_regions, jump, phi_next

    def forward(self, x, W_grid, group, logvis=None) -> dict:
        '''
        x [N, 2]          cell centres in x~ (geometry.domain scaling), where W at t_n+1 is predicted
        W_grid            [B, 6, Nx, Ny] the CNN input at t_n (input_grid): rho, u, v, p and the two log10 nu as
                          constant fields. Both CNNs run once on it; everything else reads their features locally.
                          The jump layer reads only the primitives, W_grid[:, :4] (phase_interface reads p last)
        group             [N] each point's row in W_grid
        logvis            [B, 2] per row: (log10 nu_liquid, log10 nu_gas). Read only by the constrained arm's
                          normal_stress law (mu = rho 10^logvis); None takes it from W_grid[:, 4:, 0, 0]

        Returns, at t_n+1 unless marked:
        W [N, 4], W_regions [N, K, 4] (every zone's field), labels [N], phi_hat (advected scores),
        phi_hat_now (scores at t_n), weights [N, K] (the blend: one-hot, or the two zones' area fractions in a
        cell the front cuts; weights[:, 1] is the gas fraction to compare with the data's alpha),
        jump (per band point hooks, see PhaseInterface.constrain)
        '''
        N = x.shape[0]
        self.set_features(W_grid)

        if self.geo_mode == 'none':                        # one-region baseline: the same local FieldNet, K = 1
            W_regions = self.field_at(x, group)
            return {'W': W_regions[:, 0], 'W_regions': W_regions, 'labels': x.new_zeros(N, dtype=torch.long),
                    'phi_hat': None, 'phi_hat_now': None, 'weights': x.new_ones(N, 1), 'jump': None}

        if logvis is None and W_grid.shape[1] >= 6:
            logvis = W_grid[:, 4:6, 0, 0]
        train_geo = torch.is_grad_enabled() and any(p.requires_grad for p in self.LevelSetsNet.parameters())
        phi_now = self.geo_phi(x, group)                   # GEOMETRY at t_n
        phi_now = phi_now if train_geo else phi_now.detach()
        W_regions = self.field_at(x, group)                # FIELD at t_n+1
        W_regions, jump, phi = self.jump_step(x, group, phi_now, W_regions, W_grid[:, :4], train_geo, logvis)  # JUMP

        # BLEND: hard on the advected scores, except in cells the front cuts, which get the two zones mixed by
        # area fraction (the data are cell averages: rho is exactly the alpha-weighted mix). The fraction comes
        # from the front frame at t_n+1, so it is fixed geometry, not a learned width; cells at a junction stay hard
        labels = phi.argmax(dim=-1)
        weights = F.one_hot(labels, phi.shape[-1]).to(W_regions)
        idx, d, j = jump['idx'], jump['zone'], jump['neighbour']
        f = cut_fraction(jump['dist'], jump['n'], self.dx)
        w_band = W_regions.new_zeros(len(idx), phi.shape[-1])
        q = torch.arange(len(idx), device=idx.device)
        w_band = w_band.index_put((q, d), f).index_put((q, j), 1 - f)
        weights = weights.index_copy(0, idx, w_band)
        W = (weights.unsqueeze(-1) * W_regions).sum(dim=1)
        return {'W': W, 'W_regions': W_regions, 'labels': labels, 'phi_hat': phi, 'phi_hat_now': phi_now,
                'weights': weights, 'jump': jump}