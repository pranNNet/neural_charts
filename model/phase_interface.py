import torch
from torch.func import jvp

from model.geometry import clamp_box

# ======================================================================================
# Jump conditions at the gas-liquid interface (the multiphase analogue of shock_interface.py)
#
# Two immiscible incompressible fluids, n from the gas into the liquid, kappa = div n (1/R for a circle):
#   s = v.n                                            the interface moves with the fluid (no mass crosses it)
#   [v] = 0                                            both components
#   p_g - p_l = sigma kappa - 2 (mu_l - mu_g) dv_n/dn  normal-stress balance
# The tangential-stress condition (on the shear rate) and rho are left free.
# checks/interface_law.py on the data: median |residual| 2.1 Pa for the full law, 11.9 Pa for sigma kappa alone,
# 15.4 Pa for [p] = 0. Above mu_l ~ 2.5 Pa s the viscous term is larger than sigma kappa.
#
# A rule is a class with three methods, called by NeuralChart2D.jump_step:
#   speed(W_d, W_j, n)                      normal front speed along n from the input states on both sides
#   front_terms(phi_fn, frame, logvis)      per band point terms taken on the t_n front, before advection
#   constrain(W_regions, idx, d, j, frame, s, fields_at, terms)   the constraint at t_n+1, and the hooks
# To add a rule: write such a class and add it to JUMP_RULES.
#
# Units: W = (rho, u, v, p) in the units of the built file (SI, p in Pa with the preprocessing offset; the offset
# cancels in p_g - p_l). Lengths in the model are x~ = 2x/Lx, so a derivative in x~ is multiplied by 2/Lx to get
# one per metre.
# ======================================================================================

LIQUID, GAS = 0, 1                  # zone indices, the preprocessing's class table

def taper_weight(dist: torch.Tensor, width: float, taper: float) -> torch.Tensor:
    """1 for dist <= width, cosine down to 0 over the next `taper`, 0 beyond."""
    r = ((dist - width) / taper).clamp(0, 1)
    return 0.5 * (1 + torch.cos(torch.pi * r))

def vn(W, n):
    """Normal velocity v.n [M] of states W [M, 4] along n [M, 2]."""
    return (W[:, 1:-1] * n).sum(-1)

def curvature(phi_fn, u, gas: int = GAS, liquid: int = LIQUID) -> torch.Tensor:
    """kappa = div n [P] at points u [P, 2], per x~, detached. psi = phi_gas - phi_liquid, n = -grad psi / |grad psi|
    (gas -> liquid). Holds for any level-set function, not only a distance:
        kappa = -(psi_xx psi_y^2 - 2 psi_x psi_y psi_xy + psi_yy psi_x^2) / |grad psi|^3
    The Hessian is double autograd through the geometry net (smooth: Fourier features and SiLU)."""
    with torch.enable_grad():
        u = u.detach().requires_grad_(True)
        phi = phi_fn(u)
        psi = phi[:, gas] - phi[:, liquid]
        g = torch.autograd.grad(psi.sum(), u, create_graph=True)[0]               # (psi_x, psi_y)
        hx = torch.autograd.grad(g[:, 0].sum(), u, retain_graph=True)[0]         # (psi_xx, psi_xy)
        hy = torch.autograd.grad(g[:, 1].sum(), u)[0]                            # (psi_yx, psi_yy)
    px, py = g[:, 0].detach(), g[:, 1].detach()
    num = hx[:, 0] * py ** 2 - 2 * px * py * hx[:, 1] + hy[:, 1] * px ** 2
    return -num / (px ** 2 + py ** 2).clamp_min(1e-12) ** 1.5

class PhaseInterface:
    """Gas-liquid interface. Every band front is the interface (K = 2: no test, nothing to misclassify).

    Constraint (jump_mode on), at each band point within reach of the front at t_n+1:
      1. Read the gas zone's field at x_foot - side_offset n and the liquid zone's at x_foot + side_offset n
         (n gas -> liquid), past the smeared alpha band, and extrapolate each to the interface:
         W(foot) = W(read) -/+ side_offset dW/dn, the slope by forward-mode autograd along n (one JVP, detached).
         Comparing at the reads instead would bias [p] by rho_l g 2 side_offset n_y (~20 Pa, more than sigma kappa).
      2. Targets for the gas zone at the foot: v_g = v_l, p_g = p_l + dp, with dp from physics.jump.pressure:
             zero           0
             sigma_kappa    sigma kappa
             normal_stress  sigma kappa - 2 (mu_l - mu_g) dv_n/dn
         kappa from the level sets on the t_n front (curvature, clamped to 1/(2 dx), detached); dv_n/dn from the
         liquid zone's slope at its read (the same JVP, detached); mu = rho 10^logvis per case.
      3. Only the gas zone moves (as RH moves only the zone behind a shock): the liquid fills ~90% of the domain and
         is the better fit. Its field at the point is shifted by the offset that puts it on the target at the foot,
         weighted by taper_weight(dist), at band points on both sides (the cut-cell blend uses it on both):
             v += (v_T - v_g) w,   p *= (p_T / p_g)^w,   rho unchanged
    The targets come from the liquid zone's field at t_n+1 and from the geometry, never from the blended output.
    apply=False (free arm): fronts still move with s = v.n, nothing else is computed.
    cfg: pressure, sigma, rho_liquid, rho_gas, side_offset, width, taper, dx (x~), ext, Lx; optional dp_max (Pa),
    extrap_max {v: m/s, p: Pa}.
    Localfield (2026-11-03): the liquid targets (its value at the foot and dp) are detached, so the liquid field is
    not trained through its own target; the extrapolation step side_offset * dW/dn is bounded by extrap_max;
    `ramp` (0..1, set by the train loop) scales w, so the constraint can be switched on gradually in stage 3.
    """

    LAWS = ('zero', 'sigma_kappa', 'normal_stress')

    def __init__(self, cfg: dict, apply: bool = True):
        self.cfg, self.apply = cfg, apply
        self.ramp = 1.0                                   # set by train/trainloop.py during the stage 3 ramp
        self.law = cfg.get('pressure', 'normal_stress').lower()
        assert self.law in self.LAWS, f"physics.jump.pressure must be one of {self.LAWS}"
        self.per_m = 2 / cfg['Lx']                        # d/dx~ -> d/dx
        self.kappa_max = 1 / (2 * cfg['dx'])              # ⚑ guess: against kinks in a learned phi (x~)

    def speed(self, W_d, W_j, n):
        return 0.5 * (vn(W_d, n) + vn(W_j, n))

    def front_terms(self, phi_fn, frame, logvis=None) -> dict:
        """kappa [P] (1/m) on the t_n front, and mu [P, 2] = (mu_l, mu_g) from logvis [P, 2] (log10 nu_l, nu_gas).
        Empty in the free arm and for the zero law."""
        terms = {}
        if not self.apply or self.law == 'zero':
            return terms
        k = curvature(phi_fn, frame['x_foot'])
        terms['kappa'] = k.clamp(-self.kappa_max, self.kappa_max) * self.per_m
        if self.law == 'normal_stress':
            assert logvis is not None, "the normal_stress law needs the case's logvis in forward"
            rho = logvis.new_tensor([self.cfg['rho_liquid'], self.cfg['rho_gas']])
            terms['mu'] = rho * 10 ** logvis
        return terms

    def constrain(self, W_regions, idx, d, j, frame, s, fields_at, terms):
        """W_regions [N, K, F]; band points idx [P] with own zone d, neighbour j, frame and speed s at t_n+1;
        fields_at(u, rows) -> [len(u), K, F] zone fields at u with the latents of rows; terms from front_terms
        (same P points). Returns (W_regions, hooks)."""
        cfg, P = self.cfg, len(idx)
        w = taper_weight(frame['dist'], cfg['width'], cfg['taper']) * self.ramp
        hooks = {'idx': idx, 'zone': d, 'neighbour': j, 'dist': frame['dist'], 'n': frame['n'], 's': s,
                 'x_foot': frame['x_foot'], 'kind': torch.full_like(d, int(self.apply)), 'w': w * self.apply}
        if not self.apply or P == 0:
            return W_regions, hooks

        # 1. reads past the band on each side, and their slopes along n (gas -> liquid)
        L = cfg['side_offset']
        n = torch.where((d == GAS)[:, None], frame['n'], -frame['n'])
        u = clamp_box(torch.cat([frame['x_foot'] - L * n, frame['x_foot'] + L * n]), cfg['ext'])   # gas, liquid
        rows, nn2 = idx.repeat(2), n.repeat(2, 1)
        W_side = fields_at(u, rows)                                                  # [2P, K, F]
        with torch.no_grad():
            dW = jvp(lambda v: fields_at(v, rows), (u.detach(),), (nn2,))[1]        # d/dn per x~
        q = torch.arange(P, device=idx.device)
        W_g, W_l = W_side[q, GAS], W_side[P + q, LIQUID].detach()                   # liquid: a target only
        step = L * dW
        em = cfg.get('extrap_max')
        if em:                                            # ⚑ bound the extrapolation (u, v and p; rho is not used)
            cap = step.new_tensor([float('inf'), em['v'], em['v'], em['p']])
            step = torch.maximum(torch.minimum(step, cap), -cap)
        W_g = W_g + step[q, GAS]                                                     # at the foot
        W_l = W_l - step[P + q, LIQUID]

        # 2. jump in p across the interface, and the gas zone's targets at the foot
        dp = W_l.new_zeros(P)
        dvn_dn = vn(dW[P + q, LIQUID], n) * self.per_m                              # 1/s
        if self.law != 'zero':
            dp = dp + cfg['sigma'] * terms['kappa']
        if self.law == 'normal_stress':
            mu = terms['mu']
            dp = dp - 2 * (mu[:, 0] - mu[:, 1]) * dvn_dn
        dp_raw = dp
        if cfg.get('dp_max'):                            # ⚑ safety bound (Pa); hooks['dp_clamped'] says how often it bites
            dp = dp.clamp(-cfg['dp_max'], cfg['dp_max'])
        p_T = (W_l[:, -1] + dp).clamp_min(1e-6)

        # 3. shift the gas zone's field at the point onto the target at the foot
        delta = torch.cat([torch.zeros_like(W_g[:, :1]),
                           W_l[:, 1:-1] - W_g[:, 1:-1],
                           torch.log(p_T / W_g[:, -1].clamp_min(1e-6))[:, None]], dim=-1) * w[:, None]
        corr = W_regions.new_zeros(W_regions.shape).index_put((idx, torch.full_like(idx, GAS)), delta)
        W_regions = torch.cat([W_regions[..., :1],
                               W_regions[..., 1:-1] + corr[..., 1:-1],
                               W_regions[..., -1:] * torch.exp(corr[..., -1:])], dim=-1)

        hooks.update(W_gas=W_g, W_liq=W_l, dp=dp, dp_raw=dp_raw, dvn_dn=dvn_dn,
                     dp_clamped=(dp_raw != dp).float().mean(), **terms)
        return W_regions, hooks

JUMP_RULES = {'phase': PhaseInterface}