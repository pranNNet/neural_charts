import torch
import torch.nn as nn

from model.features import FeatureCNN

# ======================================================================================
# Region Embedding
# ======================================================================================

class RegionEmbedding(nn.Module):
    '''
    Region id -> e_k [dim]. Table [K, dim]: K = 2 (liquid, gas) for the bubble, K = 1 in the one-region baseline.
    '''

    def __init__(self, N_regions: int = 5,
                 dim: int = 8):
        super().__init__()

        self.table = nn.Embedding(N_regions, dim)
        self.register_buffer("ids", torch.arange(N_regions), persistent = False)

    def forward(self) -> torch.Tensor:
        """All K codes at once: [K, 8]. Same as self.table.weight, written as a lookup."""
        return self.table(self.ids)

def build_cond(z_field: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """z_field [N, C] (LOCAL FIELDS: g(x)), e [K, 8] -> cond [N, K, C + 8]. expand() is a view, no copy."""

    N, K = z_field.shape[0], e.shape[0]
    z = z_field.unsqueeze(1).expand(N, K, -1)        # [N, K, 32]: same z for every region
    ek = e.unsqueeze(0).expand(N, K, -1)             # [N, K, 8]:  same e_k for every point
    return torch.cat([z, ek], dim=-1)

# ======================================================================================
# FiLM
# ======================================================================================

class FiLMLayer(nn.Module):

    def __init__(self, N_in, N_features, N_z, N_e):
        super().__init__()

        self.layer = nn.Linear(N_in, N_features)
        self.hyper = nn.Linear(N_z + N_e, 2 * N_features) #creates (gamma, beta) for its own layer, based on encoding

        # initalize FiLM at identity (gamma = beta = 0)
            # but cannot initiate at 0 because then gradient will be zero at beginning
            # so we initialize only part of weights as default 
                # -> the end results at this beginning state will be identity, but gradients are non-zero

        with torch.no_grad():
            self.hyper.weight[:, N_z:].zero_()
            self.hyper.bias.zero_()

    def forward(self, x, cond):
        gamma, beta = self.hyper(cond).chunk(2, dim=-1)

        return nn.functional.silu((1+gamma) * self.layer(x) + beta)
 
# ======================================================================================
# FieldNet
# ======================================================================================

class FieldNet(nn.Module):
    '''
    Local shared bases (LOCAL FIELDS). A FieldFeatureCNN on the standardized W(t_n) gives g_grid [B, C_f, Nx, Ny]
    once per step; g(x) is g_grid read at x (sample_grid, bilinear). Then, as before but with local inputs:
        trunk  delta(x) -> FiLM layers conditioned on g(x) -> N_bases functions b_mc per output
        coeff  [g(x); e_k] -> a_kmc per region k
        W_kc(x) = sum_m a_kmc * b_mc(x)
    delta = (x - nearest cell centre) / dx in [-0.5, 0.5]^2, per axis (cell_offset in neural_chart.py): relative
    position, which matters only at off-grid reads (the jump layer's reads). No x~, no Fourier features, no latent.
    N_channels: CNN input channels (6 for the bubble), N_out: outputs (4: rho, u, v, p), N_in = 2 (delta).
    '''

    def __init__(self, N_channels, N_regions, N_e_field,
                 hidden_layers, N_out = 4, N_bases = 16, N_in = 2,
                 conv_channels = [48, 48, 48, 48, 48], N_feat = 32, kernel = 5):
        super().__init__()

        self.N_out, self.N_bases = N_out, N_bases

        self.features = FeatureCNN(N_channels, conv_channels, N_feat, kernel)    # FieldFeatureCNN
        self.embed = RegionEmbedding(N_regions, N_e_field)

        # trunk: FiLM on g(x) only (N_e = 0), runs once per point
        self.layers = nn.ModuleList(
            [FiLMLayer(N_in, hidden_layers[0], N_feat, 0)] +
            [FiLMLayer(N_features, N_features, N_feat, 0) for N_features in hidden_layers[1:]] +
            [nn.Linear(hidden_layers[-1], N_bases * N_out)]       # the bases b_mc(x)
        )

        # per-region coefficients a_kmc from [g(x); e_k]
        self.coeff = nn.Sequential(nn.Linear(N_feat + N_e_field, hidden_layers[-1]), nn.SiLU(),
                                   nn.Linear(hidden_layers[-1], N_bases * N_out))
        with torch.no_grad():
            self.coeff[-1].bias.fill_(1 / N_bases)       # ⚑ each region starts near the mean of the bases

    def feat_grid(self, W_std):
        """Standardized input [B, C, Nx, Ny] -> g_grid [B, C_f, Nx, Ny]. Once per step."""
        return self.features(W_std)

    def forward(self, delta, g, return_parts=False):
        """delta [N, 2] offset from the nearest cell centre in cells, g [N, C_f] local features -> [N, K, F].
        return_parts (evaluation hook, no parameters): also return the coefficients a [N, K, M, F] and the
        bases b [N, M, F]."""
        x = delta
        for layer in self.layers[0:-1]:
            x = layer(x, g)                                                # [N, H]

        N = x.shape[0]
        b = self.layers[-1](x).view(N, self.N_bases, self.N_out)                         # [N, M, F]
        e = self.embed()                                                   # [K, N_e]
        a = self.coeff(build_cond(g, e)).view(N, e.shape[0], self.N_bases, self.N_out)  # [N, K, M, F]
        W = torch.einsum('nkmf,nmf->nkf', a, b)                            # [N, K, F]
        return (W, a, b) if return_parts else W

def positive_clamp(R):

    # R = (rho, v_1..v_D, p): softplus on rho and p, velocity left free
    rho = nn.functional.softplus(R[..., :1])+1e-6
    u = R[..., 1:-1]
    P = nn.functional.softplus(R[..., -1:]) + 1e-6
    return torch.cat([rho, u, P], dim=-1)