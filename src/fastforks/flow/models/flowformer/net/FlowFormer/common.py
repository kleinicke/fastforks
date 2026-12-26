# modified: explicit ij indexing preserves upstream's historical meshgrid behavior.
import torch
import torch.nn as nn
from torch import einsum

from ..ffops import rearrange  # modified: torch-only inference helper

from ..utils import bilinear_sampler


def sampler(feat, center, window_size):
    # feat [B, C, H, W]
    # center [B, 2, H, W]
    center = center.permute(0, 2, 3, 1) # [B, H, W, 2]
    B, H, W, C = center.shape

    radius = window_size // 2
    dx = torch.linspace(-radius, radius, 2*radius+1)
    dy = torch.linspace(-radius, radius, 2*radius+1)
    delta = torch.stack(torch.meshgrid(dy, dx, indexing='ij'), axis=-1).to(center.device) # [B*H*W, window_size, point_num**0.5, 2]

    center = center.reshape(B*H*W, 1, 1, 2)
    coords = center + delta
    
    coords = rearrange(coords, '(b h w) r1 r2 c -> b (h w) (r1 r2) c', b=B, h=H, w=W)
    sampled_latents = bilinear_sampler(feat, coords) # [B*H*W, dim, window_size, window_size]
    # sampled_latents = sampled_latents.permute(0, 2, 3, 1)

    return sampled_latents

class FeedForward(nn.Module):
    def __init__(self, dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        x = self.net(x)
        return x

class MLP(nn.Module):
    def __init__(self, in_dim=22, out_dim=1, innter_dim=96, depth=5):
        super().__init__()
        self.FC1 = nn.Linear(in_dim, innter_dim)
        self.FC_out = nn.Linear(innter_dim, out_dim)
        self.relu = torch.nn.LeakyReLU(0.2)
        self.FC_inter = nn.ModuleList(
            [nn.Linear(innter_dim, innter_dim) for i in range(depth)])

    def forward(self, x):
        x = self.FC1(x)
        x = self.relu(x)
        for inter_fc in self.FC_inter:
            x = inter_fc(x)
            x = self.relu(x)
        x = self.FC_out(x)
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads, num_kv_tokens, cfg, rpe_bias=None, use_rpe=False):
        super(MultiHeadAttention, self).__init__()
        self.dim = dim
        self.heads = heads
        self.num_kv_tokens = num_kv_tokens
        self.scale = (dim/heads) ** -0.5
        self.rpe = cfg.rpe
        self.attend = nn.Softmax(dim=-1)
        self.use_rpe = use_rpe

        if use_rpe:
            if rpe_bias is None:
                if self.rpe == 'element-wise':
                    self.rpe_bias = nn.Parameter(torch.zeros(heads, self.num_kv_tokens, dim // heads))
                elif self.rpe == 'head-wise':
                    self.rpe_bias = nn.Parameter(torch.zeros(1, heads, 1, self.num_kv_tokens))
                elif self.rpe == 'token-wise':
                    self.rpe_bias = nn.Parameter(torch.zeros(1, 1, 1, self.num_kv_tokens)) # 81 is point_num
                elif self.rpe == 'implicit':
                    pass
                    # self.implicit_pe_fn = MLP(in_dim=22, out_dim=self.dim, innter_dim=int(self.dim//2.4), depth=2)
                    # raise ValueError('Implicit Encoding Not Implemented')
                elif self.rpe == 'element-wise-value':
                    self.rpe_bias = nn.Parameter(torch.zeros(heads, self.num_kv_tokens, dim // heads))
                    self.rpe_value = nn.Parameter(torch.randn(self.num_kv_tokens, dim))
                else:
                    raise ValueError('Not Implemented')
            else:
                self.rpe_bias = rpe_bias

    def attend_with_rpe(self, Q, K, rpe_bias):
        Q = rearrange(Q, 'b i (heads d) -> b heads i d', heads=self.heads)
        K = rearrange(K, 'b j (heads d) -> b heads j d', heads=self.heads)

        dots = einsum('bhid, bhjd -> bhij', Q, K) * self.scale # (b hw) heads 1 pointnum
        if self.use_rpe:
            if self.rpe == 'element-wise':
                rpe_bias_weight = einsum('bhid, hjd -> bhij', Q, rpe_bias) * self.scale # (b hw) heads 1 pointnum
                dots = dots + rpe_bias_weight
            elif self.rpe == 'implicit':
                pass  # noqa: PIE790 - preserve upstream's inactive branch marker
                rpe_bias_weight = einsum('bhid, bhjd -> bhij', Q, rpe_bias) * self.scale # (b hw) heads 1 pointnum
                dots = dots + rpe_bias_weight
            elif self.rpe == 'head-wise' or self.rpe == 'token-wise':
                dots = dots + rpe_bias

        return self.attend(dots), dots

    def forward(self, Q, K, V, rpe_bias = None):
        if self.use_rpe:
            if rpe_bias is None or self.rpe =='element-wise':
                rpe_bias = self.rpe_bias
            else:
                rpe_bias = rearrange(rpe_bias, 'b hw pn (heads d) -> (b hw) heads pn d', heads=self.heads)
            attn, dots = self.attend_with_rpe(Q, K, rpe_bias)
        else:
            attn, dots = self.attend_with_rpe(Q, K, None)
        B, HW, _ = Q.shape

        if V is not None:
            V = rearrange(V, 'b j (heads d) -> b heads j d', heads=self.heads)

            out = einsum('bhij, bhjd -> bhid', attn, V)
            out = rearrange(out, 'b heads hw d -> b hw (heads d)', b=B, hw=HW)
        else:
            out = None

        # dots = torch.squeeze(dots, 2)
        # dots = rearrange(dots, '(b hw) heads d -> b hw (heads d)', b=B, hw=HW)

        return out, dots
