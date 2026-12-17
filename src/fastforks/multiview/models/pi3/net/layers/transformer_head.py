from fastforks.shared.pi3.net.attention import FlashAttentionRope
from .block import BlockRope
from fastforks.shared.pi3.net.dinov2.layers import Mlp
import torch.nn as nn
from functools import partial
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
   
class TransformerDecoder(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        dec_embed_dim=512,
        depth=5,
        dec_num_heads=8,
        mlp_ratio=4,
        rope=None,
        need_project=True,
        use_checkpoint=False,
    ):
        super().__init__()

        self.projects = nn.Linear(in_dim, dec_embed_dim) if need_project else nn.Identity()
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            BlockRope(
                dim=dec_embed_dim,
                num_heads=dec_num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
                proj_bias=True,
                ffn_bias=True,
                drop_path=0.0,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                act_layer=nn.GELU,
                ffn_layer=Mlp,
                init_values=None,
                qk_norm=False,
                # attn_class=MemEffAttentionRope,
                attn_class=FlashAttentionRope,
                rope=rope
            ) for _ in range(depth)])

        self.linear_out = nn.Linear(dec_embed_dim, out_dim)

    def forward(self, hidden, xpos=None):
        hidden = self.projects(hidden)
        for i, blk in enumerate(self.blocks):
            if self.use_checkpoint and self.training:
                hidden = checkpoint(blk, hidden, xpos=xpos, use_reentrant=False)
            else:
                hidden = blk(hidden, xpos=xpos)
        out = self.linear_out(hidden)
        return out

class PatchHead(nn.Module):
    """fastforks: every patch token to a `patch_size` square of `output_dim` channels, returned channels-last.

    Written for fastforks; the weights' names (`proj`) are the checkpoint's.
    """

    def __init__(self, patch_size, dec_embed_dim, output_dim=3):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Linear(dec_embed_dim, output_dim * patch_size**2)

    def forward(self, features, size):
        """The last of `features` `[B, h*w, C]` -> `[B, h*patch_size, w*patch_size, output_dim]`."""
        tokens = self.proj(features[-1])
        grid = tokens.unflatten(1, (size[0] // self.patch_size, size[1] // self.patch_size)).movedim(-1, 1)
        return F.pixel_shuffle(grid, self.patch_size).movedim(1, -1)

# fastforks: the Pi3X-only rest (`ContextOnlyTransformerDecoder`) is removed.
