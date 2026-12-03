"""TransMorph-style registration backbone (Chen et al., "TransMorph: Transformer for unsupervised
medical image registration", MedIA 2022), built on MONAI's Swin transformer encoder.

  input (moving, fixed) --Swin encoder--> features at 1/2, 1/4, 1/8, 1/16, 1/32
  + two convolutional skips at full and half resolution (as in TransMorph, they keep fine detail
    the patch embedding loses)
  --conv decoder (upsample, concat skip, 2 x conv)--> 3-channel output (velocity / displacement)

Differences from the reference implementation: MONAI's SwinTransformer (patch size 2, so the
encoder has one more level than TransMorph's patch-4 encoder) and a lighter default width
(embed_dim 48, as TransMorph-Small). The input is zero-padded to a multiple of the encoder
stride (patch * 16 = 32 per axis; 192 x 192 x 48 -> 192 x 192 x 64) and the output cropped back.
The flow head starts near zero, so training starts from the identity map.
"""
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets.swin_unetr import SwinTransformer


def _conv_block(cin, cout):
    return nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1), nn.InstanceNorm3d(cout), nn.LeakyReLU(0.2, inplace=True))


class _Up(nn.Module):
    """x2 trilinear upsampling, concatenate the skip, two conv blocks."""

    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(_conv_block(cin + cskip, cout), _conv_block(cout, cout))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class TransMorphBackbone(nn.Module):
    def __init__(self, in_channels: int = 2, out_channels: int = 3, embed_dim: int = 48,
                 depths: Sequence[int] = (2, 2, 4, 2), num_heads: Sequence[int] = (4, 4, 8, 8),
                 window_size: Sequence[int] = (5, 5, 5), patch_size: Sequence[int] = (2, 2, 2),
                 dec_channels: Sequence[int] = (256, 128, 64, 32, 16), use_checkpoint: bool = False):
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.stride = tuple(p * 2 ** len(depths) for p in patch_size)       # total encoder downsampling
        self.encoder = SwinTransformer(in_chans=in_channels, embed_dim=embed_dim, window_size=tuple(window_size),
                                       patch_size=self.patch_size, depths=tuple(depths),
                                       num_heads=tuple(num_heads), use_checkpoint=use_checkpoint, spatial_dims=3)
        enc = [embed_dim * 2 ** i for i in range(len(depths) + 1)]           # 1/2 ... 1/32 channels
        d = list(dec_channels)
        # convolutional skips at full and half resolution (TransMorph's c1 / c2)
        self.skip_full = _conv_block(in_channels, d[4])
        self.skip_half = nn.Sequential(nn.AvgPool3d(2), _conv_block(in_channels, d[3]))
        self.up4 = _Up(enc[4], enc[3], d[0])          # 1/32 -> 1/16
        self.up3 = _Up(d[0], enc[2], d[1])            # -> 1/8
        self.up2 = _Up(d[1], enc[1], d[2])            # -> 1/4
        self.up1 = _Up(d[2], enc[0] + d[3], d[3])     # -> 1/2 (Swin 1/2 features + conv half skip)
        self.up0 = _Up(d[3], d[4], d[4])              # -> 1/1 (conv full-resolution skip)
        self.head = nn.Conv3d(d[4], out_channels, 3, padding=1)
        nn.init.normal_(self.head.weight, 0.0, 1e-5)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape[2:]
        pad = [(-s) % st for s, st in zip(shape, self.stride)]
        if any(pad):
            # F.pad takes (last axis first) pairs
            x = F.pad(x, [p for q in reversed(pad) for p in (0, q)])
        f0, f1, f2, f3, f4 = self.encoder(x, normalize=True)
        full, half = self.skip_full(x), self.skip_half(x)
        y = self.up4(f4, f3)
        y = self.up3(y, f2)
        y = self.up2(y, f1)
        y = self.up1(y, torch.cat([f0, half], 1))
        y = self.up0(y, full)
        y = self.head(y)
        return y[(slice(None), slice(None)) + tuple(slice(0, s) for s in shape)]
