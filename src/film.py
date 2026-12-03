"""FiLM conditioning at arbitrary levels of a MONAI UNet, via forward hooks.

Why hooks: the MONAI UNet is a nested Sequential/SkipConnection structure, so
inserting layers would break checkpoint compatibility with the baseline. Hooks
modulate the output of chosen sub-modules in place, so a baseline checkpoint
can still be loaded into the backbone.

MONAI UNet(channels=(16,32,64,128,256), strides=(2,2,2,2)) structure:
    model.model = Seq(down0, Skip(Seq(down1, Skip(Seq(down2, Skip(Seq(down3, Skip(bottom), up3)), up2)), up1)), up0)
Level names and output channels (C0..C4 = channels):
    enc0..enc3 : down_i output, C_i channels, 1/2^(i+1) resolution
    bottom     : C4 channels
    dec3       : up3 output, C2 channels (64)  at 1/8
    dec2       : up2 output, C1 channels (32)  at 1/4
    dec1       : up1 output, C0 channels (16)  at 1/2
    dec0       : up0 output, out_channels      at full resolution
"""
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

LEVEL_PRESETS = {
    "none": [],
    "head": ["head"],                       # FiLM on the final feature map only (original design)
    "dec": ["dec3", "dec2", "dec1", "head"],
    "encdec": ["enc1", "enc2", "enc3", "bottom", "dec3", "dec2", "dec1", "head"],
}


def parse_levels(spec: str) -> List[str]:
    if spec in LEVEL_PRESETS:
        return list(LEVEL_PRESETS[spec])
    return [s.strip() for s in spec.split(",") if s.strip()]


def unet_levels(unet: nn.Module) -> Dict[str, nn.Module]:
    """Map level names to sub-modules of a MONAI UNet."""
    from monai.networks.layers.simplelayers import SkipConnection
    levels: Dict[str, nn.Module] = {}
    node = unet.model
    downs, ups = [], []
    while True:
        assert isinstance(node, nn.Sequential) and len(node) == 3 and isinstance(node[1], SkipConnection), \
            "Unexpected MONAI UNet structure"
        downs.append(node[0])
        ups.append(node[2])
        sub = node[1].submodule
        if isinstance(sub, nn.Sequential) and len(sub) == 3 and isinstance(sub[1], SkipConnection):
            node = sub
        else:
            levels["bottom"] = sub
            break
    for i, m in enumerate(downs):
        levels[f"enc{i}"] = m
    for i, m in enumerate(ups):
        levels[f"dec{i}"] = m
    return levels


def unet_level_channels(channels: Sequence[int], out_channels: int) -> Dict[str, int]:
    ch = {"bottom": channels[-1], "dec0": out_channels}
    for i in range(len(channels) - 1):
        ch[f"enc{i}"] = channels[i]
    for i in range(1, len(channels) - 1):
        ch[f"dec{i}"] = channels[i - 1]
    return ch


class PromptEncoder(nn.Module):
    """Maps a prompt to a context vector z.

    mode='id'  : learnable embedding per organ ID (the original design)
    mode='text': precomputed frozen sentence embedding (B, D_text) -> MLP
    mode='multihot': organ multi-hot vector (B, 8) -> MLP (no-language ablation)
    """

    def __init__(self, mode: str, ctx_dim: int = 128, text_dim: Optional[int] = None,
                 num_ids: int = 9, hidden: int = 256):
        super().__init__()
        self.mode = mode
        if mode == "id":
            self.embed = nn.Embedding(num_ids, hidden)
            in_dim = hidden
        elif mode in ("text", "multihot"):
            assert text_dim is not None
            self.embed = None
            in_dim = text_dim
        else:
            raise ValueError(mode)
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, ctx_dim))

    def forward(self, prompt: torch.Tensor) -> torch.Tensor:
        if self.mode == "id":
            return self.mlp(self.embed(prompt.view(-1).long()))
        return self.mlp(prompt.float())


class FiLMController(nn.Module):
    """Generates (gamma, beta) per level from z and applies them through hooks.

    Usage:
        ctrl.set_context(z)    # z: (B, ctx_dim) or None for the null prompt
        out = unet(x)          # hooks modulate the selected levels
        ctrl.clear()
    The FiLM projections are zero-initialised, so training starts from the
    unconditioned network (gamma = beta = 0).
    """

    def __init__(self, level_modules: Dict[str, nn.Module], level_channels: Dict[str, int], ctx_dim: int):
        super().__init__()
        self.level_names = list(level_modules.keys())
        self.proj = nn.ModuleDict()
        for name, ch in level_channels.items():
            lin = nn.Linear(ctx_dim, 2 * ch)
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.proj[name] = lin
        self._z: Optional[torch.Tensor] = None
        self._null = False
        self._handles = []
        for name, mod in level_modules.items():
            self._handles.append(mod.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name):
        def hook(module, inputs, output):
            return self.modulate(name, output)
        return hook

    def modulate(self, name: str, feat: torch.Tensor) -> torch.Tensor:
        if self._null:
            return feat
        if self._z is None:
            raise RuntimeError("FiLM context not set; call set_context(z) or set_null() before forward")
        gamma, beta = self.proj[name](self._z).chunk(2, dim=1)
        shape = (feat.shape[0], feat.shape[1]) + (1,) * (feat.dim() - 2)
        if gamma.shape[0] != feat.shape[0]:
            raise RuntimeError(f"context batch {gamma.shape[0]} != feature batch {feat.shape[0]}")
        return (1 + gamma.view(shape)) * feat + beta.view(shape)

    def set_context(self, z: torch.Tensor):
        self._z, self._null = z, False

    def set_null(self):
        self._z, self._null = None, True

    def clear(self):
        self._z, self._null = None, False
