"""Segmentation models for the controlled conditioning study.

MC   : multiclass softmax U-Net (baseline), 9 output channels.
ML   : multi-label sigmoid U-Net, 8 output channels (matched-capacity control).
COND : organ-conditioned U-Net. A shared backbone outputs a 16-channel map F;
       FiLM is applied at the levels listed in `film_levels`; a 1x1x1 conv
       gives one logit for the requested organ.

Note (paper remark): with film_levels=['head'] the conditioned logit is
    s_k = sum_c w_c (1+gamma_kc) F_c + (sum_c w_c beta_kc + b),
i.e. a class-specific 1x1x1 conv on shared features: the same function class
as ML. `forward_all_organs` exploits this to supervise all 8 organs at almost
no extra cost.
"""
from typing import List, Optional

import torch
import torch.nn as nn
from monai.networks.nets import UNet

from src.film import FiLMController, PromptEncoder, parse_levels, unet_level_channels, unet_levels
from src.organs import ORGAN_IDS

CHANNELS = (16, 32, 64, 128, 256)
STRIDES = (2, 2, 2, 2)


def make_unet(in_ch: int, out_ch: int) -> UNet:
    return UNet(spatial_dims=3, in_channels=in_ch, out_channels=out_ch, channels=CHANNELS,
                strides=STRIDES, num_res_units=2)


def load_compatible(module: nn.Module, ckpt_path: str, prefix_strip: str = "") -> set:
    """Load all tensors whose names and shapes match; return the set of loaded names."""
    sd = torch.load(ckpt_path, map_location="cpu")
    if "state_dict" in sd:
        sd = sd["state_dict"]
    if not prefix_strip and any(k.startswith("backbone.") for k in sd):
        prefix_strip = "backbone."      # checkpoint saved from a wrapper model
    if prefix_strip:
        sd = {k[len(prefix_strip):]: v for k, v in sd.items() if k.startswith(prefix_strip)}
    own = module.state_dict()
    ok = {k: v for k, v in sd.items() if k in own and v.shape == own[k].shape}
    own.update(ok)
    module.load_state_dict(own)
    print(f"Loaded {len(ok)}/{len(own)} tensors from {ckpt_path}")
    skipped = sorted(set(own) - set(ok))
    if skipped:
        print(f"  not loaded (new/shape mismatch): {skipped[:6]}{' ...' if len(skipped) > 6 else ''}")
    return set(ok)


class MultiClassUNet(nn.Module):
    kind = "mc"

    def __init__(self):
        super().__init__()
        self.backbone = make_unet(1, len(ORGAN_IDS) + 1)

    def forward(self, x):
        return self.backbone(x)


class MultiLabelUNet(nn.Module):
    kind = "ml"

    def __init__(self):
        super().__init__()
        self.backbone = make_unet(1, len(ORGAN_IDS))

    def forward(self, x):
        return self.backbone(x)


class ConditionalUNet(nn.Module):
    kind = "cond"

    def __init__(self, film_levels: str = "head", prompt_mode: str = "id", text_dim: Optional[int] = None,
                 feat_ch: int = 16, ctx_dim: int = 128):
        super().__init__()
        self.levels = parse_levels(film_levels)
        self.backbone = make_unet(1, feat_ch)
        self.prompt_encoder = PromptEncoder(prompt_mode, ctx_dim=ctx_dim, text_dim=text_dim)
        all_mods = unet_levels(self.backbone)
        all_ch = unet_level_channels(CHANNELS, feat_ch)
        hook_mods = {n: all_mods[n] for n in self.levels if n != "head"}
        level_ch = {n: all_ch[n] for n in hook_mods}
        if "head" in self.levels:
            level_ch["head"] = feat_ch
        self.film = FiLMController(hook_mods, level_ch, ctx_dim)
        self.head = nn.Conv3d(feat_ch, 1, kernel_size=1)

    @property
    def head_only(self) -> bool:
        return self.levels == ["head"]

    def new_parameters(self) -> List[nn.Parameter]:
        return list(self.prompt_encoder.parameters()) + list(self.film.parameters()) + list(self.head.parameters())

    def _apply_head(self, feat):
        if "head" in self.levels and not self.film._null:
            feat = self.film.modulate("head", feat)
        return self.head(feat)

    def forward(self, x: torch.Tensor, prompt: Optional[torch.Tensor], null: bool = False) -> torch.Tensor:
        """x: (B,1,D,H,W); prompt: (B,) ids or (B,D) embeddings; null=True -> gamma=beta=0."""
        if null:
            self.film.set_null()
        else:
            self.film.set_context(self.prompt_encoder(prompt))
        try:
            feat = self.backbone(x)
            return self._apply_head(feat)
        finally:
            self.film.clear()

    def forward_multi(self, x: torch.Tensor, prompts: torch.Tensor) -> torch.Tensor:
        """Logits for K prompts per image -> (B, K, D, H, W).

        prompts: (K,) ids or (K, D) embeddings, shared across the batch.
        Head-only conditioning runs the backbone once; deeper conditioning
        repeats the batch K times (memory ~ K x).
        """
        B, K = x.shape[0], prompts.shape[0]
        if self.head_only:
            self.film._null = True                      # backbone unconditioned
            feat = self.backbone(x)
            self.film.clear()
            z = self.prompt_encoder(prompts)            # (K, ctx)
            outs = []
            for k in range(K):
                self.film.set_context(z[k:k + 1].expand(B, -1))
                outs.append(self._apply_head(feat))
            self.film.clear()
            return torch.cat(outs, dim=1)
        xr = x.repeat_interleave(K, dim=0)              # (B*K, ...)
        pr = prompts.repeat(B, *([1] * (prompts.dim() - 1)))  # (B*K, ...) ordered b0k0,b0k1,...
        out = self.forward(xr, pr)                      # (B*K,1,...)
        return out.view(B, K, *out.shape[2:])


def build_seg_model(kind: str, film_levels: str = "head", prompt_mode: str = "id",
                    text_dim: Optional[int] = None) -> nn.Module:
    if kind == "mc":
        return MultiClassUNet()
    if kind == "ml":
        return MultiLabelUNet()
    if kind == "cond":
        return ConditionalUNet(film_levels=film_levels, prompt_mode=prompt_mode, text_dim=text_dim)
    raise ValueError(kind)
