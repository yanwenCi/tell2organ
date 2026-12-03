"""Language-conditioned, organ-selective deformable registration.

moving (planning / earlier scan) + fixed (follow-up / fraction) + prompt
embedding  ->  stationary velocity field  ->  scaling-and-squaring  ->  DDF.

The prompt (a frozen sentence embedding from scripts/build_text_bank.py, or an
organ multi-hot vector for the no-language ablation) modulates the decoder
through FiLM. FiLM projections are zero-initialised, so at the start of
training the network is an ordinary (unconditioned) registration U-Net.

With lam_cond=True the organ-priority weight lam of the loss (src/reg_losses.py)
is a second input: z = MLP(prompt) + MLP(lam). lam is sampled per pair during
training and the same value weights the loss, so one model covers the whole
range from "prioritise the prompted organs" (lam=1) to "align all equally"
(lam=0), in the spirit of HyperMorph (which conditions on the regularisation weight).

StiffRegNet replaces the priority dial by per-organ STIFFNESS: s_r in [0, 1] per region
(prostate, bladder, rectum, ...; src/stiffness.py) is the conditioning input and weights a
region-wise rigidity penalty, so e.g. the prostate moves near-rigidly while bladder and
rectum deform freely. Both models share the backbone (_RegBackbone); TextRegNet keeps its
parameter names, so existing checkpoints still load.
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.blocks import DVF2DDF, Warp
from monai.networks.nets import UNet

from src.film import FiLMController, PromptEncoder, parse_levels, unet_level_channels, unet_levels

CHANNELS = (16, 32, 64, 128, 256)
STRIDES = (2, 2, 2, 2)


class _RegBackbone(nn.Module):
    """U-Net -> stationary velocity -> scaling-and-squaring, with FiLM hooks on `film_levels`.
    Subclasses map their conditioning input to a context vector z (B, ctx_dim)."""

    def __init__(self, film_levels: str, ctx_dim: int, int_steps: int, extra_in: int = 0):
        """extra_in: number of extra input channels after (moving, fixed), e.g. a stiffness map."""
        super().__init__()
        self.extra_in = extra_in
        self.unet = UNet(spatial_dims=3, in_channels=2 + extra_in, out_channels=3, channels=CHANNELS,
                         strides=STRIDES, num_res_units=2)
        self.levels = [l for l in parse_levels(film_levels) if l != "head"]
        mods, ch = unet_levels(self.unet), unet_level_channels(CHANNELS, 3)
        self.film = FiLMController({n: mods[n] for n in self.levels}, {n: ch[n] for n in self.levels}, ctx_dim)
        self.int_steps = int_steps
        self.dvf2ddf = DVF2DDF(num_steps=int_steps, mode="bilinear", padding_mode="zeros") if int_steps > 0 else None
        self.warp_img = Warp(mode="bilinear", padding_mode="border")
        self.warp_lab = Warp(mode="bilinear", padding_mode="zeros")

    def _register(self, moving, fixed, z: Optional[torch.Tensor], extra: Optional[torch.Tensor] = None):
        """z=None disables FiLM (gamma = beta = 0). extra: (B, extra_in, ...) extra input channels.
        Returns (ddf, warped moving)."""
        if (extra is None) != (self.extra_in == 0):
            raise ValueError(f"network expects {self.extra_in} extra input channel(s)")
        if z is None:
            self.film.set_null()
        else:
            self.film.set_context(z)
        x = [moving, fixed] + ([extra.to(moving)] if extra is not None else [])
        try:
            v = self.unet(torch.cat(x, dim=1))
        finally:
            self.film.clear()
        # Scaling-and-squaring compounds the velocity 2^int_steps times: in fp16 (AMP) a large v
        # overflows to inf, which made most training steps non-finite. Integrate and warp in fp32.
        with torch.autocast(device_type=v.device.type, enabled=False):
            v = v.float()
            ddf = self.dvf2ddf(v) if self.dvf2ddf is not None else v
            return ddf, self.warp_img(moving.float(), ddf)

    def warp_onehot(self, onehot: torch.Tensor, ddf: torch.Tensor) -> torch.Tensor:
        return self.warp_lab(onehot.float(), ddf)

    def load_backbone(self, path: str) -> int:
        """Initialise the U-Net from another registration checkpoint (e.g. a trained TextRegNet).
        Only 'unet.*' weights are copied (FiLM and encoders keep their zero / fresh init, so the
        conditioning starts neutral). A first conv with fewer input channels is copied into the
        leading channels and the extra channels start at zero. Returns the number of tensors copied."""
        src = torch.load(path, map_location="cpu")
        own = self.state_dict()
        n = 0
        for k, v in src.items():
            if not k.startswith("unet.") or k not in own:
                continue
            w = own[k]
            if v.shape == w.shape:
                own[k] = v.clone()
            elif v.dim() == w.dim() and v.dim() >= 2 and v.shape[0] == w.shape[0] and v.shape[2:] == w.shape[2:] \
                    and v.shape[1] < w.shape[1]:
                w = torch.zeros_like(w)
                w[:, :v.shape[1]] = v
                own[k] = w
            else:
                continue
            n += 1
        self.load_state_dict(own)
        return n


class TextRegNet(_RegBackbone):
    def __init__(self, text_dim: int, film_levels: str = "dec3,dec2,dec1,bottom", ctx_dim: int = 128,
                 int_steps: int = 7, lam_cond: bool = False):
        super().__init__(film_levels, ctx_dim, int_steps)
        self.prompt_encoder = PromptEncoder("text", ctx_dim=ctx_dim, text_dim=text_dim)
        self.lam_cond = lam_cond
        self.lam_encoder = nn.Sequential(nn.Linear(1, 64), nn.ReLU(inplace=True), nn.Linear(64, ctx_dim)) \
            if lam_cond else None

    def forward(self, moving: torch.Tensor, fixed: torch.Tensor, prompt: Optional[torch.Tensor],
                null: bool = False, lam: Optional[torch.Tensor] = None):
        """lam: (B,) organ-priority weight in [0, 1], required iff lam_cond.
        Returns (ddf in voxel units (B,3,D,H,W), warped moving image)."""
        if null:
            return self._register(moving, fixed, None)
        z = self.prompt_encoder(prompt)
        if self.lam_encoder is not None:
            if lam is None:
                raise ValueError("lam_cond model needs lam")
            z = z + self.lam_encoder(lam.view(-1, 1).to(z))
        return self._register(moving, fixed, z)


class VoxelMorphNet(_RegBackbone):
    """Unconditioned baseline (VoxelMorph-diff style): (moving, fixed) -> U-Net -> stationary velocity
    -> scaling-and-squaring -> DDF. No prompt, no language, no stiffness or other prior input.

    Same U-Net, integration and warping as TextRegNet / StiffRegNet (no FiLM hooks), so a comparison
    isolates the conditioning. Trained by scripts/train_reg_vxm.py with the same data and loss terms,
    all organs weighted equally (or image similarity only with --seg_weight 0, as unsupervised VoxelMorph).
    """

    def __init__(self, int_steps: int = 7):
        super().__init__(film_levels="", ctx_dim=1, int_steps=int_steps)

    def forward(self, moving: torch.Tensor, fixed: torch.Tensor):
        """Returns (ddf in voxel units (B,3,D,H,W), warped moving image)."""
        return self._register(moving, fixed, None)


class TransMorphNet(nn.Module):
    """Unconditioned baseline with a TransMorph-style backbone (Swin transformer encoder + conv
    decoder, src/transmorph.py) instead of the U-Net. Same velocity integration and warping as
    VoxelMorphNet, so the two differ only in the backbone. No prompt, language or prior input."""

    def __init__(self, int_steps: int = 7, embed_dim: int = 48, window_size=(5, 5, 5),
                 use_checkpoint: bool = False):
        super().__init__()
        from src.transmorph import TransMorphBackbone
        self.net = TransMorphBackbone(in_channels=2, out_channels=3, embed_dim=embed_dim,
                                      window_size=tuple(window_size), use_checkpoint=use_checkpoint)
        self.int_steps = int_steps
        self.dvf2ddf = DVF2DDF(num_steps=int_steps, mode="bilinear", padding_mode="zeros") if int_steps > 0 else None
        self.warp_img = Warp(mode="bilinear", padding_mode="border")
        self.warp_lab = Warp(mode="bilinear", padding_mode="zeros")

    def forward(self, moving: torch.Tensor, fixed: torch.Tensor):
        """Returns (ddf in voxel units (B,3,D,H,W), warped moving image)."""
        v = self.net(torch.cat([moving, fixed], dim=1))
        with torch.autocast(device_type=v.device.type, enabled=False):     # integrate / warp in fp32
            v = v.float()
            ddf = self.dvf2ddf(v) if self.dvf2ddf is not None else v
            return ddf, self.warp_img(moving.float(), ddf)

    def warp_onehot(self, onehot: torch.Tensor, ddf: torch.Tensor) -> torch.Tensor:
        return self.warp_lab(onehot.float(), ddf)


BACKBONES = ("unet", "transmorph")


def build_unconditioned(cfg: dict) -> nn.Module:
    """Unconditioned baseline from a train_reg_vxm.py config: VoxelMorphNet (U-Net) or TransMorphNet."""
    backbone = cfg.get("backbone", "unet")
    if backbone == "unet":
        return VoxelMorphNet(int_steps=cfg["int_steps"])
    if backbone == "transmorph":
        return TransMorphNet(int_steps=cfg["int_steps"], embed_dim=cfg.get("tm_embed_dim", 48),
                             window_size=(cfg.get("tm_window", 5),) * 3,
                             use_checkpoint=cfg.get("tm_checkpoint", False))
    raise ValueError(f"unknown backbone {backbone!r}; choose from {BACKBONES}")


class StiffRegNet(_RegBackbone):
    """Registration conditioned on per-region stiffness s (B, R) in [0, 1] (src/stiffness.py).

    z = MLP(s) modulates the decoder via FiLM; the same s weights the region-wise rigidity
    penalty in the loss (src/reg_losses.py:StiffRegLoss). This is HyperMorph's idea
    (condition on the regularisation weight) with one weight per organ region, so a user
    can ask for a near-rigid prostate while bladder and rectum deform freely.
    FiLM projections are zero-initialised: at the start the network ignores s.

    spatial=True adds a stiffness MAP (src/stiffness.py:stiffness_map, s_r inside region r of
    the moving labels) as a third input channel. FiLM is global, so without the map the only
    way the network can lower the penalty of one stiff region is to shrink the whole field.
    """

    def __init__(self, num_regions: int, film_levels: str = "dec3,dec2,dec1,bottom", ctx_dim: int = 128,
                 int_steps: int = 7, hidden: int = 128, spatial: bool = False):
        super().__init__(film_levels, ctx_dim, int_steps, extra_in=1 if spatial else 0)
        self.num_regions, self.spatial = num_regions, spatial
        self.stiff_encoder = nn.Sequential(nn.Linear(num_regions, hidden), nn.ReLU(inplace=True),
                                           nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
                                           nn.Linear(hidden, ctx_dim))

    def forward(self, moving: torch.Tensor, fixed: torch.Tensor, stiffness: torch.Tensor,
                moving_onehot_fg: Optional[torch.Tensor] = None):
        """stiffness: (B, R) or (R,); moving_onehot_fg: (B, K, ...) foreground one-hot of the moving
        labels (required iff spatial). Returns (ddf in voxel units (B,3,D,H,W), warped moving image)."""
        s = stiffness.view(-1, self.num_regions).to(moving)
        if s.shape[0] == 1 and moving.shape[0] > 1:
            s = s.expand(moving.shape[0], -1)
        smap = None
        if self.spatial:
            if moving_onehot_fg is None:
                raise ValueError("spatial StiffRegNet needs the moving labels (moving_onehot_fg)")
            from src.stiffness import stiffness_map
            smap = stiffness_map(moving_onehot_fg.float(), s.float())
        return self._register(moving, fixed, self.stiff_encoder(s), smap)


class LanguageHead(nn.Module):
    """Clause-wise parser: text -> deformation program (src/instructions.py).

    Every clause embedding e_m (frozen sentence encoder) is mapped to
        values v_m (F,)  and  gates g_m = sigmoid(.) (F,)   (which fields this clause sets).
    Clauses compose by gated averaging:
        spec = clamp(sum_m g_m, 0, 1),  c = spec * (sum_m g_m v_m / sum_m g_m) + (1 - spec) * defaults.
    So a clause about the prostate cannot change bladder fields, clauses of different tasks
    (deform / prior / trust) combine freely, and the parse is interpretable: it can be read out
    (describe_program) and scored field by field against the clause's known meaning.
    Bounded fields (stiffness, sliding, trust) go through a sigmoid; prior fields are linear.
    """

    def __init__(self, text_dim: int, defaults, bounded, hidden: int = 256):
        super().__init__()
        n = len(defaults)
        self.trunk = nn.Sequential(nn.Linear(text_dim, hidden), nn.ReLU(inplace=True),
                                   nn.Linear(hidden, hidden), nn.ReLU(inplace=True))
        self.val = nn.Linear(hidden, n)
        self.gate = nn.Linear(hidden, n)
        nn.init.constant_(self.gate.bias, -2.0)          # start with "this clause sets little"
        self.register_buffer("defaults", torch.as_tensor(defaults, dtype=torch.float32))
        self.register_buffer("bounded", torch.as_tensor(bounded, dtype=torch.bool))

    def parse_clauses(self, emb: torch.Tensor):
        """emb (B,M,D) -> values (B,M,F), gate logits (B,M,F)."""
        h = self.trunk(emb.float())
        raw = self.val(h)
        return torch.where(self.bounded, torch.sigmoid(raw), raw), self.gate(h)

    def compose(self, values, gate_logits, mask):
        g = torch.sigmoid(gate_logits) * mask[..., None].to(values)
        tot = g.sum(1)
        spec = tot.clamp(max=1.0)
        c = (g * values).sum(1) / tot.clamp(min=1e-6)
        return spec * c + (1 - spec) * self.defaults, spec

    def forward(self, emb, mask):
        """-> program c (B,F), specified (B,F), per-clause values and gate logits (for the parse loss)."""
        v, gl = self.parse_clauses(emb)
        c, spec = self.compose(v, gl, mask)
        return c, spec, v, gl


class InstructRegNet(_RegBackbone):
    """Registration driven by language instructions of three kinds (src/instructions.py):
    how each organ may deform, prior knowledge of the motion, and which regions to trust.

    text clauses --LanguageHead--> program (c, spec) --MLP--> z --FiLM--> decoder.
    The same (ground-truth) program defines the pair's loss (src/reg_losses.py:InstructRegLoss),
    as lam / stiffness did before. The network can also be driven by a program directly
    (forward(..., program=, spec=)), e.g. from structured clinical data or for ablations.
    """

    def __init__(self, text_dim: int, defaults, bounded, film_levels: str = "dec3,dec2,dec1,bottom",
                 ctx_dim: int = 128, int_steps: int = 7, hidden: int = 256):
        super().__init__(film_levels, ctx_dim, int_steps)
        n = len(defaults)
        self.language = LanguageHead(text_dim, defaults, bounded, hidden)
        self.program_encoder = nn.Sequential(nn.Linear(2 * n, hidden), nn.ReLU(inplace=True),
                                             nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
                                             nn.Linear(hidden, ctx_dim))

    def parse(self, emb, mask):
        return self.language(emb, mask)

    def forward(self, moving, fixed, program: torch.Tensor, spec: torch.Tensor):
        """program, spec: (B,F) (from parse() or ground truth). Returns (ddf, warped moving)."""
        x = torch.cat([program, spec], 1).to(moving)
        return self._register(moving, fixed, self.program_encoder(x))


def one_hot(lab: torch.Tensor, num_classes: int) -> torch.Tensor:
    """(B,1,D,H,W) int -> (B,C,D,H,W) float."""
    return F.one_hot(lab[:, 0].long().clamp(0, num_classes - 1), num_classes).permute(0, 4, 1, 2, 3).float()
