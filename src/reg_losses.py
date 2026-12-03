"""Losses for language-guided organ-selective registration.

L = sum_k w_k(S) (1 - Dice_k)  +  alpha * LNCC  +  beta * bending  +  gamma * EPE_mm(synthetic pairs)

w_k(S) = lam * 1[k in S] / |S|  +  (1 - lam) / K       (renormalised over organs present)

The floor (1-lam)/K keeps every organ aligned ("selective without forgetting");
lam = 0 is a fixed equal-weight baseline, lam = 1 is purely selective.
"""
import torch
import torch.nn.functional as F


def organ_weights(prompt_mask: torch.Tensor, present: torch.Tensor, lam) -> torch.Tensor:
    """prompt_mask, present: (B, K) in {0,1}; lam: float or (B,) tensor (per-pair, lam-conditioned model).
    Returns (B, K) weights summing to 1 over present organs."""
    K = prompt_mask.shape[1]
    if torch.is_tensor(lam):
        lam = lam.view(-1, 1).to(prompt_mask)
    sel = prompt_mask * present
    n_sel = sel.sum(1, keepdim=True)
    w = lam * sel / n_sel.clamp(min=1) + (1 - lam) / K * present
    # if none of the prompted organs is present, fall back to equal weights
    w = torch.where(n_sel > 0, w, present / K)
    return w / w.sum(1, keepdim=True).clamp(min=1e-8)


def soft_dice(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """(B,K,...) -> (B,K)"""
    dims = tuple(range(2, a.dim()))
    inter = (a * b).sum(dims)
    return (2 * inter + eps) / (a.sum(dims) + b.sum(dims) + eps)


class LNCCLoss(torch.nn.Module):
    """Negative local squared NCC, bounded to [-1, 0].

    Replaces monai's LocalNormalizedCrossCorrelationLoss, whose numerator is not
    bounded: in near-constant windows the variances are floored at 1e-5 while the
    covariance carries float cancellation error, so NCC^2 can reach 1e3-1e5 and
    the network learns to exploit it instead of aligning anatomy. Here the window
    statistics are means (not sums, less cancellation), computed in fp32, and the
    result is clamped to [0, 1].
    """

    def __init__(self, kernel_size=7, eps=1e-3):
        super().__init__()
        self.k, self.eps = kernel_size, eps

    def _mean(self, x):
        return F.avg_pool3d(x, self.k, stride=1, padding=self.k // 2, count_include_pad=False)

    def forward(self, pred, target, weight=None):
        """weight: optional (B,1,D,H,W) spatial weight (trust map); weighted mean of local NCC^2."""
        p, t = pred.float(), target.float()
        mp, mt = self._mean(p), self._mean(t)
        vp = (self._mean(p * p) - mp * mp).clamp(min=0)
        vt = (self._mean(t * t) - mt * mt).clamp(min=0)
        cov = self._mean(p * t) - mp * mt
        ncc2 = (cov * cov / (vp * vt + self.eps)).clamp(0, 1)
        if weight is None:
            return -ncc2.mean()
        return -(ncc2 * weight).sum() / weight.sum().clamp(min=1e-6)


class BendingEnergyLoss(torch.nn.Module):
    """Bending energy of a DDF (B, 3, D, H, W); same stencils as monai's BendingEnergyLoss
    (normalize=False, mean reduction), with tuple indexing, which monai's version lacks
    (deprecated in torch, an error from 2.9)."""

    @staticmethod
    def _d2(x, d1, d2):
        def idx(over):
            return tuple(slice(None) if d < 2 else over.get(d, slice(1, -1)) for d in range(x.dim()))
        p, m = slice(2, None), slice(None, -2)
        if d1 == d2:
            return x[idx({d1: p})] - 2 * x[idx({})] + x[idx({d1: m})]
        return (x[idx({d1: p, d2: p})] - x[idx({d1: p, d2: m})]
                - x[idx({d1: m, d2: p})] + x[idx({d1: m, d2: m})]) / 4.0

    def forward(self, ddf, weight=None):
        """weight: optional (B,1,D,H,W) spatial weight (cropped to the interior like the stencils)."""
        energy = ddf.new_zeros(())
        for a in range(2, ddf.dim()):
            energy = energy + self._d2(ddf, a, a) ** 2
            for b in range(a + 1, ddf.dim()):
                energy = energy + 2 * self._d2(ddf, a, b) ** 2
        if weight is None:
            return energy.mean()
        w = weight[(slice(None), slice(None)) + (slice(1, -1),) * (ddf.dim() - 2)]
        return (energy * w).mean()          # equals the unweighted energy when w == 1


class RegLoss(torch.nn.Module):
    def __init__(self, lam=0.8, alpha=1.0, beta=1.0, gamma=0.1, lncc_kernel=7, seg_weight=1.0):
        """seg_weight: weight of the organ Dice term (0 = image similarity only, unsupervised)."""
        super().__init__()
        self.lam, self.alpha, self.beta, self.gamma = lam, alpha, beta, gamma
        self.seg_weight = seg_weight
        self.lncc = LNCCLoss(kernel_size=lncc_kernel)
        self.bending = BendingEnergyLoss()

    def forward(self, warped_onehot, fixed_onehot, moving_onehot, prompt_mask, warped_img, fixed_img,
                ddf, gt_ddf=None, has_ddf=None, spacing=None, lam=None):
        """*_onehot: (B, K, ...) foreground organs only (background channel dropped).
        lam: (B,) per-pair weights for a lam-conditioned model; None uses self.lam."""
        dims = tuple(range(2, fixed_onehot.dim()))
        present = ((fixed_onehot.sum(dims) > 0) & (moving_onehot.sum(dims) > 0)).float()
        w = organ_weights(prompt_mask, present, self.lam if lam is None else lam)
        d = soft_dice(warped_onehot, fixed_onehot)
        l_seg = (w * (1 - d)).sum(1).mean()
        l_sim = self.lncc(warped_img, fixed_img) if self.alpha > 0 else ddf.new_zeros(())
        l_reg = self.bending(ddf) if self.beta > 0 else ddf.new_zeros(())
        l_ddf = ddf.new_zeros(())
        if self.gamma > 0 and gt_ddf is not None and has_ddf is not None and has_ddf.sum() > 0:
            sp = spacing.view(-1, 3, 1, 1, 1) if spacing is not None else 1.0
            epe = (((ddf - gt_ddf) * sp) ** 2).sum(1).add(1e-8).sqrt().flatten(1).mean(1)   # mm, per sample
            l_ddf = (epe * has_ddf).sum() / has_ddf.sum()
        total = self.seg_weight * l_seg + self.alpha * l_sim + self.beta * l_reg + self.gamma * l_ddf
        return total, {"seg": l_seg.item(), "sim": l_sim.item(), "bend": l_reg.item(), "epe": l_ddf.item()}


# ---------------------------------------------------------------- per-region stiffness

class RegionRigidity(torch.nn.Module):
    """How far the DDF is from a rigid map inside each region, in mm^2.

    For region mask m (fixed space; the DDF is a backward map defined on the fixed grid,
    so a rigidly moving organ has a rigid backward map on its fixed-space mask):
      1. best affine fit of u(x) over the region, in closed form from weighted moments:
         u - mean(u) ~ G^T (x - c),  G = Sxx^-1 Sxu;
         affine residual = E_m ||u - mean(u) - G^T (x - c)||^2
      2. non-rigid part of that affine map: A = I + G^T, E = A^T A - I;
         strain term = ||E||_F^2 tr(Sxx) / 12, about the mean squared displacement that the
         scaling/shear in A produces over an isotropic region of the same spread.
    mode='rigid' (default): penalty = affine residual + strain term ~ mean squared distance (mm^2)
        from the best rigid map. Translation and rotation are free, so a stiff organ can still move.
    mode='affine': penalty = affine residual only ~ mean squared distance (mm^2) from the best
        affine map. Translation, rotation, scaling and shear are free (an organ may shrink/grow or
        shear as a whole, but not bend locally).
    Moments are accumulated in float64 (the volume has ~1.8M voxels).
    """

    def __init__(self, ridge: float = 1e-2, min_vox: int = 50, mode: str = "rigid"):
        super().__init__()
        if mode not in ("rigid", "affine"):
            raise ValueError(f"mode must be 'rigid' or 'affine', got {mode!r}")
        self.ridge, self.min_vox, self.mode = ridge, min_vox, mode
        self._grid = None

    def grid(self, shape, device):
        if self._grid is None or self._grid.shape[1:] != tuple(shape) or self._grid.device != device:
            g = torch.meshgrid(*[torch.arange(s, device=device, dtype=torch.float64) for s in shape], indexing="ij")
            self._grid = torch.stack(g, 0)
        return self._grid

    def forward(self, ddf: torch.Tensor, masks: torch.Tensor, spacing=None, return_var: bool = False):
        """ddf (B,3,D,H,W) voxels; masks (B,R,D,H,W) in {0,1}; spacing (B,3) mm or None.
        Returns penalty (B,R) mm^2 (0 where invalid) and valid (B,R) bool; with return_var also
        var_u (B,R) mm^2, the variance of the displacement over the region (translation removed)."""
        B, shape = ddf.shape[0], ddf.shape[2:]
        sp = (spacing.view(B, 3, 1).double() if spacing is not None
              else torch.ones(B, 3, 1, dtype=torch.float64, device=ddf.device))
        x = self.grid(shape, ddf.device).flatten(1)[None] * sp            # (B,3,N) mm, constant
        u = ddf.double().flatten(2) * sp                                   # (B,3,N) mm
        m = masks.detach().double().flatten(2)                             # (B,R,N)
        n = m.sum(-1)
        valid = n >= self.min_vox
        nn_ = n.clamp(min=1.0)
        cx = torch.einsum("brn,bkn->brk", m, x) / nn_[..., None]          # (B,R,3)
        xc = x[:, None] - cx[..., None]                                    # (B,R,3,N)
        mxc = m[:, :, None] * xc
        Sxx = torch.einsum("brin,brjn->brij", mxc, xc) / nn_[..., None, None]
        Sxu = torch.einsum("brin,bjn->brij", mxc, u) / nn_[..., None, None]
        mu = torch.einsum("brn,bjn->brj", m, u) / nn_[..., None]
        var_u = torch.einsum("brn,bn->br", m, (u * u).sum(1)) / nn_ - (mu * mu).sum(-1)
        eye = torch.eye(3, dtype=torch.float64, device=ddf.device)
        G = torch.linalg.solve(Sxx + self.ridge * eye, Sxu)               # u - mu ~ G^T (x - c)
        affine_res = (var_u - (Sxu * G).sum((-2, -1))).clamp(min=0)
        if self.mode == "affine":
            dev = affine_res
        else:
            A = eye + G.transpose(-1, -2)
            E = A.transpose(-1, -2) @ A - eye
            strain = (E ** 2).sum((-2, -1)) * torch.diagonal(Sxx, dim1=-2, dim2=-1).sum(-1) / 12.0
            dev = affine_res + strain
        pen = torch.where(valid, dev, torch.zeros_like(affine_res))
        if return_var:
            return pen.float(), valid, torch.where(valid, var_u.clamp(min=0), torch.zeros_like(var_u)).float()
        return pen.float(), valid


class StiffRegLoss(torch.nn.Module):
    """L = mean_k (1 - Dice_k) + alpha LNCC + beta bending + gamma EPE
           + sum_r rho(s_r) * rigidity_r                                  (rigidity in mm^2)

    Organ Dice weights are equal (no priority); the per-pair stiffness s (B, R) decides
    which regions are held near-rigid. rho: src/stiffness.py:stiffness_to_weight.

    norm='abs' (original): rigidity_r in mm^2, summed over regions. Its scale grows with the
        square of the motion, so even the true motion of a stiff organ (~2 mm from rigid on the
        synthetic pairs, i.e. ~4 mm^2 x rho) dwarfs the Dice term (<= 1) and the cheapest
        solution is the zero field everywhere (observed: runs_reg/stiff collapsed to identity).
    norm='rel': rigidity_r / (var_u_r + eps), the FRACTION of the region's displacement variance
        that is not rigid (in [0, ~1]), averaged over the regions that are both present and
        stiffened (rho > 0). Shrinking the whole field no longer lowers it, so the network has to
        make the stiff region move rigidly instead of not moving. eps (mm^2) keeps it finite for
        a near-zero field; keep it well below typical organ displacement variances.
    mode: 'rigid' (stiff region = rigid map) or 'affine' (stiff region = affine map; see RegionRigidity).
    detach_den (rel only): stop the gradient through var_u in the denominator. With a live
        denominator the network can lower the penalty by ADDING motion that the penalty ignores
        (extra rotation in rigid mode; any rotation/scaling/shear in affine mode), which inflates
        var_u -- observed on AS data with stiff_v2 (stiff organs ended below identity Dice).
    """

    def __init__(self, alpha=1.0, beta=1.0, gamma=0.1, rho_max=10.0, rho_decades=3.0,
                 ridge=1e-2, min_vox=50, lncc_kernel=7, norm="abs", eps=0.1, mode="rigid", detach_den=False):
        super().__init__()
        if norm not in ("abs", "rel"):
            raise ValueError(f"norm must be 'abs' or 'rel', got {norm!r}")
        self.base = RegLoss(lam=0.0, alpha=alpha, beta=beta, gamma=gamma, lncc_kernel=lncc_kernel)
        self.rigidity = RegionRigidity(ridge=ridge, min_vox=min_vox, mode=mode)
        self.rho_max, self.rho_decades = rho_max, rho_decades
        self.norm, self.eps, self.detach_den = norm, eps, detach_den
        self.rho_scale = 1.0        # training warm-up 0 -> 1 (rho_schedule in the train scripts)

    def forward(self, warped_onehot, fixed_onehot, moving_onehot, warped_img, fixed_img, ddf, stiffness,
                gt_ddf=None, has_ddf=None, spacing=None):
        """*_onehot: (B, K, ...) foreground organs only; stiffness: (B, R) in [0, 1]."""
        from src.stiffness import region_masks, stiffness_to_weight
        no_prompt = fixed_onehot.new_zeros(fixed_onehot.shape[:2])
        total, parts = self.base(warped_onehot, fixed_onehot, moving_onehot, no_prompt, warped_img, fixed_img,
                                 ddf, gt_ddf, has_ddf, spacing, lam=0.0)
        pen, valid, var_u = self.rigidity(ddf, region_masks(fixed_onehot), spacing, return_var=True)
        rho = self.rho_scale * stiffness_to_weight(stiffness.to(pen), self.rho_max, self.rho_decades)
        den = var_u.detach() if self.detach_den else var_u
        rel = pen / (den + self.eps)        # non-rigid (or non-affine) fraction of the region's motion
        if self.norm == "abs":
            l_rig = (rho * pen).sum(1).mean()
        else:
            active = (valid & (rho > 0)).to(pen)
            l_rig = ((rho * rel * active).sum(1) / active.sum(1).clamp(min=1)).mean()
        parts["rig_rel"] = ((rel.detach() * valid).sum() / valid.sum().clamp(min=1)).item()
        parts["rigid"] = l_rig.item()
        # unweighted RMS deviation from rigid, averaged over regions that are present (for logging)
        parts["rig_rms_mm"] = (pen.clamp(min=0).sqrt() * valid).sum().item() / max(int(valid.sum()), 1)
        return total + l_rig, parts


# ---------------------------------------------------------------- language instructions (3 tasks)

class InstructRegLoss(torch.nn.Module):
    """Loss defined by each pair's ground-truth deformation program c (src/instructions.py):

    L = mean_k (1 - Dice_k)                                  organs weighted equally
        + alpha * sum_x W(x) LNCC(x) / sum_x W(x)            trust:   W = prod_t (1 - (1 - trust_t) M_t)
        + beta  * mean_x B(x) bending(x)                     B = (1 + kappa (1 - W)) (1 - (1 - eps) S)
        + gamma * EPE (synthetic pairs)
        + sum_r rho(stiff_r) * dist_to_rigid_r^2             deform: stiffness (as StiffRegLoss)

    M_t: trust target t (organ region from the fixed labels, or the simulated gas / catheter
    mask), dilated by the LNCC half-window because every window touching it is corrupted.
    Where the image is not trusted, similarity is switched off and smoothness raised (kappa),
    so the field there is interpolated from its surroundings.
    S(x) = max_i slide_i band_i(x), band_i = (dilated organ a) & (dilated organ b): where sliding
    is allowed the smoothness weight drops to eps at the interface, so the field may shear there.
    Prior fields (task 2) have no loss term of their own: they are input only, and are useful
    only when the image is ambiguous. With no instruction, W = B = 1 and stiff = 0, which is the
    plain (equal-weight) registration loss.
    """

    def __init__(self, alpha=1.0, beta=1.0, gamma=0.1, rho_max=10.0, rho_decades=3.0, kappa=4.0,
                 slide_eps=0.05, slide_band_mm=4.0, ridge=1e-2, min_vox=50, lncc_kernel=7, norm="rel", eps=0.1):
        """norm/eps: rigidity normalisation, as in StiffRegLoss ('abs' collapses to the zero field)."""
        super().__init__()
        if norm not in ("abs", "rel"):
            raise ValueError(f"norm must be 'abs' or 'rel', got {norm!r}")
        self.norm, self.eps = norm, eps
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.rho_max, self.rho_decades = rho_max, rho_decades
        self.rho_scale = 1.0        # training warm-up 0 -> 1 (rho_schedule in the train scripts)
        self.kappa, self.slide_eps, self.slide_band_mm = kappa, slide_eps, slide_band_mm
        self.lncc = LNCCLoss(kernel_size=lncc_kernel)
        self.bending = BendingEnergyLoss()
        self.rigidity = RegionRigidity(ridge=ridge, min_vox=min_vox)

    def maps(self, c, fixed_onehot, art, spacing):
        """Trust map W and bending weight map B, both (B,1,D,H,W), from the program c (B,F)."""
        from src.instructions import FIDX, INTERFACES, TRUST_TARGETS
        from src.stiffness import REGION_NAMES, region_masks
        reg = region_masks(fixed_onehot).float()
        W = torch.ones_like(reg[:, :1])
        trust = c[:, [FIDX[f"trust_{t}"] for t in TRUST_TARGETS]].clamp(0, 1)
        if (trust < 1).any():
            k = self.lncc.k
            M = F.max_pool3d(torch.cat([reg, art.float()], 1), k, stride=1, padding=k // 2)   # REGIONS + ARTEFACTS
            W = torch.prod(1 - (1 - trust)[:, :, None, None, None] * M, dim=1, keepdim=True)
        S = torch.zeros_like(W)
        slide = c[:, [FIDX[f"slide_{i}"] for i in INTERFACES]].clamp(0, 1)
        if (slide > 0).any():
            sp = spacing[0].tolist() if spacing is not None else [1.0, 1.0, 1.0]
            r = [max(1, int(round(self.slide_band_mm / float(s)))) for s in sp]
            dil = F.max_pool3d(reg, tuple(2 * x + 1 for x in r), stride=1, padding=tuple(r))
            for j, (a, b) in enumerate(INTERFACES.values()):
                band = dil[:, REGION_NAMES.index(a)] * dil[:, REGION_NAMES.index(b)]
                S = torch.maximum(S, slide[:, j, None, None, None, None] * band[:, None])
        Bw = (1 + self.kappa * (1 - W)) * (1 - (1 - self.slide_eps) * S)
        return W, Bw

    def forward(self, warped_onehot, fixed_onehot, moving_onehot, warped_img, fixed_img, ddf, program, art,
                gt_ddf=None, has_ddf=None, spacing=None):
        """*_onehot: (B,K,...) foreground organs; program: (B,F) ground-truth program; art: (B,2,...) masks."""
        from src.instructions import FIDX
        from src.stiffness import REGION_NAMES, region_masks, stiffness_to_weight
        dims = tuple(range(2, fixed_onehot.dim()))
        present = ((fixed_onehot.sum(dims) > 0) & (moving_onehot.sum(dims) > 0)).float()
        w = present / present.sum(1, keepdim=True).clamp(min=1)
        l_seg = (w * (1 - soft_dice(warped_onehot, fixed_onehot))).sum(1).mean()
        W, Bw = self.maps(program, fixed_onehot, art, spacing)
        l_sim = self.lncc(warped_img, fixed_img, W) if self.alpha > 0 else ddf.new_zeros(())
        l_reg = self.bending(ddf, Bw) if self.beta > 0 else ddf.new_zeros(())
        l_ddf = ddf.new_zeros(())
        if self.gamma > 0 and gt_ddf is not None and has_ddf is not None and has_ddf.sum() > 0:
            sp = spacing.view(-1, 3, 1, 1, 1) if spacing is not None else 1.0
            epe = (((ddf - gt_ddf) * sp) ** 2).sum(1).add(1e-8).sqrt().flatten(1).mean(1)
            l_ddf = (epe * has_ddf).sum() / has_ddf.sum()
        pen, valid, var_u = self.rigidity(ddf, region_masks(fixed_onehot), spacing, return_var=True)
        stiff = program[:, [FIDX[f"stiff_{r}"] for r in REGION_NAMES]].clamp(0, 1)
        rho = self.rho_scale * stiffness_to_weight(stiff.to(pen), self.rho_max, self.rho_decades)
        if self.norm == "abs":
            l_rig = (rho * pen).sum(1).mean()
        else:                                   # non-rigid FRACTION of each stiffened region's motion
            active = (valid & (rho > 0)).to(pen)
            l_rig = ((rho * pen / (var_u + self.eps) * active).sum(1) / active.sum(1).clamp(min=1)).mean()
        total = l_seg + self.alpha * l_sim + self.beta * l_reg + self.gamma * l_ddf + l_rig
        return total, {"seg": l_seg.item(), "sim": l_sim.item(), "bend": l_reg.item(), "epe": l_ddf.item(),
                       "rigid": l_rig.item()}
