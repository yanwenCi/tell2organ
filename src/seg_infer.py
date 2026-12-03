"""Shared inference helpers for training-time validation and evaluation."""
from typing import Optional

import numpy as np
import torch

from src.organs import ORGAN_IDS
from src.prompts import PromptBank

# Fixed derangement for the shuffled-prompt control: slot k receives organ k+1 (cyclic).
SHUFFLE_PERM = ORGAN_IDS[1:] + ORGAN_IDS[:1]


def organ_prompts(model, organs, bank: Optional[PromptBank], device, heldout: bool = False,
                  rng: Optional[np.random.Generator] = None) -> torch.Tensor:
    """Prompt tensor for a list of organs: ids, or bank embeddings (canonical row,
    or a random held-out row when heldout=True)."""
    mode = model.prompt_encoder.mode
    if mode == "id":
        return torch.tensor(list(organs), dtype=torch.long, device=device)
    assert bank is not None, "text prompt mode needs --text_bank"
    if heldout:
        rng = rng or np.random.default_rng(0)
        idx = [bank.sample_for_organ(k, rng, heldout=True) for k in organs]
    else:
        idx = [bank.canonical([k]) for k in organs]
    return torch.from_numpy(bank.emb[idx]).to(device)


@torch.no_grad()
def predict_probs(model, x: torch.Tensor, bank: Optional[PromptBank] = None, control: str = "correct",
                  rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Per-organ foreground probabilities (8, D, H, W) for a single image x (1,1,D,H,W).

    MC: one-hot of argmax (so thresholding is a no-op and organs are exclusive).
    ML: sigmoid of channel k.
    COND: sigmoid of the logit for prompt k, with prompt controls:
        correct  - prompt k for slot k
        null     - FiLM disabled (gamma=beta=0); the same output fills every slot
        shuffled - slot k receives the prompt of organ SHUFFLE_PERM[k]
        heldout  - held-out templates/synonyms (text mode only)
    """
    kind = model.kind
    if kind == "mc":
        logits = model(x)
        lab = logits.argmax(1)[0]
        return torch.stack([(lab == k).float() for k in ORGAN_IDS]).cpu().numpy()
    if kind == "ml":
        return torch.sigmoid(model(x))[0].float().cpu().numpy()
    if control == "null":
        p = torch.sigmoid(model(x, None, null=True))[0, 0].float().cpu().numpy()
        return np.repeat(p[None], len(ORGAN_IDS), axis=0)
    organs = SHUFFLE_PERM if control == "shuffled" else ORGAN_IDS
    prompts = organ_prompts(model, organs, bank, x.device, heldout=(control == "heldout"), rng=rng)
    return torch.sigmoid(model.forward_multi(x, prompts))[0].float().cpu().numpy()
