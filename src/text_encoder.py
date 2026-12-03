"""Frozen sentence encoder (HuggingFace transformers, mean pooling, L2-normalised).

Default model: a biomedical sentence-embedding model. Alternatives worth trying:
  - "pritamdeka/S-PubMedBert-MS-MARCO"                  (default)
  - "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
  - "emilyalsentzer/Bio_ClinicalBERT"
Embeddings are computed once and stored in the prompt bank, so the text model is
never part of training.
"""
from typing import List

import numpy as np

DEFAULT_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"


def encode_texts(texts: List[str], model_name: str = DEFAULT_MODEL, device: str = None,
                 batch_size: int = 64) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=64,
                      return_tensors="pt").to(device)
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1).clamp(min=1)
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    return np.concatenate(out, 0).astype(np.float32)
