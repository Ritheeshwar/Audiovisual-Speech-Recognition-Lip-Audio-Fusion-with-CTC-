"""
Shared utility functions.
"""

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def greedy_ctc_decode(logits: torch.Tensor, itos: dict, blank_id: int = 0) -> list[str]:
    """
    Greedy CTC decoder: argmax, collapse repeated tokens, strip blanks.

    Args:
        logits:   T x B x vocab_size
        itos:     index-to-char mapping (1-indexed, 0 = blank)
        blank_id: index used for CTC blank token

    Returns:
        List of decoded strings, one per batch element.
    """
    probs = torch.argmax(logits, dim=-1)  # T x B
    preds = []
    for b in range(probs.shape[1]):
        seq = probs[:, b].cpu().numpy().tolist()
        out = []
        prev = None
        for s in seq:
            if s != prev and s != blank_id:
                out.append(itos.get(int(s), "?"))
            prev = s
        preds.append("".join(out))
    return preds
