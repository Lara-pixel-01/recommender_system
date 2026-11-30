from __future__ import annotations

import torch
import torch.nn.functional as F


def in_batch_softmax_loss(user_vecs: torch.Tensor, item_vecs: torch.Tensor, item_ids: torch.Tensor, temperature: float = 0.07, log_q: torch.Tensor | None = None) -> torch.Tensor:
    logits = user_vecs @ item_vecs.T / temperature
    if log_q is not None:
        logits = logits - log_q[item_ids].unsqueeze(0)
    same = item_ids.unsqueeze(0) == item_ids.unsqueeze(1)
    same.fill_diagonal_(False)
    logits = logits.masked_fill(same, float("-inf"))
    labels = torch.arange(len(item_ids), device=logits.device)
    return F.cross_entropy(logits, labels)


def bpr_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    return -F.logsigmoid(pos_scores - neg_scores).mean()


def log_q_from_counts(item_pop, eps: float = 1.0) -> torch.Tensor:
    counts = torch.as_tensor(item_pop, dtype=torch.float32) + eps
    return torch.log(counts / counts.sum())
