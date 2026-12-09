from typing import Dict, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class RelationalAlignmentLoss(nn.Module):
    """Align visual/text prototype relation structures with cosine distances."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, visual_feat: torch.Tensor, text_feat: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor | bool]]:
        self._validate_inputs(visual_feat, text_feat)

        num_prototypes = visual_feat.shape[-2]
        visual_distance = pairwise_cosine_distance(visual_feat)
        text_distance = pairwise_cosine_distance(text_feat)

        if num_prototypes < 2:
            loss = visual_feat.new_zeros(())
            debug = {
                "valid": False,
                "visual_distance_matrix": visual_distance.detach(),
                "text_distance_matrix": text_distance.detach(),
            }
            return loss, debug

        visual_norm = normalize_distance_matrix(visual_distance, eps=self.eps)
        text_norm = normalize_distance_matrix(text_distance, eps=self.eps)
        loss = F.mse_loss(visual_norm, text_norm)
        debug = {
            "valid": True,
            "visual_distance_matrix": visual_distance.detach(),
            "text_distance_matrix": text_distance.detach(),
            "visual_distance_normalized": visual_norm.detach(),
            "text_distance_normalized": text_norm.detach(),
        }
        return loss, debug

    def _validate_inputs(self, visual_feat: torch.Tensor, text_feat: torch.Tensor) -> None:
        if visual_feat.dim() not in {2, 3}:
            raise ValueError("visual_feat must be [N, D] or [B, N, D]")
        if text_feat.dim() != visual_feat.dim():
            raise ValueError("text_feat must have the same rank as visual_feat")
        if visual_feat.shape[:-1] != text_feat.shape[:-1]:
            raise ValueError("visual_feat and text_feat must share batch/prototype dimensions")


def pairwise_cosine_distance(features: torch.Tensor) -> torch.Tensor:
    normalized = F.normalize(features.float(), dim=-1)
    similarity = normalized @ normalized.transpose(-1, -2)
    return 1.0 - similarity


def normalize_distance_matrix(distance: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if distance.shape[-1] < 2:
        return distance
    mask = ~torch.eye(distance.shape[-1], dtype=torch.bool, device=distance.device)
    while mask.dim() < distance.dim():
        mask = mask.unsqueeze(0)
    off_diagonal = distance.masked_select(mask)
    mean = off_diagonal.mean().clamp_min(eps)
    return distance / mean
