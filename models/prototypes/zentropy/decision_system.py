from dataclasses import dataclass
from typing import Dict

import torch
from torch import nn


@dataclass
class DecisionSystem:
    """Neighborhood rough-set decision system for one support batch."""

    condition_attributes: torch.Tensor
    decision_labels: torch.Tensor
    region_masks: Dict[str, torch.Tensor]
    labels: torch.Tensor
    roi_features: torch.Tensor
    roi_attention: torch.Tensor


class DecisionSystemBuilder(nn.Module):
    """Build U, C, D from RoI features and attention regions."""

    def forward(
        self,
        roi_features: torch.Tensor,
        roi_attention: torch.Tensor,
        labels: torch.Tensor,
        region_masks: Dict[str, torch.Tensor],
    ) -> DecisionSystem:
        if roi_features.dim() != 4:
            raise ValueError("roi_features must be [B, C, H, W]")
        if roi_attention.dim() != 4 or roi_attention.shape[1] != 1:
            raise ValueError("roi_attention must be [B, 1, H, W]")
        if roi_attention.shape[0] != roi_features.shape[0] or roi_attention.shape[-2:] != roi_features.shape[-2:]:
            raise ValueError("roi_attention must match roi_features batch and spatial size")
        if labels.dim() != 1 or labels.numel() != roi_features.shape[0]:
            raise ValueError("labels must be [B] and match roi_features batch size")

        condition_attributes = roi_features.flatten(2).transpose(1, 2).contiguous()
        decision_labels = region_masks["decision_labels"].flatten(1).contiguous()

        return DecisionSystem(
            condition_attributes=condition_attributes,
            decision_labels=decision_labels,
            region_masks=region_masks,
            labels=labels,
            roi_features=roi_features,
            roi_attention=roi_attention,
        )
