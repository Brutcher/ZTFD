from typing import Dict, Tuple

import torch
from torch import nn

from .decision_system import DecisionSystem


class ChannelRedundancyEstimator(nn.Module):
    """Estimate channel redundancy from RoI patch responses."""

    def __init__(self, topk: int = 16) -> None:
        super().__init__()
        self.topk = topk

    def forward(self, system: DecisionSystem, base_importance: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        features = system.condition_attributes.transpose(1, 2).contiguous()
        redundancy_penalty = torch.zeros_like(base_importance)
        valid_mask = system.region_masks.get("valid")
        if valid_mask is not None:
            valid_mask = valid_mask.flatten(1) > 0

        for sample_index in range(features.shape[0]):
            sample_features = features[sample_index]
            if valid_mask is not None:
                sample_features = sample_features[:, valid_mask[sample_index]]
                if sample_features.shape[1] == 0:
                    continue
            sample_importance = base_importance[sample_index]
            topk = min(self.topk, sample_features.shape[0])
            top_indices = torch.topk(sample_importance, k=topk).indices
            selected = sample_features[top_indices]
            selected = selected - selected.mean(dim=1, keepdim=True)
            selected = selected / (selected.norm(dim=1, keepdim=True) + 1e-6)
            corr = (selected @ selected.t()).abs()
            corr.fill_diagonal_(0.0)
            top_penalty = corr.max(dim=1).values
            redundancy_penalty[sample_index, top_indices] = top_penalty

        debug = {
            "redundancy_penalty": redundancy_penalty.detach(),
        }
        return redundancy_penalty, debug
