from typing import Dict, Tuple

import torch
from torch import nn

from .decision_system import DecisionSystem


class InstancePatchZEntropy(nn.Module):
    """Instance patch layer Zentropy for K-shot class-wise stability."""

    def __init__(self, stability_temperature: float = 1.0) -> None:
        super().__init__()
        self.stability_temperature = stability_temperature

    def forward(self, system: DecisionSystem) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        valid_mask = system.region_masks.get("valid")
        if valid_mask is None:
            pooled = system.roi_features.mean(dim=(2, 3))
        else:
            valid = valid_mask.to(system.roi_features.dtype)
            pooled = (system.roi_features * valid).sum(dim=(2, 3)) / valid.sum(dim=(2, 3)).clamp_min(1.0)
        instance_zentropy = torch.zeros_like(pooled)

        for class_id in torch.unique(system.labels, sorted=True):
            mask = system.labels == class_id
            if int(mask.sum()) <= 1:
                continue
            class_vectors = pooled[mask]
            channel_var = class_vectors.var(dim=0, unbiased=False)
            normalized_var = channel_var / (channel_var.mean() + 1e-6)
            instance_zentropy[mask] = normalized_var

        instance_zentropy = self._normalize_per_sample(instance_zentropy)
        stability = torch.exp(-instance_zentropy / self.stability_temperature).clamp(0.0, 1.0)
        debug = {
            "instance_patch_zentropy": instance_zentropy.detach(),
            "instance_patch_stability": stability.detach(),
        }
        return instance_zentropy, stability, debug

    def _normalize_per_sample(self, values: torch.Tensor) -> torch.Tensor:
        min_values = values.amin(dim=1, keepdim=True)
        max_values = values.amax(dim=1, keepdim=True)
        return (values - min_values) / (max_values - min_values + 1e-6)
