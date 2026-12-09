from typing import Dict, Tuple

import torch
from torch import nn


class ChannelImportanceSelector(nn.Module):
    """Combine multi-granularity Zentropy into soft channel weights."""

    def __init__(
        self,
        entropy_strength: float = 2.0,
        spatial_weight: float = 0.45,
        semantic_weight: float = 0.25,
        instance_weight: float = 0.3,
        redundancy_strength: float = 0.25,
    ) -> None:
        super().__init__()
        self.entropy_strength = entropy_strength
        self.spatial_weight = spatial_weight
        self.semantic_weight = semantic_weight
        self.instance_weight = instance_weight
        self.redundancy_strength = redundancy_strength

    def forward(
        self,
        spatial_zentropy: torch.Tensor,
        semantic_zentropy: torch.Tensor,
        instance_zentropy: torch.Tensor,
        instance_stability: torch.Tensor,
        redundancy_penalty: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        total_zentropy = (
            self.spatial_weight * spatial_zentropy
            + self.semantic_weight * semantic_zentropy
            + self.instance_weight * instance_zentropy
        )
        total_zentropy = self._normalize_per_sample(total_zentropy)

        inner_importance = self._inner_importance(total_zentropy)
        outer_importance = self._outer_importance(
            spatial_zentropy=spatial_zentropy,
            semantic_zentropy=semantic_zentropy,
            instance_zentropy=instance_zentropy,
        )
        importance_score = self._normalize_per_sample(0.5 * inner_importance + 0.5 * outer_importance)

        soft_importance = torch.exp(-self.entropy_strength * total_zentropy) * importance_score
        if redundancy_penalty is None:
            redundancy_penalty = torch.zeros_like(soft_importance)
        redundancy_factor = (1.0 - self.redundancy_strength * redundancy_penalty).clamp(0.0, 1.0)
        channel_weights = (soft_importance * instance_stability * redundancy_factor).clamp(0.0, 1.0)

        debug = {
            "total_zentropy": total_zentropy.detach(),
            "soft_importance": soft_importance.detach(),
            "inner_importance": inner_importance.detach(),
            "outer_importance": outer_importance.detach(),
            "importance_score": importance_score.detach(),
            "redundancy_factor": redundancy_factor.detach(),
            "zentropy_weights": torch.tensor(
                [self.spatial_weight, self.semantic_weight, self.instance_weight],
                device=total_zentropy.device,
                dtype=total_zentropy.dtype,
            ),
        }
        return channel_weights, debug

    def _normalize_per_sample(self, values: torch.Tensor) -> torch.Tensor:
        min_values = values.amin(dim=1, keepdim=True)
        max_values = values.amax(dim=1, keepdim=True)
        return (values - min_values) / (max_values - min_values + 1e-6)

    def _inner_importance(self, total_zentropy: torch.Tensor) -> torch.Tensor:
        mean_entropy = total_zentropy.mean(dim=1, keepdim=True)
        return (mean_entropy - total_zentropy).clamp_min(0.0)

    def _outer_importance(
        self,
        spatial_zentropy: torch.Tensor,
        semantic_zentropy: torch.Tensor,
        instance_zentropy: torch.Tensor,
    ) -> torch.Tensor:
        spatial_gain = 1.0 - spatial_zentropy
        semantic_gain = 1.0 - semantic_zentropy
        instance_gain = 1.0 - instance_zentropy
        return (
            self.spatial_weight * spatial_gain
            + self.semantic_weight * semantic_gain
            + self.instance_weight * instance_gain
        ).clamp(0.0, 1.0)
