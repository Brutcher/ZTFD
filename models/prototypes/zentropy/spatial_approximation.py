from typing import Dict, Tuple

import torch
from torch import nn

from .decision_system import DecisionSystem


class SpatialApproximationZEntropy(nn.Module):
    """Spatial approximation layer Zentropy over core/boundary/background."""

    def forward(self, system: DecisionSystem) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        features = system.roi_features
        masks = system.region_masks

        core_mean, core_var = self._masked_mean_var(features, masks["core"])
        background_mean, background_var = self._masked_mean_var(features, masks["background"])
        _, boundary_var = self._masked_mean_var(features, masks["boundary"])

        separation = (core_mean - background_mean).abs()
        within_uncertainty = core_var + background_var + 0.5 * boundary_var
        spatial_zentropy = within_uncertainty / (separation + 1e-6)
        spatial_zentropy = self._normalize_per_sample(spatial_zentropy)

        debug = {
            "spatial_zentropy": spatial_zentropy.detach(),
            "spatial_core_background_separation": separation.detach(),
            "spatial_within_uncertainty": within_uncertainty.detach(),
        }
        return spatial_zentropy, debug

    def _masked_mean_var(self, values: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        count = mask.sum(dim=(2, 3)).clamp_min(1.0)
        mean = (values * mask).sum(dim=(2, 3)) / count
        variance = (((values - mean[:, :, None, None]) ** 2) * mask).sum(dim=(2, 3)) / count
        return mean, variance

    def _normalize_per_sample(self, values: torch.Tensor) -> torch.Tensor:
        min_values = values.amin(dim=1, keepdim=True)
        max_values = values.amax(dim=1, keepdim=True)
        return (values - min_values) / (max_values - min_values + 1e-6)
