from typing import Dict, Tuple

import torch
from torch import nn

from models.prototypes.zentropy import (
    AttentionRegionBuilder,
    ChannelImportanceSelector,
    ChannelRedundancyEstimator,
    DecisionSystemBuilder,
    InstancePatchZEntropy,
    SemanticPartZEntropy,
    SpatialApproximationZEntropy,
)


class ZEntropyPurifier(nn.Module):
    """Multi-granularity Zentropy visual channel purifier.

    RoI features are treated as conditional attributes, while the RoI-aligned
    last-layer CLS attention map provides decision regions: core, boundary, and
    background. Stage one implements spatial approximation and instance patch
    Zentropy, then combines them into soft channel weights.
    """

    def __init__(
        self,
        entropy_strength: float = 2.0,
        stability_temperature: float = 1.0,
        background_quantile: float = 0.30,
        core_quantile: float = 0.70,
        spatial_weight: float = 0.45,
        semantic_weight: float = 0.25,
        instance_weight: float = 0.30,
        redundancy_strength: float = 0.25,
    ) -> None:
        super().__init__()
        total_weight = spatial_weight + semantic_weight + instance_weight
        if total_weight <= 0.0:
            raise ValueError("Zentropy weights must have a positive sum")
        self.region_builder = AttentionRegionBuilder(
            background_quantile=background_quantile,
            core_quantile=core_quantile,
        )
        self.decision_system_builder = DecisionSystemBuilder()
        self.spatial_zentropy = SpatialApproximationZEntropy()
        self.semantic_part_zentropy = SemanticPartZEntropy()
        self.instance_patch_zentropy = InstancePatchZEntropy(
            stability_temperature=stability_temperature,
        )
        self.redundancy_estimator = ChannelRedundancyEstimator(topk=16)
        self.channel_selector = ChannelImportanceSelector(
            entropy_strength=entropy_strength,
            spatial_weight=spatial_weight / total_weight,
            semantic_weight=semantic_weight / total_weight,
            instance_weight=instance_weight / total_weight,
            redundancy_strength=redundancy_strength,
        )

    def forward(
        self,
        roi_features: torch.Tensor,
        roi_attention: torch.Tensor,
        labels: torch.Tensor,
        residual_alpha: float | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if roi_features.dim() != 4:
            raise ValueError("roi_features must be [B, C, H, W]")
        if roi_attention.dim() != 4 or roi_attention.shape[1] != 1:
            raise ValueError("roi_attention must be [B, 1, H, W]")
        if roi_attention.shape[0] != roi_features.shape[0] or roi_attention.shape[-2:] != roi_features.shape[-2:]:
            raise ValueError("roi_attention must match roi_features batch and spatial size")
        if labels.dim() != 1 or labels.numel() != roi_features.shape[0]:
            raise ValueError("labels must be [B] and match roi_features batch size")
        if valid_mask is not None:
            if valid_mask.dim() != 4 or valid_mask.shape[1] != 1:
                raise ValueError("valid_mask must be [B, 1, H, W]")
            if valid_mask.shape[0] != roi_features.shape[0] or valid_mask.shape[-2:] != roi_features.shape[-2:]:
                raise ValueError("valid_mask must match roi_features batch and spatial size")

        decision_masks = self.region_builder(roi_attention, valid_mask=valid_mask)
        decision_system = self.decision_system_builder(
            roi_features=roi_features,
            roi_attention=roi_attention,
            labels=labels,
            region_masks=decision_masks,
        )
        spatial_zentropy, spatial_debug = self.spatial_zentropy(decision_system)
        semantic_zentropy, semantic_debug = self.semantic_part_zentropy(decision_system)
        instance_zentropy, stability, instance_debug = self.instance_patch_zentropy(decision_system)
        base_importance = 1.0 - (
            self.channel_selector.spatial_weight * spatial_zentropy
            + self.channel_selector.semantic_weight * semantic_zentropy
            + self.channel_selector.instance_weight * instance_zentropy
        )
        redundancy_penalty, redundancy_debug = self.redundancy_estimator(decision_system, base_importance)
        channel_weights, importance_debug = self.channel_selector(
            spatial_zentropy=spatial_zentropy,
            semantic_zentropy=semantic_zentropy,
            instance_zentropy=instance_zentropy,
            instance_stability=stability,
            redundancy_penalty=redundancy_penalty,
        )
        if residual_alpha is not None:
            if not 0.0 <= residual_alpha <= 1.0:
                raise ValueError("residual_alpha must be in [0, 1]")
            effective_channel_weights = 1.0 - residual_alpha + residual_alpha * channel_weights
        else:
            effective_channel_weights = channel_weights
        purified = roi_features * effective_channel_weights[:, :, None, None]

        debug_info = {
            "entropy_proxy": importance_debug["total_zentropy"],
            "stability": stability.detach(),
            "effective_channel_weights": effective_channel_weights.detach(),
            "zentropy_residual_alpha": torch.tensor(
                -1.0 if residual_alpha is None else residual_alpha,
                device=roi_features.device,
                dtype=roi_features.dtype,
            ),
            "attention_core_mask": decision_masks["core"].detach(),
            "attention_boundary_mask": decision_masks["boundary"].detach(),
            "attention_background_mask": decision_masks["background"].detach(),
            "decision_region_counts": decision_masks["decision_region_counts"].detach(),
            "decision_labels": decision_system.decision_labels.detach(),
            **spatial_debug,
            **semantic_debug,
            **instance_debug,
            **redundancy_debug,
            **importance_debug,
        }
        return purified, channel_weights, debug_info
