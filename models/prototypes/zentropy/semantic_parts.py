from typing import Dict, Tuple

import torch
from torch import nn

from .decision_system import DecisionSystem


class SemanticPartZEntropy(nn.Module):
    """Semantic part cluster layer Zentropy inside each RoI.

    This lightweight implementation clusters RoI patch descriptors into a small
    number of foreground-aware parts and rewards channels that are stable inside
    parts while separating different parts.
    """

    def __init__(self, num_parts: int = 3, iterations: int = 5, foreground_weight: float = 0.7) -> None:
        super().__init__()
        self.num_parts = num_parts
        self.iterations = iterations
        self.foreground_weight = foreground_weight

    def forward(self, system: DecisionSystem) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        features = system.roi_features
        batch, channels, height, width = features.shape
        patch_features = features.flatten(2).transpose(1, 2).contiguous()
        foreground_mask = (system.region_masks["core"] + system.region_masks["boundary"]).clamp(0, 1)
        foreground_mask = foreground_mask.flatten(1)
        valid_mask = system.region_masks.get("valid")
        if valid_mask is None:
            valid_mask = torch.ones(
                batch,
                1,
                height,
                width,
                device=features.device,
                dtype=features.dtype,
            )
        valid_mask = valid_mask.flatten(1) > 0

        part_labels = []
        part_zentropy = []
        for sample_index in range(batch):
            sample_features = patch_features[sample_index]
            sample_weights = foreground_mask[sample_index]
            sample_valid = valid_mask[sample_index]
            labels = self._cluster_parts(sample_features, sample_weights, sample_valid)
            entropy = self._sample_part_zentropy(sample_features, labels, sample_weights, sample_valid, channels)
            part_labels.append(labels)
            part_zentropy.append(entropy)

        semantic_part_zentropy = torch.stack(part_zentropy, dim=0)
        semantic_part_zentropy = self._normalize_per_sample(semantic_part_zentropy)
        part_labels_tensor = torch.stack(part_labels, dim=0).reshape(batch, height, width)

        debug = {
            "semantic_part_zentropy": semantic_part_zentropy.detach(),
            "semantic_part_labels": part_labels_tensor.detach(),
        }
        return semantic_part_zentropy, debug

    def _cluster_parts(
        self,
        patch_features: torch.Tensor,
        foreground_weights: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        valid_indices = torch.nonzero(valid_mask, as_tuple=False).flatten()
        labels = torch.zeros(patch_features.shape[0], device=patch_features.device, dtype=torch.long)
        if valid_indices.numel() == 0:
            return labels
        valid_features = patch_features[valid_indices]
        valid_weights = foreground_weights[valid_indices]
        patch_count = valid_features.shape[0]
        k = min(self.num_parts, patch_count)
        normalized = torch.nn.functional.normalize(valid_features, dim=1)

        ranked = torch.argsort(valid_weights, descending=True)
        seed_indices = ranked[:k]
        if seed_indices.numel() < k:
            seed_indices = torch.arange(k, device=patch_features.device)
        centers = normalized[seed_indices].clone()

        valid_labels = torch.zeros(patch_count, device=patch_features.device, dtype=torch.long)
        for _ in range(self.iterations):
            distance = torch.cdist(normalized, centers, p=2)
            valid_labels = distance.argmin(dim=1)
            updated_centers = []
            for part_id in range(k):
                mask = valid_labels == part_id
                if not bool(mask.any()):
                    updated_centers.append(centers[part_id])
                    continue
                weights = valid_weights[mask].clamp_min(1e-3)[:, None]
                center = (normalized[mask] * weights).sum(dim=0) / weights.sum()
                updated_centers.append(torch.nn.functional.normalize(center, dim=0))
            centers = torch.stack(updated_centers, dim=0)

        labels[valid_indices] = valid_labels
        return labels

    def _sample_part_zentropy(
        self,
        patch_features: torch.Tensor,
        labels: torch.Tensor,
        foreground_weights: torch.Tensor,
        valid_mask: torch.Tensor,
        channels: int,
    ) -> torch.Tensor:
        part_means = []
        within_vars = []
        valid_labels = labels[valid_mask]
        if valid_labels.numel() == 0:
            return torch.zeros(channels, device=patch_features.device, dtype=patch_features.dtype)
        for part_id in torch.unique(valid_labels, sorted=True):
            mask = (labels == part_id) & valid_mask
            values = patch_features[mask]
            weights = foreground_weights[mask].clamp_min(1e-3)[:, None]
            mean = (values * weights).sum(dim=0) / weights.sum()
            var = (((values - mean) ** 2) * weights).sum(dim=0) / weights.sum()
            part_means.append(mean)
            within_vars.append(var)

        if len(part_means) <= 1:
            return torch.zeros(channels, device=patch_features.device, dtype=patch_features.dtype)

        means = torch.stack(part_means, dim=0)
        within = torch.stack(within_vars, dim=0).mean(dim=0)
        between = means.var(dim=0, unbiased=False)
        part_zentropy = within / (between + 1e-6)
        background_penalty = self._background_penalty(patch_features, foreground_weights, valid_mask)
        return part_zentropy + (1.0 - self.foreground_weight) * background_penalty

    def _background_penalty(
        self,
        patch_features: torch.Tensor,
        foreground_weights: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        background_mask = (foreground_weights <= 0) & valid_mask
        foreground_mask = (foreground_weights > 0) & valid_mask
        if not bool(background_mask.any()) or not bool(foreground_mask.any()):
            return torch.zeros(patch_features.shape[1], device=patch_features.device, dtype=patch_features.dtype)
        foreground_mean = patch_features[foreground_mask].mean(dim=0)
        background_mean = patch_features[background_mask].mean(dim=0)
        separation = (foreground_mean - background_mean).abs()
        return 1.0 / (separation + 1e-6)

    def _normalize_per_sample(self, values: torch.Tensor) -> torch.Tensor:
        min_values = values.amin(dim=1, keepdim=True)
        max_values = values.amax(dim=1, keepdim=True)
        return (values - min_values) / (max_values - min_values + 1e-6)
