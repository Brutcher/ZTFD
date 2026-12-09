from typing import Dict

import torch
from torch import nn


class AttentionRegionBuilder(nn.Module):
    """Discretize RoI attention into rough-set decision regions."""

    def __init__(self, background_quantile: float = 0.30, core_quantile: float = 0.70) -> None:
        super().__init__()
        if not 0.0 < background_quantile < core_quantile < 1.0:
            raise ValueError("quantiles must satisfy 0 < background < core < 1")
        self.background_quantile = background_quantile
        self.core_quantile = core_quantile

    def forward(self, roi_attention: torch.Tensor, valid_mask: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        if roi_attention.dim() != 4 or roi_attention.shape[1] != 1:
            raise ValueError("roi_attention must be [B, 1, H, W]")
        if valid_mask is not None:
            if valid_mask.dim() != 4 or valid_mask.shape[1] != 1:
                raise ValueError("valid_mask must be [B, 1, H, W]")
            if valid_mask.shape[0] != roi_attention.shape[0] or valid_mask.shape[-2:] != roi_attention.shape[-2:]:
                raise ValueError("valid_mask must match roi_attention batch and spatial size")

        if valid_mask is None:
            valid = torch.ones_like(roi_attention, dtype=torch.bool)
        else:
            valid = valid_mask.to(dtype=torch.bool)

        attention, low, high = self._normalize_attention(roi_attention, valid)

        background = (attention < low) & valid
        core = (attention >= high) & valid
        boundary = valid & ~(background | core)

        decision_labels = torch.ones_like(attention, dtype=torch.long)
        decision_labels[background] = 0
        decision_labels[core] = 2

        masks = {
            "background": background.to(attention.dtype),
            "boundary": boundary.to(attention.dtype),
            "core": core.to(attention.dtype),
            "valid": valid.to(attention.dtype),
            "decision_labels": decision_labels[:, 0],
            "normalized_attention": attention,
        }
        masks["decision_region_counts"] = torch.stack(
            [
                masks["core"].sum(dim=(1, 2, 3)),
                masks["boundary"].sum(dim=(1, 2, 3)),
                masks["background"].sum(dim=(1, 2, 3)),
            ],
            dim=1,
        )
        return masks

    def _normalize_attention(
        self,
        attention: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normalized = torch.zeros_like(attention)
        lows = []
        highs = []
        for sample_index in range(attention.shape[0]):
            sample_valid = valid[sample_index]
            values = attention[sample_index][sample_valid]
            if values.numel() == 0:
                sample_valid = torch.ones_like(sample_valid, dtype=torch.bool)
                values = attention[sample_index][sample_valid]
            min_value = values.min()
            max_value = values.max()
            normalized_values = (values - min_value) / (max_value - min_value + 1e-6)
            normalized[sample_index][sample_valid] = normalized_values
            lows.append(torch.quantile(normalized_values, self.background_quantile))
            highs.append(torch.quantile(normalized_values, self.core_quantile))
        low = torch.stack(lows).view(-1, 1, 1, 1)
        high = torch.stack(highs).view(-1, 1, 1, 1)
        return normalized, low, high
