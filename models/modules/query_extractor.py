from typing import Dict, Optional

import torch
from torch import nn

from models.backbones import DINOv2Backbone


class QueryFeatureExtractor(nn.Module):
    """Extract query image feature maps and flattened tokens."""

    def __init__(
        self,
        backbone: Optional[nn.Module] = None,
        weights_path: str = "weights/dinov2_vitb14.pth",
        dinov2_repo_dir: Optional[str] = None,
        feature_dim: int = 768,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.backbone = backbone or DINOv2Backbone(
            weights_path=weights_path,
            repo_dir=dinov2_repo_dir,
            feature_dim=feature_dim,
        )

    def forward(self, query_images: torch.Tensor) -> Dict[str, torch.Tensor]:
        if query_images.dim() != 4:
            raise ValueError("query_images must be [B, 3, H, W]")

        features = self.backbone(query_images)
        feature_map = features["feature_map"]
        if feature_map.dim() != 4 or feature_map.shape[1] != self.feature_dim:
            raise ValueError(f"feature_map must be [B, {self.feature_dim}, h, w]")

        query_tokens = feature_map.flatten(2).transpose(1, 2).contiguous()
        global_feature = features.get("global_feature")
        if global_feature is None:
            global_feature = feature_map.flatten(2).mean(dim=-1)

        attention_map = features.get("attention_map")
        if attention_map is None:
            attention_map = feature_map.new_ones(
                feature_map.shape[0],
                1,
                feature_map.shape[2],
                feature_map.shape[3],
            )
        if attention_map.dim() != 4 or attention_map.shape[1] != 1:
            raise ValueError("attention_map must be [B, 1, h, w]")

        foreground_prior = attention_map.flatten(2).squeeze(1).contiguous()
        prior_min = foreground_prior.min(dim=1, keepdim=True).values
        prior_max = foreground_prior.max(dim=1, keepdim=True).values
        foreground_prior = (foreground_prior - prior_min) / (prior_max - prior_min).clamp_min(1e-6)

        return {
            "query_tokens": query_tokens,
            "query_feature_map": feature_map,
            "global_feature": global_feature,
            "query_attention_map": attention_map,
            "query_foreground_prior": foreground_prior,
        }
