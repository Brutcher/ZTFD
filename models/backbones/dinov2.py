from pathlib import Path
from typing import Dict, Optional

import torch
from torch import nn


class DINOv2Backbone(nn.Module):
    """Frozen DINOv2 ViT-B/14 wrapper that returns dense patch feature maps.

    The implementation uses local weights only. A `.pth` checkpoint is not
    enough to build the architecture by itself, so callers must provide
    `repo_dir` pointing to a local DINOv2 repository with `hubconf.py`.
    """

    def __init__(
        self,
        weights_path: str = "weights/dinov2_vitb14.pth",
        model_name: str = "dinov2_vitb14",
        repo_dir: Optional[str] = None,
        feature_dim: int = 768,
    ) -> None:
        super().__init__()
        self.weights_path = Path(weights_path)
        self.model_name = model_name
        self.repo_dir = repo_dir
        self.feature_dim = feature_dim

        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"DINOv2 weights not found: {self.weights_path}. "
                "Place local weights at weights/dinov2_vitb14.pth."
            )

        self.backbone_state_dict = self._read_state_dict()
        self.model_name = self._resolve_model_name(self.model_name, self.backbone_state_dict)
        self.model = self._build_model()
        self._load_weights()
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def _build_model(self) -> nn.Module:
        if self.repo_dir is not None:
            repo = Path(self.repo_dir)
            if not repo.exists():
                raise FileNotFoundError(f"Local DINOv2 repo not found: {repo}")
            return torch.hub.load(str(repo), self.model_name, source="local", pretrained=False)

        raise RuntimeError(
            "DINOv2 architecture code is required. Pass repo_dir pointing to a "
            "local DINOv2 repository with hubconf.py; weights are loaded from "
            "weights/dinov2_vitb14.pth."
        )

    def _read_state_dict(self) -> dict:
        checkpoint = torch.load(self.weights_path, map_location="cpu")
        state_dict = checkpoint
        if isinstance(checkpoint, dict):
            for key in ("model", "state_dict", "teacher"):
                if key in checkpoint and isinstance(checkpoint[key], dict):
                    state_dict = checkpoint[key]
                    break

        cleaned = {}
        for key, value in state_dict.items():
            key = key.removeprefix("module.")
            key = key.removeprefix("backbone.")
            cleaned[key] = value
        return cleaned

    def _resolve_model_name(self, model_name: str, state_dict: dict) -> str:
        has_register_tokens = "register_tokens" in state_dict
        if has_register_tokens and model_name == "dinov2_vitb14":
            return "dinov2_vitb14_reg"
        return model_name

    def _load_weights(self) -> None:
        missing, unexpected = self.model.load_state_dict(self.backbone_state_dict, strict=False)
        if len(unexpected) > 0:
            raise RuntimeError(f"Unexpected DINOv2 checkpoint keys: {unexpected[:10]}")
        if len(missing) > 0:
            raise RuntimeError(f"Missing DINOv2 checkpoint keys: {missing[:10]}")

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return DINOv2 features and the last-layer CLS-to-patch attention map."""
        features = self.model.forward_features(images)
        patch_tokens = features["x_norm_patchtokens"]
        global_feature = features["x_norm_clstoken"]
        feature_map = self._tokens_to_map(patch_tokens)
        attention_map = self._last_cls_attention_map(images)
        return {
            "feature_map": feature_map,
            "global_feature": global_feature,
            "attention_map": attention_map,
        }

    def _last_cls_attention_map(self, images: torch.Tensor) -> torch.Tensor:
        x = self.model.prepare_tokens_with_masks(images)
        blocks = list(self.model.blocks)
        if len(blocks) == 0:
            raise RuntimeError("DINOv2 model has no transformer blocks")

        for block in blocks[:-1]:
            x = block(x)

        last_block = blocks[-1]
        attn_input = last_block.norm1(x)
        attention = self._compute_attention(last_block.attn, attn_input)
        patch_start = 1 + int(getattr(self.model, "num_register_tokens", 0))
        cls_to_patch = attention[:, :, 0, patch_start:].mean(dim=1)
        return self._tokens_to_map(cls_to_patch.unsqueeze(-1), expected_dim=1)

    def _compute_attention(self, attn_module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        batch, token_count, channels = x.shape
        qkv = attn_module.qkv(x).reshape(
            batch,
            token_count,
            3,
            attn_module.num_heads,
            channels // attn_module.num_heads,
        )
        q, k, _ = torch.unbind(qkv, 2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        attention = (q @ k.transpose(-2, -1)) * attn_module.scale
        return attention.softmax(dim=-1)

    def _tokens_to_map(self, tokens: torch.Tensor, expected_dim: Optional[int] = None) -> torch.Tensor:
        batch, token_count, channels = tokens.shape
        side = int(token_count**0.5)
        if side * side != token_count:
            raise RuntimeError(f"Patch token count is not square: {token_count}")
        expected_channels = self.feature_dim if expected_dim is None else expected_dim
        if channels != expected_channels:
            raise RuntimeError(f"Expected feature dim {expected_channels}, got {channels}")
        return tokens.transpose(1, 2).reshape(batch, channels, side, side).contiguous()
