from typing import Dict, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class DualPrototypePredictionHead(nn.Module):
    """Classify with multimodal prototypes and regress normalized boxes."""

    def __init__(
        self,
        d_model: int = 512,
        hidden_dim: int = 1024,
        temperature: float = 0.07,
        use_background_class: bool = True,
        add_objectness_to_logits: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.temperature = temperature
        self.use_background_class = use_background_class
        self.add_objectness_to_logits = add_objectness_to_logits
        self.background_logit = nn.Parameter(torch.zeros(1))
        self.objectness_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.box_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(
        self,
        object_features: torch.Tensor,
        multimodal_prototypes: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        self._validate_inputs(object_features, multimodal_prototypes)

        zhang_logits_fg = cosine_logits(object_features, multimodal_prototypes, temperature=self.temperature)
        logits_fg = zhang_logits_fg
        objectness_logits = self.objectness_head(object_features)
        if self.add_objectness_to_logits:
            logits_fg = logits_fg + objectness_logits

        batch_size, num_queries, _ = object_features.shape
        if self.use_background_class:
            background_logits = self.background_logit.view(1, 1, 1).expand(batch_size, num_queries, 1)
            class_logits = torch.cat([logits_fg, background_logits], dim=-1)
            zhang_class_logits = torch.cat([zhang_logits_fg, background_logits], dim=-1)
        else:
            background_logits = object_features.new_zeros(batch_size, num_queries, 0)
            class_logits = logits_fg
            zhang_class_logits = zhang_logits_fg

        prototype_ctx = prototype_context(object_features, multimodal_prototypes)
        box_features = object_features + prototype_ctx
        pred_boxes = self.box_head(box_features).sigmoid()

        debug_info = {
            "class_logits_zhang": zhang_class_logits.detach(),
            "class_logits_ours": class_logits.detach(),
            "logits_fg_zhang": zhang_logits_fg.detach(),
            "logits_fg_ours": logits_fg.detach(),
            "logits_fg": logits_fg.detach(),
            "prototype_context": prototype_ctx.detach(),
            "background_logits": background_logits.detach(),
            "objectness_logits": objectness_logits,
            "objectness_prob": objectness_logits.sigmoid().detach(),
        }
        return class_logits, pred_boxes, debug_info

    def _validate_inputs(
        self,
        object_features: torch.Tensor,
        multimodal_prototypes: torch.Tensor,
    ) -> None:
        if object_features.dim() != 3:
            raise ValueError("object_features must be [B, M, D]")
        if object_features.shape[-1] != self.d_model:
            raise ValueError(f"object_features last dim must be {self.d_model}")
        if multimodal_prototypes.dim() not in {2, 3}:
            raise ValueError("multimodal_prototypes must be [N, D] or [B, N, D]")
        if multimodal_prototypes.shape[-1] != self.d_model:
            raise ValueError(f"prototype last dim must be {self.d_model}")
        if multimodal_prototypes.dim() == 3 and multimodal_prototypes.shape[0] != object_features.shape[0]:
            raise ValueError("batched prototypes must share batch size with object_features")


def cosine_logits(object_features: torch.Tensor, prototypes: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    object_norm = F.normalize(object_features, dim=-1)
    proto_norm = F.normalize(prototypes, dim=-1)
    if proto_norm.dim() == 2:
        return torch.einsum("bmd,nd->bmn", object_norm, proto_norm) / temperature
    return torch.einsum("bmd,bnd->bmn", object_norm, proto_norm) / temperature


def prototype_context(object_features: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    logits = cosine_logits(object_features, prototypes, temperature=1.0)
    weights = logits.softmax(dim=-1)
    if prototypes.dim() == 2:
        return torch.einsum("bmn,nd->bmd", weights, prototypes)
    return torch.einsum("bmn,bnd->bmd", weights, prototypes)
