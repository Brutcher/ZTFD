from typing import Dict, Tuple

import torch
from torch import nn

from .projection_aligner import ProjectionAligner
from .relational_loss import RelationalAlignmentLoss


class PrototypeAlignmentModule(nn.Module):
    """Project visual/text prototypes into one space and compute relation loss."""

    def __init__(
        self,
        visual_dim: int = 768,
        text_dim: int = 512,
        out_dim: int = 512,
        use_text_norm: bool = True,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.aligner = ProjectionAligner(
            visual_dim=visual_dim,
            text_dim=text_dim,
            out_dim=out_dim,
            use_text_norm=use_text_norm,
            normalize=normalize,
        )
        self.relational_loss = RelationalAlignmentLoss()

    def forward(
        self,
        visual_prototypes: torch.Tensor,
        text_prototypes: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor | bool]]:
        visual_aligned, text_aligned = self.aligner(visual_prototypes, text_prototypes)
        loss_rel, relation_debug = self.relational_loss(visual_aligned, text_aligned)
        debug = {
            "visual_aligned": visual_aligned.detach(),
            "text_aligned": text_aligned.detach(),
            "relational_loss": loss_rel.detach(),
            "relational_valid": relation_debug["valid"],
            "visual_distance_matrix": relation_debug["visual_distance_matrix"],
            "text_distance_matrix": relation_debug["text_distance_matrix"],
        }
        if "visual_distance_normalized" in relation_debug:
            debug["visual_distance_normalized"] = relation_debug["visual_distance_normalized"]
        if "text_distance_normalized" in relation_debug:
            debug["text_distance_normalized"] = relation_debug["text_distance_normalized"]
        return visual_aligned, text_aligned, loss_rel, debug
