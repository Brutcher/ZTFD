from typing import Dict, Tuple

import torch
from torch import nn

from models.aligners import PrototypeAlignmentModule
from .cross_attention import BidirectionalPrototypeCrossAttention


class PrototypeInteractionModule(nn.Module):
    """Align visual/text prototypes and exchange semantics with cross-attention."""

    def __init__(
        self,
        visual_dim: int = 768,
        text_dim: int = 512,
        out_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.0,
        ffn_dim: int = 2048,
    ) -> None:
        super().__init__()
        self.alignment = PrototypeAlignmentModule(
            visual_dim=visual_dim,
            text_dim=text_dim,
            out_dim=out_dim,
        )
        self.cross_attention = BidirectionalPrototypeCrossAttention(
            d_model=out_dim,
            num_heads=num_heads,
            dropout=dropout,
            ffn_dim=ffn_dim,
        )

    def forward(
        self,
        visual_prototypes: torch.Tensor,
        text_prototypes: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, object],
    ]:
        visual_aligned, text_aligned, loss_rel, alignment_debug = self.alignment(
            visual_prototypes,
            text_prototypes,
        )
        visual_enhanced, text_enhanced, attention_debug = self.cross_attention(
            visual_aligned,
            text_aligned,
        )

        debug_info = {
            "alignment": alignment_debug,
            "cross_attention": attention_debug,
            "relational_valid": alignment_debug["relational_valid"],
        }
        return visual_aligned, text_aligned, visual_enhanced, text_enhanced, loss_rel, debug_info
