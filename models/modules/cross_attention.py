from typing import Dict, Tuple

import torch
from torch import nn


class BidirectionalPrototypeCrossAttention(nn.Module):
    """Bidirectional cross-attention between visual and text prototypes."""

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        dropout: float = 0.0,
        ffn_dim: int = 2048,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads

        self.vis_to_txt_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.txt_to_vis_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.visual_attn_norm = nn.LayerNorm(d_model)
        self.text_attn_norm = nn.LayerNorm(d_model)
        self.visual_ffn = _build_ffn(d_model=d_model, ffn_dim=ffn_dim, dropout=dropout)
        self.text_ffn = _build_ffn(d_model=d_model, ffn_dim=ffn_dim, dropout=dropout)
        self.visual_ffn_norm = nn.LayerNorm(d_model)
        self.text_ffn_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        visual_proto: torch.Tensor,
        text_proto: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        squeeze_batch = self._validate_inputs(visual_proto, text_proto)
        if visual_proto.dim() == 2:
            visual_proto = visual_proto.unsqueeze(0)
            text_proto = text_proto.unsqueeze(0)

        visual_context, vis_to_txt_attn = self.vis_to_txt_attn(
            query=visual_proto,
            key=text_proto,
            value=text_proto,
            need_weights=True,
            average_attn_weights=False,
        )
        text_context, txt_to_vis_attn = self.txt_to_vis_attn(
            query=text_proto,
            key=visual_proto,
            value=visual_proto,
            need_weights=True,
            average_attn_weights=False,
        )

        visual_enhanced = self.visual_attn_norm(visual_proto + visual_context)
        text_enhanced = self.text_attn_norm(text_proto + text_context)
        visual_enhanced = self.visual_ffn_norm(visual_enhanced + self.visual_ffn(visual_enhanced))
        text_enhanced = self.text_ffn_norm(text_enhanced + self.text_ffn(text_enhanced))

        debug_info = {
            "vis_to_txt_attn": vis_to_txt_attn.detach(),
            "txt_to_vis_attn": txt_to_vis_attn.detach(),
        }

        if squeeze_batch:
            visual_enhanced = visual_enhanced.squeeze(0)
            text_enhanced = text_enhanced.squeeze(0)
            debug_info = {key: value.squeeze(0) for key, value in debug_info.items()}

        return visual_enhanced, text_enhanced, debug_info

    def _validate_inputs(self, visual_proto: torch.Tensor, text_proto: torch.Tensor) -> bool:
        if visual_proto.dim() not in {2, 3}:
            raise ValueError("visual_proto must be [N, D] or [B, N, D]")
        if text_proto.dim() != visual_proto.dim():
            raise ValueError("text_proto must have the same rank as visual_proto")
        if visual_proto.shape[:-1] != text_proto.shape[:-1]:
            raise ValueError("visual_proto and text_proto must share batch/prototype dimensions")
        if visual_proto.shape[-1] != self.d_model:
            raise ValueError(f"visual_proto last dim must be {self.d_model}")
        if text_proto.shape[-1] != self.d_model:
            raise ValueError(f"text_proto last dim must be {self.d_model}")
        return visual_proto.dim() == 2


class TextGuidedSubprototypeCrossAttention(nn.Module):
    """Use a text prototype as query to gather same-class visual subprototypes."""

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.text_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        text_proto: torch.Tensor,
        visual_subprototypes: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        self._validate_inputs(text_proto, visual_subprototypes)

        query = text_proto.unsqueeze(1)
        visual_context, attention = self.cross_attention(
            query=query,
            key=visual_subprototypes,
            value=visual_subprototypes,
            need_weights=True,
            average_attn_weights=False,
        )
        visual_context = visual_context.squeeze(1)
        text_enhanced = self.text_norm(text_proto + visual_context)
        debug_info = {
            "txt_to_visual_subprototype_attn": attention.detach(),
        }
        return visual_context, text_enhanced, attention.squeeze(2), debug_info

    def _validate_inputs(self, text_proto: torch.Tensor, visual_subprototypes: torch.Tensor) -> None:
        if text_proto.dim() != 2:
            raise ValueError("text_proto must be [N, D]")
        if visual_subprototypes.dim() != 3:
            raise ValueError("visual_subprototypes must be [N, M, D]")
        if text_proto.shape[0] != visual_subprototypes.shape[0]:
            raise ValueError("text and visual subprototypes must share class dimension")
        if text_proto.shape[-1] != self.d_model:
            raise ValueError(f"text_proto last dim must be {self.d_model}")
        if visual_subprototypes.shape[-1] != self.d_model:
            raise ValueError(f"visual_subprototypes last dim must be {self.d_model}")


def _build_ffn(d_model: int, ffn_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_model, ffn_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(ffn_dim, d_model),
        nn.Dropout(dropout),
    )
