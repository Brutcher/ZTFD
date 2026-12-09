import torch
from torch import nn
from torch.nn import functional as F


class MultimodalPrototypeFusion(nn.Module):
    """Fuse visual-enhanced and text-enhanced prototypes into unified class prototypes."""

    def __init__(self, d_model: int = 512, hidden_dim: int = 512, fusion_style: str = "zhang") -> None:
        super().__init__()
        if fusion_style not in {"zhang", "legacy"}:
            raise ValueError("fusion_style must be 'zhang' or 'legacy'")
        self.d_model = d_model
        self.fusion_style = fusion_style
        self.zhang_gate = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
            nn.Sigmoid(),
        )

    def forward(
        self,
        visual_proto: torch.Tensor,
        text_proto: torch.Tensor,
        fusion_style: str | None = None,
    ):
        if visual_proto.shape != text_proto.shape:
            raise ValueError("visual_proto and text_proto must have the same shape")
        if visual_proto.dim() not in {2, 3}:
            raise ValueError("prototypes must be [N, D] or [B, N, D]")
        if visual_proto.shape[-1] != self.d_model:
            raise ValueError(f"prototype last dim must be {self.d_model}")

        style = self.fusion_style if fusion_style is None else fusion_style
        if style == "zhang":
            gate_input = torch.cat([visual_proto, text_proto], dim=-1)
            gate = self.zhang_gate(gate_input)
        elif style == "legacy":
            gate_input = torch.cat([visual_proto, text_proto, visual_proto * text_proto], dim=-1)
            gate = self.gate(gate_input)
        else:
            raise ValueError("fusion_style must be 'zhang' or 'legacy'")
        fused = gate * visual_proto + (1.0 - gate) * text_proto
        return F.normalize(fused, dim=-1), gate
