import torch
from torch import nn
from torch.nn import functional as F


class ProjectionAligner(nn.Module):
    """Project visual prototypes into CLIP text space and normalize both modalities."""

    def __init__(
        self,
        visual_dim: int = 768,
        text_dim: int = 512,
        out_dim: int = 512,
        use_text_norm: bool = True,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.visual_dim = visual_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.normalize = normalize

        self.visual_proj = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        if text_dim == out_dim:
            self.text_norm = nn.LayerNorm(text_dim) if use_text_norm else nn.Identity()
            self.text_proj = nn.Identity()
        else:
            self.text_norm = nn.LayerNorm(text_dim) if use_text_norm else nn.Identity()
            self.text_proj = nn.Linear(text_dim, out_dim, bias=False)

    def forward(self, visual_feat: torch.Tensor, text_feat: torch.Tensor):
        self._validate_inputs(visual_feat, text_feat)

        visual_out = self.visual_proj(visual_feat)
        text_out = self.text_proj(self.text_norm(text_feat))

        if self.normalize:
            visual_out = F.normalize(visual_out, dim=-1)
            text_out = F.normalize(text_out, dim=-1)

        return visual_out, text_out

    def _validate_inputs(self, visual_feat: torch.Tensor, text_feat: torch.Tensor) -> None:
        if visual_feat.dim() not in {2, 3}:
            raise ValueError("visual_feat must be [N, D] or [B, N, D]")
        if text_feat.dim() != visual_feat.dim():
            raise ValueError("text_feat must have the same rank as visual_feat")
        if visual_feat.shape[:-1] != text_feat.shape[:-1]:
            raise ValueError("visual_feat and text_feat must share batch/prototype dimensions")
        if visual_feat.shape[-1] != self.visual_dim:
            raise ValueError(f"visual_feat last dim must be {self.visual_dim}")
        if text_feat.shape[-1] != self.text_dim:
            raise ValueError(f"text_feat last dim must be {self.text_dim}")
