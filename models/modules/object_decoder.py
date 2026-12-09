import torch
from torch import nn


class ObjectDecoder(nn.Module):
    """DETR-like decoder initialized by prototype-guided query selection."""

    def __init__(
        self,
        input_dim: int = 768,
        d_model: int = 512,
        num_queries: int = 900,
        num_layers: int = 3,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.num_queries = num_queries

        self.input_proj = nn.Linear(input_dim, d_model)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.query_embed = nn.Parameter(torch.randn(num_queries, d_model) * 0.02)
        self.prototype_content_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.output_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        memory: torch.Tensor,
        selected_query_features: torch.Tensor,
        selected_class_ids: torch.Tensor,
        multimodal_prototypes: torch.Tensor,
    ) -> torch.Tensor:
        if memory.dim() != 3:
            raise ValueError("memory must be [B, HW, D]")
        if memory.shape[-1] == self.input_dim:
            memory = self.input_proj(memory)
        elif memory.shape[-1] != self.d_model:
            raise ValueError(f"memory last dim must be {self.input_dim} or {self.d_model}")
        if selected_query_features.dim() != 3 or selected_query_features.shape[-1] != self.d_model:
            raise ValueError(f"selected_query_features must be [B, M, {self.d_model}]")
        if selected_class_ids.shape != selected_query_features.shape[:2]:
            raise ValueError("selected_class_ids must be [B, M]")
        if multimodal_prototypes.dim() not in {2, 3}:
            raise ValueError("multimodal_prototypes must be [N, D] or [B, N, D]")
        if multimodal_prototypes.shape[-1] != self.d_model:
            raise ValueError(f"multimodal_prototypes last dim must be {self.d_model}")

        selected_proto = gather_selected_prototypes(multimodal_prototypes, selected_class_ids)
        content_enhancement = self.prototype_content_proj(selected_proto)
        object_queries = selected_query_features + content_enhancement
        query_bias = self.query_embed[: selected_query_features.shape[1]]
        object_queries = object_queries + query_bias.unsqueeze(0)
        object_features = self.decoder(tgt=object_queries, memory=memory)
        return self.output_norm(object_features)


def gather_selected_prototypes(prototypes: torch.Tensor, selected_class_ids: torch.Tensor) -> torch.Tensor:
    if prototypes.dim() == 2:
        return prototypes[selected_class_ids]
    gather_index = selected_class_ids.unsqueeze(-1).expand(-1, -1, prototypes.shape[-1])
    return prototypes.gather(dim=1, index=gather_index)
