from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F


class PrototypeGuidedQuerySelector(nn.Module):
    """Select image tokens most similar to multimodal class prototypes."""

    def __init__(
        self,
        input_dim: int = 768,
        d_model: int = 512,
        num_queries: int = 900,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.num_queries = num_queries
        self.temperature = temperature
        self.token_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, query_tokens: torch.Tensor, multimodal_prototypes: torch.Tensor) -> Dict[str, torch.Tensor]:
        if query_tokens.dim() != 3:
            raise ValueError("query_tokens must be [B, HW, D]")
        if query_tokens.shape[-1] != self.input_dim:
            raise ValueError(f"query_tokens last dim must be {self.input_dim}")
        if multimodal_prototypes.dim() not in {2, 3}:
            raise ValueError("multimodal_prototypes must be [N, D] or [B, N, D]")
        if multimodal_prototypes.shape[-1] != self.d_model:
            raise ValueError(f"multimodal_prototypes last dim must be {self.d_model}")
        if multimodal_prototypes.dim() == 3 and multimodal_prototypes.shape[0] != query_tokens.shape[0]:
            raise ValueError("batched prototypes must share batch size with query_tokens")

        projected_tokens = self.token_proj(query_tokens)
        token_class_scores = cosine_scores(
            projected_tokens,
            multimodal_prototypes,
            temperature=self.temperature,
        )
        token_scores, token_labels = token_class_scores.max(dim=-1)
        topk = min(self.num_queries, query_tokens.shape[1])
        selected_scores, selected_positions = token_scores.topk(topk, dim=1)
        gather_index = selected_positions.unsqueeze(-1).expand(-1, -1, self.d_model)
        selected_query_features = projected_tokens.gather(dim=1, index=gather_index)
        selected_class_ids = token_labels.gather(dim=1, index=selected_positions)

        return {
            "memory": projected_tokens,
            "selected_query_features": selected_query_features,
            "selected_positions": selected_positions,
            "selected_class_ids": selected_class_ids,
            "selected_scores": selected_scores,
            "token_scores": token_scores,
            "token_class_scores": token_class_scores,
        }


def cosine_scores(tokens: torch.Tensor, prototypes: torch.Tensor, temperature: float) -> torch.Tensor:
    tokens = F.normalize(tokens, dim=-1)
    prototypes = F.normalize(prototypes, dim=-1)
    if prototypes.dim() == 2:
        return torch.einsum("bmd,nd->bmn", tokens, prototypes) / temperature
    return torch.einsum("bmd,bnd->bmn", tokens, prototypes) / temperature
