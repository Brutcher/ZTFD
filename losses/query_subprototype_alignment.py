import torch
from torch import nn
from torch.nn import functional as F


class QuerySubprototypeAlignmentLoss(nn.Module):
    """Align matched object queries with the best subprototype of their class."""

    def __init__(self, temperature: float = 0.2) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        object_features: torch.Tensor,
        role_subprototypes: torch.Tensor,
        targets,
        indices,
    ) -> torch.Tensor:
        if object_features.dim() != 3:
            raise ValueError("object_features must be [B, Q, D]")
        if role_subprototypes.dim() != 3:
            raise ValueError("role_subprototypes must be [N, R, D]")
        if object_features.shape[-1] != role_subprototypes.shape[-1]:
            raise ValueError("object feature and role subprototype dims must match")

        losses = []
        role_subprototypes = F.normalize(role_subprototypes, dim=-1)
        for batch_idx, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0:
                continue
            labels = targets[batch_idx]["labels"].to(object_features.device)[tgt_idx]
            query_features = F.normalize(object_features[batch_idx, src_idx], dim=-1)
            role_logits = torch.einsum("md,nrd->mnr", query_features, role_subprototypes)
            role_logits = role_logits / self.temperature
            class_logits = torch.logsumexp(role_logits, dim=-1)
            losses.append(F.cross_entropy(class_logits, labels))

        if not losses:
            return object_features.sum() * 0.0
        return torch.stack(losses).mean()
