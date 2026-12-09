import torch
from torch import nn
from torch.nn import functional as F


class PrototypeGuidedContrastiveLoss(nn.Module):
    """Contrast matched object queries with prototype-similarity weighted negatives."""

    def __init__(self, temperature: float = 0.2) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        object_features: torch.Tensor,
        prototypes: torch.Tensor,
        targets,
        indices,
    ) -> torch.Tensor:
        if object_features.dim() != 3:
            raise ValueError("object_features must be [B, M, D]")
        if prototypes.dim() != 2:
            raise ValueError("first version expects prototypes [N, D]")
        if object_features.shape[-1] != prototypes.shape[-1]:
            raise ValueError("object feature and prototype dims must match")

        losses = []
        prototypes = F.normalize(prototypes, dim=-1)
        for batch_idx, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0:
                continue
            labels = targets[batch_idx]["labels"].to(object_features.device)[tgt_idx]
            query_features = F.normalize(object_features[batch_idx, src_idx], dim=-1)
            query_logits = query_features @ prototypes.t()
            query_logits = query_logits / self.temperature
            prototype_similarity = prototypes[labels] @ prototypes.t()
            negative_weights = (prototype_similarity / self.temperature).exp()
            negative_weights.scatter_(1, labels[:, None], 1.0)
            log_denominator = torch.logsumexp(query_logits + negative_weights.log(), dim=1)
            positive_logits = query_logits.gather(dim=1, index=labels[:, None]).squeeze(1)
            losses.append((log_denominator - positive_logits).mean())

        if not losses:
            return object_features.sum() * 0.0
        return torch.stack(losses).mean()
