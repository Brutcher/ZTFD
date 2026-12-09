from typing import List, Tuple

import torch
from torch import nn

from .box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class HungarianMatcher(nn.Module):
    """Match predicted object queries to targets with DETR-style costs."""

    def __init__(
        self,
        cost_class: float = 2.0,
        cost_bbox: float = 5.0,
        cost_giou: float = 2.0,
        class_prob_type: str = "softmax",
    ) -> None:
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        if class_prob_type not in {"softmax", "sigmoid"}:
            raise ValueError("class_prob_type must be 'softmax' or 'sigmoid'")
        self.class_prob_type = class_prob_type
        if cost_class == 0 and cost_bbox == 0 and cost_giou == 0:
            raise ValueError("all matching costs cannot be zero")

    @torch.no_grad()
    def forward(self, outputs: dict, targets: List[dict]) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError as exc:
            raise ImportError("scipy is required for HungarianMatcher. Install scipy.") from exc

        pred_logits = outputs["class_logits"]
        pred_boxes = outputs["pred_boxes"]
        batch_size, num_queries = pred_logits.shape[:2]
        pred_prob = pred_logits.sigmoid() if self.class_prob_type == "sigmoid" else pred_logits.softmax(dim=-1)

        indices = []
        for batch_idx in range(batch_size):
            target_labels = targets[batch_idx]["labels"].to(pred_logits.device)
            target_boxes = targets[batch_idx]["boxes"].to(pred_boxes.device)
            if target_boxes.numel() == 0:
                empty = torch.empty(0, dtype=torch.long, device=pred_logits.device)
                indices.append((empty, empty))
                continue

            cost_class = -pred_prob[batch_idx][:, target_labels]
            cost_bbox = torch.cdist(pred_boxes[batch_idx], target_boxes, p=1)
            cost_giou = -generalized_box_iou(
                box_cxcywh_to_xyxy(pred_boxes[batch_idx]),
                box_cxcywh_to_xyxy(target_boxes),
            )
            cost_matrix = (
                self.cost_class * cost_class
                + self.cost_bbox * cost_bbox
                + self.cost_giou * cost_giou
            )
            query_idx, target_idx = linear_sum_assignment(cost_matrix.detach().cpu())
            indices.append(
                (
                    torch.as_tensor(query_idx, dtype=torch.long, device=pred_logits.device),
                    torch.as_tensor(target_idx, dtype=torch.long, device=pred_logits.device),
                )
            )
        return indices
