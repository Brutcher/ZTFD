from typing import Dict, List

import torch
from torch import nn
from torch.nn import functional as F

from .box_ops import box_cxcywh_to_xyxy, generalized_box_iou
from .matcher import HungarianMatcher
from .prototype_contrastive import PrototypeGuidedContrastiveLoss
from .query_subprototype_alignment import QuerySubprototypeAlignmentLoss


class DetectionCriterion(nn.Module):
    """DETR-style detection criterion plus relational alignment loss."""

    def __init__(
        self,
        matcher: HungarianMatcher,
        loss_cls_weight: float = 1.0,
        loss_bbox_weight: float = 5.0,
        loss_giou_weight: float = 2.0,
        loss_rel_weight: float = 0.1,
        loss_objectness_weight: float = 1.0,
        loss_pgcl_weight: float = 0.0,
        loss_query_subproto_align_weight: float = 0.0,
        loss_cls_type: str = "ce",
        loss_aux_weight: float = 1.0,
        loss_dn_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        pgcl_temperature: float = 0.2,
        query_subproto_align_temperature: float = 0.2,
        eos_coef: float = 0.1,
    ) -> None:
        super().__init__()
        self.matcher = matcher
        self.loss_cls_weight = loss_cls_weight
        self.loss_bbox_weight = loss_bbox_weight
        self.loss_giou_weight = loss_giou_weight
        self.loss_rel_weight = loss_rel_weight
        self.loss_objectness_weight = loss_objectness_weight
        self.loss_pgcl_weight = loss_pgcl_weight
        self.loss_query_subproto_align_weight = loss_query_subproto_align_weight
        if loss_cls_type not in {"ce", "sigmoid_focal"}:
            raise ValueError("loss_cls_type must be 'ce' or 'sigmoid_focal'")
        self.loss_cls_type = loss_cls_type
        self.loss_aux_weight = loss_aux_weight
        self.loss_dn_weight = loss_dn_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.eos_coef = eos_coef
        self.pgcl = PrototypeGuidedContrastiveLoss(temperature=pgcl_temperature)
        self.query_subproto_align = QuerySubprototypeAlignmentLoss(temperature=query_subproto_align_temperature)

    def forward(self, outputs: dict, targets: List[dict]) -> Dict[str, torch.Tensor]:
        pred_logits = outputs["class_logits"]
        pred_boxes = outputs["pred_boxes"]
        indices = self.matcher(outputs, targets)

        num_boxes = max(sum(len(target["labels"]) for target in targets), 1)
        loss_cls = self._loss_cls(pred_logits, targets, indices, num_boxes)
        loss_bbox, loss_giou = self._loss_boxes(pred_boxes, targets, indices, num_boxes)
        loss_aux_cls, loss_aux_bbox, loss_aux_giou = self._loss_aux(outputs.get("aux_outputs", []), targets, num_boxes)
        loss_dn_cls, loss_dn_bbox, loss_dn_giou = self._loss_dn(outputs.get("dn_outputs"), targets)

        loss_rel = outputs.get("debug_info", {}).get("relational_loss")
        if loss_rel is None:
            loss_rel = pred_logits.sum() * 0.0

        objectness_logits = outputs.get("debug_info", {}).get("objectness_logits")
        if objectness_logits is None:
            loss_objectness = pred_logits.sum() * 0.0
        else:
            objectness_logits = objectness_logits.squeeze(-1)
            objectness_targets = torch.zeros_like(objectness_logits)
            for batch_idx, (src_idx, _) in enumerate(indices):
                if src_idx.numel() == 0:
                    continue
                objectness_targets[batch_idx, src_idx] = 1.0
            loss_objectness = F.binary_cross_entropy_with_logits(
                objectness_logits,
                objectness_targets,
            )

        debug_info = outputs.get("debug_info", {})
        object_features = debug_info.get("object_features")
        prototypes = debug_info.get("multimodal_prototypes")
        if self.loss_pgcl_weight > 0 and object_features is not None and prototypes is not None:
            loss_pgcl = self.pgcl(object_features, prototypes, targets, indices)
        else:
            loss_pgcl = pred_logits.sum() * 0.0
        role_subprototypes = debug_info.get("prototype_role_subprototypes")
        if (
            self.loss_query_subproto_align_weight > 0
            and object_features is not None
            and role_subprototypes is not None
        ):
            loss_query_subproto_align = self.query_subproto_align(
                object_features,
                role_subprototypes,
                targets,
                indices,
            )
        else:
            loss_query_subproto_align = pred_logits.sum() * 0.0

        loss_total = (
            self.loss_cls_weight * loss_cls
            + self.loss_bbox_weight * loss_bbox
            + self.loss_giou_weight * loss_giou
            + self.loss_aux_weight
            * (
                self.loss_cls_weight * loss_aux_cls
                + self.loss_bbox_weight * loss_aux_bbox
                + self.loss_giou_weight * loss_aux_giou
            )
            + self.loss_dn_weight
            * (
                self.loss_cls_weight * loss_dn_cls
                + self.loss_bbox_weight * loss_dn_bbox
                + self.loss_giou_weight * loss_dn_giou
            )
            + self.loss_rel_weight * loss_rel
            + self.loss_objectness_weight * loss_objectness
            + self.loss_pgcl_weight * loss_pgcl
            + self.loss_query_subproto_align_weight * loss_query_subproto_align
        )
        return {
            "loss_total": loss_total,
            "loss_cls": loss_cls.detach(),
            "loss_bbox": loss_bbox.detach(),
            "loss_giou": loss_giou.detach(),
            "loss_aux_cls": loss_aux_cls.detach(),
            "loss_aux_bbox": loss_aux_bbox.detach(),
            "loss_aux_giou": loss_aux_giou.detach(),
            "loss_dn_cls": loss_dn_cls.detach(),
            "loss_dn_bbox": loss_dn_bbox.detach(),
            "loss_dn_giou": loss_dn_giou.detach(),
            "loss_rel": loss_rel.detach(),
            "loss_objectness": loss_objectness.detach(),
            "loss_pgcl": loss_pgcl.detach(),
            "loss_query_subproto_align": loss_query_subproto_align.detach(),
        }

    def _loss_cls(self, pred_logits: torch.Tensor, targets: List[dict], indices, num_boxes: int) -> torch.Tensor:
        if self.loss_cls_type == "sigmoid_focal":
            target_onehot = pred_logits.new_zeros(pred_logits.shape)
            for batch_idx, (src_idx, tgt_idx) in enumerate(indices):
                if src_idx.numel() == 0:
                    continue
                labels = targets[batch_idx]["labels"].to(pred_logits.device)
                target_onehot[batch_idx, src_idx, labels[tgt_idx]] = 1.0
            return sigmoid_focal_loss(
                pred_logits,
                target_onehot,
                num_boxes=num_boxes,
                alpha=self.focal_alpha,
                gamma=self.focal_gamma,
            )

        num_classes_with_bg = pred_logits.shape[-1]
        background_idx = num_classes_with_bg - 1
        target_classes = torch.full(
            pred_logits.shape[:2],
            background_idx,
            dtype=torch.long,
            device=pred_logits.device,
        )
        for batch_idx, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0:
                continue
            labels = targets[batch_idx]["labels"].to(pred_logits.device)
            target_classes[batch_idx, src_idx] = labels[tgt_idx]

        class_weights = pred_logits.new_ones(num_classes_with_bg)
        class_weights[background_idx] = self.eos_coef
        return F.cross_entropy(pred_logits.transpose(1, 2), target_classes, weight=class_weights)

    def _loss_boxes(self, pred_boxes: torch.Tensor, targets: List[dict], indices, num_boxes: int):
        src_boxes, target_boxes = _get_matched_boxes(pred_boxes, targets, indices)
        if src_boxes.numel() == 0:
            return pred_boxes.sum() * 0.0, pred_boxes.sum() * 0.0
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="sum") / num_boxes
        giou = generalized_box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes))
        loss_giou = (1.0 - torch.diag(giou)).sum() / num_boxes
        return loss_bbox, loss_giou

    def _loss_aux(self, aux_outputs, targets: List[dict], num_boxes: int):
        if not aux_outputs:
            zero = torch.tensor(0.0, device=targets[0]["labels"].device if targets else "cpu")
            return zero, zero, zero
        total_cls = total_bbox = total_giou = None
        for aux in aux_outputs:
            indices = self.matcher(aux, targets)
            loss_cls = self._loss_cls(aux["class_logits"], targets, indices, num_boxes)
            loss_bbox, loss_giou = self._loss_boxes(aux["pred_boxes"], targets, indices, num_boxes)
            total_cls = loss_cls if total_cls is None else total_cls + loss_cls
            total_bbox = loss_bbox if total_bbox is None else total_bbox + loss_bbox
            total_giou = loss_giou if total_giou is None else total_giou + loss_giou
        count = float(len(aux_outputs))
        return total_cls / count, total_bbox / count, total_giou / count

    def _loss_dn(self, dn_outputs, targets: List[dict]):
        if not dn_outputs:
            device = targets[0]["labels"].device if targets else "cpu"
            zero = torch.tensor(0.0, device=device)
            return zero, zero, zero
        pred_logits = dn_outputs["class_logits"]
        pred_boxes = dn_outputs["pred_boxes"]
        dn_meta = dn_outputs.get("dn_meta", {})
        num_dn_group = int(dn_meta.get("num_dn_group", 0))
        pad_size = int(dn_meta.get("pad_size", 0))
        if num_dn_group <= 0 or pad_size <= 0:
            zero = pred_logits.sum() * 0.0
            return zero, zero, zero
        known_num = [int(len(target["labels"])) for target in targets]
        single_pad = max(known_num) if known_num else 0
        if single_pad <= 0:
            zero = pred_logits.sum() * 0.0
            return zero, zero, zero

        target_onehot = pred_logits.new_zeros(pred_logits.shape)
        src_boxes = []
        target_boxes = []
        for batch_idx, target in enumerate(targets):
            labels = target["labels"].to(pred_logits.device)
            boxes = target["boxes"].to(pred_boxes.device)
            num_target = int(labels.numel())
            for group_idx in range(num_dn_group):
                start = group_idx * single_pad * 2
                pos_positions = start + torch.arange(num_target, device=pred_logits.device)
                if num_target > 0:
                    target_onehot[batch_idx, pos_positions, labels] = 1.0
                    src_boxes.append(pred_boxes[batch_idx, pos_positions])
                    target_boxes.append(boxes)

        num_boxes = max(sum(known_num) * max(num_dn_group, 1), 1)
        if self.loss_cls_type == "sigmoid_focal":
            loss_cls = sigmoid_focal_loss(
                pred_logits,
                target_onehot,
                num_boxes=num_boxes,
                alpha=self.focal_alpha,
                gamma=self.focal_gamma,
            )
        else:
            loss_cls = F.binary_cross_entropy_with_logits(pred_logits, target_onehot, reduction="sum") / num_boxes
        if not src_boxes:
            zero = pred_logits.sum() * 0.0
            return loss_cls, zero, zero
        src_boxes_cat = torch.cat(src_boxes, dim=0)
        target_boxes_cat = torch.cat(target_boxes, dim=0)
        loss_bbox = F.l1_loss(src_boxes_cat, target_boxes_cat, reduction="sum") / num_boxes
        giou = generalized_box_iou(box_cxcywh_to_xyxy(src_boxes_cat), box_cxcywh_to_xyxy(target_boxes_cat))
        loss_giou = (1.0 - torch.diag(giou)).sum() / num_boxes
        return loss_cls, loss_bbox, loss_giou


def _get_matched_boxes(pred_boxes: torch.Tensor, targets: List[dict], indices):
    src_boxes = []
    target_boxes = []
    for batch_idx, (src_idx, tgt_idx) in enumerate(indices):
        if src_idx.numel() == 0:
            continue
        src_boxes.append(pred_boxes[batch_idx, src_idx])
        target_boxes.append(targets[batch_idx]["boxes"].to(pred_boxes.device)[tgt_idx])
    if not src_boxes:
        return pred_boxes.new_zeros((0, 4)), pred_boxes.new_zeros((0, 4))
    return torch.cat(src_boxes, dim=0), torch.cat(target_boxes, dim=0)


def sigmoid_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_boxes: int,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    loss = ce_loss * ((1.0 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        loss = alpha_t * loss
    return loss.sum() / max(num_boxes, 1)
