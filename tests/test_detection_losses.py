import torch

from losses import DetectionCriterion, HungarianMatcher


def test_detection_criterion_returns_finite_losses():
    criterion = DetectionCriterion(HungarianMatcher())
    outputs = {
        "class_logits": torch.randn(2, 5, 4),
        "pred_boxes": torch.rand(2, 5, 4),
        "debug_info": {
            "relational_loss": torch.tensor(0.2),
            "objectness_logits": torch.randn(2, 5, 1),
            "object_features": torch.randn(2, 5, 512),
            "multimodal_prototypes": torch.randn(3, 512),
        },
    }
    targets = [
        {
            "labels": torch.tensor([0, 2]),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]]),
        },
        {
            "labels": torch.tensor([1]),
            "boxes": torch.tensor([[0.3, 0.3, 0.2, 0.2]]),
        },
    ]

    losses = criterion(outputs, targets)

    assert set(losses) == {
        "loss_total",
        "loss_cls",
        "loss_bbox",
        "loss_giou",
            "loss_rel",
            "loss_objectness",
            "loss_pgcl",
            "loss_query_subproto_align",
        }
    for value in losses.values():
        assert torch.isfinite(value)


def test_detection_criterion_handles_empty_targets():
    criterion = DetectionCriterion(HungarianMatcher())
    outputs = {
        "class_logits": torch.randn(1, 5, 2),
        "pred_boxes": torch.rand(1, 5, 4),
        "debug_info": {
            "relational_loss": torch.tensor(0.0),
            "objectness_logits": torch.randn(1, 5, 1),
        },
    }
    targets = [{"labels": torch.empty(0, dtype=torch.long), "boxes": torch.empty(0, 4)}]

    losses = criterion(outputs, targets)

    assert torch.isfinite(losses["loss_total"])
    assert torch.isfinite(losses["loss_objectness"])
    assert losses["loss_bbox"].item() == 0.0
    assert losses["loss_giou"].item() == 0.0


def test_detection_criterion_pgcl_is_finite():
    criterion = DetectionCriterion(HungarianMatcher(), loss_pgcl_weight=1.0)
    outputs = {
        "class_logits": torch.randn(1, 5, 4),
        "pred_boxes": torch.rand(1, 5, 4),
        "debug_info": {
            "object_features": torch.randn(1, 5, 512),
            "multimodal_prototypes": torch.randn(3, 512),
        },
    }
    targets = [
        {
            "labels": torch.tensor([0, 2]),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]]),
        }
    ]

    losses = criterion(outputs, targets)

    assert torch.isfinite(losses["loss_pgcl"])
    assert torch.isfinite(losses["loss_total"])


def test_detection_criterion_query_subprototype_alignment_is_finite():
    criterion = DetectionCriterion(HungarianMatcher(), loss_query_subproto_align_weight=0.1)
    outputs = {
        "class_logits": torch.randn(1, 5, 4),
        "pred_boxes": torch.rand(1, 5, 4),
        "debug_info": {
            "object_features": torch.randn(1, 5, 512),
            "prototype_role_subprototypes": torch.randn(3, 3, 512),
        },
    }
    targets = [
        {
            "labels": torch.tensor([0, 2]),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]]),
        }
    ]

    losses = criterion(outputs, targets)

    assert torch.isfinite(losses["loss_query_subproto_align"])
    assert torch.isfinite(losses["loss_total"])
