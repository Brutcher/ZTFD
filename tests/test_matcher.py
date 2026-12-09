import torch

from losses import HungarianMatcher


def test_hungarian_matcher_returns_expected_pair_count():
    matcher = HungarianMatcher()
    outputs = {
        "class_logits": torch.randn(1, 5, 3),
        "pred_boxes": torch.rand(1, 5, 4),
    }
    targets = [
        {
            "labels": torch.tensor([0, 1]),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]]),
        }
    ]

    indices = matcher(outputs, targets)

    assert len(indices) == 1
    assert indices[0][0].numel() == 2
    assert indices[0][1].numel() == 2


def test_hungarian_matcher_handles_empty_targets():
    matcher = HungarianMatcher()
    outputs = {
        "class_logits": torch.randn(1, 5, 3),
        "pred_boxes": torch.rand(1, 5, 4),
    }
    targets = [{"labels": torch.empty(0, dtype=torch.long), "boxes": torch.empty(0, 4)}]

    indices = matcher(outputs, targets)

    assert indices[0][0].numel() == 0
    assert indices[0][1].numel() == 0
