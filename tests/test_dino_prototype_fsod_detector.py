import pytest
import torch
from torch import nn

from models.detectors import DINOPrototypeFSODDetector
from models.detectors.dino_prototype_fsod import (
    apply_box_residual,
    bound_feature_residual,
    compute_dino_objectness_prior,
    compute_prototype_query_prior,
)


class MockBackbone(nn.Module):
    def forward(self, images):
        batch_size = images.shape[0]
        return {
            "feature_map": torch.randn(batch_size, 768, 8, 8, device=images.device),
            "global_feature": torch.randn(batch_size, 768, device=images.device),
            "attention_map": torch.rand(batch_size, 1, 8, 8, device=images.device),
        }


def test_dino_prototype_fsod_lightweight_forward():
    model = DINOPrototypeFSODDetector(
        backend="lightweight",
        num_queries=5,
        lightweight_decoder_layers=1,
        lightweight_ffn_dim=256,
    )
    model.detector.query_extractor.backbone = MockBackbone()
    images = torch.randn(1, 3, 224, 224)
    visual = torch.randn(2, 768)
    text = torch.randn(2, 512)

    outputs = model(images, visual, text)

    assert outputs["class_logits"].shape == (1, 5, 3)
    assert outputs["pred_boxes"].shape == (1, 5, 4)


def test_dino_prototype_fsod_external_requires_repo():
    with pytest.raises(FileNotFoundError):
        DINOPrototypeFSODDetector(backend="external", dino_repo_dir="missing_dino_repo")


def test_compute_dino_objectness_prior_shape_and_finite_values():
    pred_logits = torch.tensor(
        [
            [[-2.0, 0.0, 2.0], [4.0, -1.0, -3.0]],
            [[-5.0, -4.0, -3.0], [0.5, 1.5, -0.5]],
        ]
    )

    prior = compute_dino_objectness_prior(pred_logits)

    assert prior.shape == (2, 2, 1)
    assert torch.isfinite(prior).all()
    assert prior[0, 1, 0] > prior[1, 0, 0]


def test_apply_box_residual_keeps_boxes_normalized():
    boxes = torch.tensor([[[0.2, 0.3, 0.4, 0.5], [0.7, 0.8, 0.2, 0.1]]])
    zero_residual = torch.zeros_like(boxes)
    residual = torch.full_like(boxes, 0.05)

    unchanged = apply_box_residual(boxes, zero_residual)
    adjusted = apply_box_residual(boxes, residual)

    assert torch.allclose(unchanged, boxes, atol=1e-6)
    assert adjusted.min() > 0.0
    assert adjusted.max() < 1.0


def test_bound_feature_residual_is_small_and_finite():
    residual = torch.tensor([[[-100.0, -1.0, 0.0, 1.0, 100.0]]])

    bounded = bound_feature_residual(residual)

    assert torch.isfinite(bounded).all()
    assert bounded.min() >= -0.05
    assert bounded.max() <= 0.05


def test_compute_prototype_query_prior_shape_and_clamp():
    object_features = torch.randn(2, 4, 8)
    prototypes = torch.randn(3, 8)

    prior = compute_prototype_query_prior(object_features, prototypes, temperature=0.01)

    assert prior.shape == (2, 4, 1)
    assert torch.isfinite(prior).all()
    assert prior.min() >= -5.0
    assert prior.max() <= 5.0

