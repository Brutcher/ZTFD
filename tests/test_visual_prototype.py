import torch
from torch import nn

from models.prototypes.visual_prototype import VisualPrototypeModule, build_sinkhorn_subprototypes


class MockBackbone(nn.Module):
    def __init__(self, feature_dim: int = 768, height: int = 16, width: int = 16) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.height = height
        self.width = width

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch = images.shape[0]
        values = torch.arange(
            batch * self.feature_dim * self.height * self.width,
            device=images.device,
            dtype=images.dtype,
        )
        feature_map = values.reshape(batch, self.feature_dim, self.height, self.width) / values.numel()
        attention = torch.linspace(
            0,
            1,
            steps=batch * self.height * self.width,
            device=images.device,
            dtype=images.dtype,
        ).reshape(batch, 1, self.height, self.width)
        return {
            "feature_map": feature_map,
            "global_feature": feature_map.mean(dim=(2, 3)),
            "attention_map": attention,
        }


def test_visual_prototype_shapes_with_mock_backbone():
    images = torch.randn(4, 3, 224, 224)
    boxes = torch.tensor(
        [
            [16.0, 18.0, 160.0, 170.0],
            [20.0, 24.0, 168.0, 176.0],
            [32.0, 30.0, 180.0, 190.0],
            [36.0, 34.0, 188.0, 196.0],
        ]
    )
    labels = torch.tensor([3, 3, 7, 7], dtype=torch.long)

    module = VisualPrototypeModule(backbone=MockBackbone(), return_debug=True)
    prototypes, class_ids, debug_info = module(images, boxes, labels)

    assert prototypes.shape == (2, 768)
    assert class_ids.tolist() == [3, 7]
    assert debug_info["roi_features"].shape == (4, 768, 7, 7)
    assert debug_info["roi_attention"].shape == (4, 1, 7, 7)
    assert debug_info["role_subprototypes"].shape == (2, 10, 768)
    assert debug_info["role_weights"].shape == (2, 10)
    assert debug_info["channel_weights"].shape == (4, 768)
    assert debug_info["decision_region_counts"].shape == (4, 3)
    assert debug_info["spatial_zentropy"].shape == (4, 768)
    assert debug_info["semantic_part_zentropy"].shape == (4, 768)
    assert debug_info["semantic_part_labels"].shape == (4, 7, 7)
    assert debug_info["instance_patch_zentropy"].shape == (4, 768)
    assert debug_info["total_zentropy"].shape == (4, 768)
    assert debug_info["inner_importance"].shape == (4, 768)
    assert debug_info["outer_importance"].shape == (4, 768)
    assert debug_info["redundancy_penalty"].shape == (4, 768)
    assert torch.all(debug_info["channel_weights"] >= 0)
    assert torch.all(debug_info["channel_weights"] <= 1)


def test_visual_prototype_diagnostic_methods_with_mock_backbone():
    images = torch.randn(4, 3, 224, 224)
    boxes = torch.tensor(
        [
            [16.0, 18.0, 160.0, 170.0],
            [20.0, 24.0, 168.0, 176.0],
            [32.0, 30.0, 180.0, 190.0],
            [36.0, 34.0, 188.0, 196.0],
        ]
    )
    labels = torch.tensor([3, 3, 7, 7], dtype=torch.long)

    for method in ["roi_no_zentropy", "zentropy_residual", "masked_zentropy"]:
        module = VisualPrototypeModule(
            backbone=MockBackbone(),
            prototype_method=method,
            return_debug=True,
        )
        prototypes, class_ids, debug_info = module(images, boxes, labels)

        assert prototypes.shape == (2, 768)
        assert class_ids.tolist() == [3, 7]
        assert debug_info["prototype_method"] == method
        assert debug_info["role_subprototypes"].shape == (2, 10, 768)
        if method == "roi_no_zentropy":
            assert debug_info["roi_features"].shape == (4, 768, 7, 7)
        elif method == "zentropy_residual":
            assert debug_info["roi_features"].shape == (4, 768, 7, 7)
            assert debug_info["channel_weights"].shape == (4, 768)
            assert debug_info["effective_channel_weights"].shape == (4, 768)
            assert torch.all(debug_info["effective_channel_weights"] >= 0.7)
            assert torch.all(debug_info["effective_channel_weights"] <= 1.0)
        else:
            assert debug_info["patch_masks"].shape == (4, 16, 16)
            assert debug_info["masked_zentropy_valid_mask"].shape[0] == 4
            assert debug_info["channel_weights"].shape == (4, 768)


def test_sinkhorn_subprototypes_are_multicenter_and_normalized():
    vectors = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [-1.0, 0.0],
            [-0.9, -0.1],
        ]
    )

    subprototypes, weights = build_sinkhorn_subprototypes(
        vectors,
        num_subprototypes=3,
        epochs=3,
        momentum=0.5,
        temperature=0.1,
        sinkhorn_iters=3,
    )

    assert subprototypes.shape == (3, 2)
    assert weights.shape == (3,)
    assert torch.isfinite(subprototypes).all()
    assert torch.isfinite(weights).all()
    assert torch.allclose(subprototypes.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-5)
