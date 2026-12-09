import pytest
import torch

from models.aligners import RelationalAlignmentLoss, pairwise_cosine_distance


def test_relational_alignment_loss_is_finite_for_multiple_prototypes():
    loss_fn = RelationalAlignmentLoss()
    visual = torch.randn(3, 512)
    text = torch.randn(3, 512)

    loss, debug = loss_fn(visual, text)

    assert loss.dim() == 0
    assert torch.isfinite(loss)
    assert debug["valid"] is True
    assert debug["visual_distance_matrix"].shape == (3, 3)
    assert debug["text_distance_matrix"].shape == (3, 3)


def test_relational_alignment_loss_returns_zero_for_single_prototype():
    loss_fn = RelationalAlignmentLoss()
    visual = torch.randn(1, 512)
    text = torch.randn(1, 512)

    loss, debug = loss_fn(visual, text)

    assert loss.item() == 0.0
    assert debug["valid"] is False
    assert debug["visual_distance_matrix"].shape == (1, 1)
    assert debug["text_distance_matrix"].shape == (1, 1)


def test_relational_alignment_loss_supports_batched_prototypes():
    loss_fn = RelationalAlignmentLoss()
    visual = torch.randn(2, 3, 512)
    text = torch.randn(2, 3, 512)

    loss, debug = loss_fn(visual, text)

    assert loss.dim() == 0
    assert torch.isfinite(loss)
    assert debug["valid"] is True
    assert debug["visual_distance_matrix"].shape == (2, 3, 3)
    assert debug["text_distance_matrix"].shape == (2, 3, 3)


def test_pairwise_cosine_distance_has_zero_diagonal_for_normal_inputs():
    features = torch.randn(4, 512)
    distance = pairwise_cosine_distance(features)

    assert distance.shape == (4, 4)
    assert torch.allclose(torch.diag(distance), torch.zeros(4), atol=1e-5)


def test_relational_alignment_loss_validates_matching_axes():
    loss_fn = RelationalAlignmentLoss()
    visual = torch.randn(3, 512)
    text = torch.randn(4, 512)

    with pytest.raises(ValueError, match="share batch/prototype"):
        loss_fn(visual, text)
