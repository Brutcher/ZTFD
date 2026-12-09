import pytest
import torch

from models.aligners import ProjectionAligner


def test_projection_aligner_shapes_and_norms_for_prototypes():
    aligner = ProjectionAligner(visual_dim=768, text_dim=512, out_dim=512)
    visual = torch.randn(3, 768)
    text = torch.randn(3, 512)

    visual_out, text_out = aligner(visual, text)

    assert visual_out.shape == (3, 512)
    assert text_out.shape == (3, 512)
    assert torch.allclose(visual_out.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(text_out.norm(dim=-1), torch.ones(3), atol=1e-5)


def test_projection_aligner_supports_batched_prototypes():
    aligner = ProjectionAligner(visual_dim=768, text_dim=512, out_dim=512)
    visual = torch.randn(2, 3, 768)
    text = torch.randn(2, 3, 512)

    visual_out, text_out = aligner(visual, text)

    assert visual_out.shape == (2, 3, 512)
    assert text_out.shape == (2, 3, 512)
    assert torch.allclose(visual_out.norm(dim=-1), torch.ones(2, 3), atol=1e-5)
    assert torch.allclose(text_out.norm(dim=-1), torch.ones(2, 3), atol=1e-5)


def test_projection_aligner_validates_matching_prototype_axes():
    aligner = ProjectionAligner(visual_dim=768, text_dim=512, out_dim=512)
    visual = torch.randn(3, 768)
    text = torch.randn(4, 512)

    with pytest.raises(ValueError, match="share batch/prototype"):
        aligner(visual, text)
