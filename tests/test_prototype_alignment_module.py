import torch

from models.aligners import PrototypeAlignmentModule


def test_prototype_alignment_module_outputs_shapes_and_loss():
    module = PrototypeAlignmentModule(visual_dim=768, text_dim=512, out_dim=512)
    visual = torch.randn(3, 768)
    text = torch.randn(3, 512)

    visual_aligned, text_aligned, loss_rel, debug = module(visual, text)

    assert visual_aligned.shape == (3, 512)
    assert text_aligned.shape == (3, 512)
    assert loss_rel.dim() == 0
    assert torch.isfinite(loss_rel)
    assert debug["relational_valid"] is True
    assert debug["visual_distance_matrix"].shape == (3, 3)
    assert debug["text_distance_matrix"].shape == (3, 3)


def test_prototype_alignment_module_single_class_marks_relation_invalid():
    module = PrototypeAlignmentModule(visual_dim=768, text_dim=512, out_dim=512)
    visual = torch.randn(1, 768)
    text = torch.randn(1, 512)

    visual_aligned, text_aligned, loss_rel, debug = module(visual, text)

    assert visual_aligned.shape == (1, 512)
    assert text_aligned.shape == (1, 512)
    assert loss_rel.item() == 0.0
    assert debug["relational_valid"] is False


def test_prototype_alignment_module_supports_batched_inputs():
    module = PrototypeAlignmentModule(visual_dim=768, text_dim=512, out_dim=512)
    visual = torch.randn(2, 3, 768)
    text = torch.randn(2, 3, 512)

    visual_aligned, text_aligned, loss_rel, debug = module(visual, text)

    assert visual_aligned.shape == (2, 3, 512)
    assert text_aligned.shape == (2, 3, 512)
    assert loss_rel.dim() == 0
    assert debug["visual_distance_matrix"].shape == (2, 3, 3)
    assert debug["text_distance_matrix"].shape == (2, 3, 3)
