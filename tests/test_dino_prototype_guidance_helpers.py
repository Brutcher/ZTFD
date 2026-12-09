import importlib
import sys
from pathlib import Path

import torch

from models.detectors.dino_prototype_fsod import (
    compute_small_object_prototype_query_prior,
    project_small_local_roles_for_topk,
    text_guided_subprototype_alignment,
    text_guided_visual_subprototype_context,
    zhang_text_guided_subprototype_alignment,
)
from models.modules import TextGuidedSubprototypeCrossAttention


def load_dino_transformer_module():
    repo = Path(__file__).resolve().parents[1] / "DINO-main"
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return importlib.import_module("models.dino.deformable_transformer")


def test_small_object_prototype_query_prior_shape_and_clamp():
    object_features = torch.randn(2, 4, 8)
    role_subprototypes = torch.randn(3, 3, 8)
    dino_objectness_weight = torch.ones(2, 4, 1)

    prior = compute_small_object_prototype_query_prior(
        object_features=object_features,
        role_subprototypes=role_subprototypes,
        dino_objectness_weight=dino_objectness_weight,
        temperature=0.01,
    )

    assert prior.shape == (2, 4, 1)
    assert torch.isfinite(prior).all()
    assert prior.min() >= -2.0
    assert prior.max() <= 2.0


def test_small_object_prototype_query_prior_is_suppressed_by_dino_objectness():
    object_features = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    role_subprototypes = torch.tensor(
        [
            [[-1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
        ]
    )
    high_objectness = torch.ones(1, 2, 1)
    low_objectness = torch.zeros(1, 2, 1)

    high_prior = compute_small_object_prototype_query_prior(
        object_features=object_features,
        role_subprototypes=role_subprototypes,
        dino_objectness_weight=high_objectness,
    )
    low_prior = compute_small_object_prototype_query_prior(
        object_features=object_features,
        role_subprototypes=role_subprototypes,
        dino_objectness_weight=low_objectness,
    )

    assert high_prior.mean() > 0.0
    assert torch.equal(low_prior, torch.zeros_like(low_prior))


def test_small_object_prototype_query_prior_uses_all_multicenter_roles():
    object_features = torch.tensor([[[1.0, 0.0]]])
    role_subprototypes = torch.tensor(
        [
            [[1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]],
        ]
    )
    dino_objectness_weight = torch.ones(1, 1, 1)

    prior = compute_small_object_prototype_query_prior(
        object_features=object_features,
        role_subprototypes=role_subprototypes,
        dino_objectness_weight=dino_objectness_weight,
        temperature=1.0,
    )

    assert prior.item() > 0.0


def test_small_object_query_prior_gate_is_initialized_conservatively():
    gate = torch.sigmoid(torch.tensor(-4.0)) * 0.2
    max_prior = torch.tensor(2.0)

    max_logit_delta = gate * max_prior

    assert max_logit_delta < 0.01


def test_project_small_local_roles_for_topk_uses_all_multicenter_roles():
    projection = torch.nn.Identity()
    role_subprototypes = torch.tensor(
        [
            [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
            [[0.0, 1.0], [0.0, 2.0], [0.0, 3.0]],
        ]
    )

    projected = project_small_local_roles_for_topk(role_subprototypes, projection)

    assert projected.shape == (2, 3, 2)
    assert torch.equal(projected[0, 0], role_subprototypes[0, 0])
    assert torch.equal(projected[1, 2], role_subprototypes[1, 2])


def test_prototype_topk_scores_shape_and_clamp():
    module = load_dino_transformer_module()
    memory = torch.randn(2, 5, 4)
    prototypes = torch.randn(3, 2, 4)

    scores = module.compute_prototype_topk_scores(memory, prototypes, temperature=0.01)

    assert scores.shape == (2, 5)
    assert torch.isfinite(scores).all()
    assert scores.min() >= -2.0
    assert scores.max() <= 2.0


def test_prototype_guided_query_selection_returns_scores_and_class_ids():
    module = load_dino_transformer_module()
    memory = torch.randn(2, 5, 4)
    prototypes = torch.randn(3, 4)

    scores, class_ids = module.compute_prototype_guided_query_selection(memory, prototypes, temperature=0.2)
    content = module.gather_prototype_content(prototypes, class_ids)

    assert scores.shape == (2, 5)
    assert class_ids.shape == (2, 5)
    assert content.shape == (2, 5, 4)
    assert torch.isfinite(scores).all()
    assert class_ids.min() >= 0
    assert class_ids.max() < 3


def test_prototype_topk_gate_is_more_conservative_than_post_decoder_prior():
    gate = torch.sigmoid(torch.tensor(-4.0)) * 0.05
    max_prior = torch.tensor(2.0)

    max_score_delta = gate * max_prior

    assert max_score_delta < 0.002


def test_text_guided_visual_subprototype_context_selects_matching_center():
    text = torch.tensor([[1.0, 0.0]])
    visual = torch.tensor([[[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]]])

    context, attention = text_guided_visual_subprototype_context(text, visual, temperature=0.1)

    assert context.shape == (1, 2)
    assert attention.shape == (1, 3)
    assert attention.argmax(dim=-1).item() == 1
    assert torch.allclose(context.norm(dim=-1), torch.ones(1), atol=1e-5)


def test_text_guided_subprototype_alignment_uses_text_as_query():
    class DummyAligner:
        normalize = True
        visual_proj = torch.nn.Identity()
        text_norm = torch.nn.Identity()
        text_proj = torch.nn.Identity()

    class DummyAlignment(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.aligner = DummyAligner()

        def relational_loss(self, visual, text):
            return visual.sum() * 0.0, {
                "valid": True,
                "visual_distance_matrix": visual @ visual.t(),
                "text_distance_matrix": text @ text.t(),
            }

    class DummyInteraction(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.alignment = DummyAlignment()

    visual_subprototypes = torch.tensor([[[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]]])
    text = torch.tensor([[1.0, 0.0]])

    visual_context, text_aligned, aligned_subprototypes, attention, loss, debug = text_guided_subprototype_alignment(
        visual_subprototypes,
        text,
        DummyInteraction(),
        temperature=0.1,
    )

    assert visual_context.shape == (1, 2)
    assert text_aligned.shape == (1, 2)
    assert aligned_subprototypes.shape == (1, 3, 2)
    assert attention.argmax(dim=-1).item() == 1
    assert torch.isfinite(loss)
    assert debug["relational_valid"] is True


def test_zhang_text_guided_subprototype_alignment_uses_cross_attention():
    class DummyAligner:
        normalize = True
        visual_proj = torch.nn.Identity()
        text_norm = torch.nn.Identity()
        text_proj = torch.nn.Identity()

    class DummyAlignment(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.aligner = DummyAligner()

        def relational_loss(self, visual, text):
            return visual.sum() * 0.0, {
                "valid": True,
                "visual_distance_matrix": visual @ visual.t(),
                "text_distance_matrix": text @ text.t(),
            }

    class DummyInteraction(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.alignment = DummyAlignment()

    visual_subprototypes = torch.randn(2, 4, 8)
    text = torch.randn(2, 8)
    attention = TextGuidedSubprototypeCrossAttention(d_model=8, num_heads=2)

    visual_context, text_enhanced, aligned_subprototypes, attn_weights, loss, debug = (
        zhang_text_guided_subprototype_alignment(
            visual_subprototypes,
            text,
            DummyInteraction(),
            attention,
        )
    )

    assert visual_context.shape == (2, 8)
    assert text_enhanced.shape == (2, 8)
    assert aligned_subprototypes.shape == (2, 4, 8)
    assert attn_weights.shape == (2, 2, 4)
    assert torch.isfinite(loss)
    assert debug["cross_attention"]["txt_to_visual_subprototype_attn"].shape == (2, 2, 1, 4)
