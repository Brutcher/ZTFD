import torch

from models.modules import PrototypeGuidedQuerySelector


def test_prototype_guided_query_selector_outputs_topk_queries():
    selector = PrototypeGuidedQuerySelector(input_dim=768, d_model=512, num_queries=5)
    query_tokens = torch.randn(2, 12, 768)
    prototypes = torch.randn(3, 512)

    outputs = selector(query_tokens, prototypes)

    assert outputs["memory"].shape == (2, 12, 512)
    assert outputs["selected_query_features"].shape == (2, 5, 512)
    assert outputs["selected_positions"].shape == (2, 5)
    assert outputs["selected_class_ids"].shape == (2, 5)
    assert outputs["selected_scores"].shape == (2, 5)
    assert outputs["token_scores"].shape == (2, 12)
    assert outputs["token_class_scores"].shape == (2, 12, 3)
    assert torch.all(outputs["selected_positions"] >= 0)
    assert torch.all(outputs["selected_positions"] < 12)
    assert torch.all(outputs["selected_class_ids"] >= 0)
    assert torch.all(outputs["selected_class_ids"] < 3)
