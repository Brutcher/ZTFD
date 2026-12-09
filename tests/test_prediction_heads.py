import torch

from models.modules import DualPrototypePredictionHead, ObjectDecoder, PrototypeGuidedQuerySelector


def test_object_decoder_outputs_object_features():
    decoder = ObjectDecoder(
        input_dim=768,
        d_model=512,
        num_queries=100,
        num_layers=1,
        num_heads=8,
        ffn_dim=1024,
    )
    query_tokens = torch.randn(2, 37 * 37, 768)
    selector = PrototypeGuidedQuerySelector(input_dim=768, d_model=512, num_queries=100)
    multimodal_proto = torch.randn(3, 512)
    selected = selector(query_tokens, multimodal_proto)

    object_features = decoder(
        memory=selected["memory"],
        selected_query_features=selected["selected_query_features"],
        selected_class_ids=selected["selected_class_ids"],
        multimodal_prototypes=multimodal_proto,
    )

    assert object_features.shape == (2, 100, 512)
    assert torch.isfinite(object_features).all()


def test_dual_prototype_prediction_head_outputs_logits_and_boxes():
    head = DualPrototypePredictionHead(d_model=512, hidden_dim=1024)
    object_features = torch.randn(2, 100, 512)
    multimodal_proto = torch.randn(3, 512)

    class_logits, pred_boxes, debug = head(
        object_features=object_features,
        multimodal_prototypes=multimodal_proto,
    )

    assert debug["logits_fg"].shape == (2, 100, 3)
    assert debug["logits_fg_zhang"].shape == (2, 100, 3)
    assert debug["logits_fg_ours"].shape == (2, 100, 3)
    assert debug["class_logits_zhang"].shape == (2, 100, 4)
    assert debug["class_logits_ours"].shape == (2, 100, 4)
    assert debug["objectness_logits"].shape == (2, 100, 1)
    assert debug["objectness_prob"].shape == (2, 100, 1)
    assert debug["background_logits"].shape == (2, 100, 1)
    assert class_logits.shape == (2, 100, 4)
    assert pred_boxes.shape == (2, 100, 4)
    assert not torch.allclose(debug["logits_fg_zhang"], debug["logits_fg_ours"])
    assert torch.all(debug["objectness_prob"] >= 0)
    assert torch.all(debug["objectness_prob"] <= 1)
    assert torch.all(pred_boxes >= 0)
    assert torch.all(pred_boxes <= 1)
