import torch
from torch import nn

from models.detectors import MultimodalFSODDetector


class MockBackbone(nn.Module):
    def forward(self, images):
        batch_size = images.shape[0]
        return {
            "feature_map": torch.randn(batch_size, 768, 37, 37, device=images.device),
            "global_feature": torch.randn(batch_size, 768, device=images.device),
            "attention_map": torch.rand(batch_size, 1, 37, 37, device=images.device),
        }


def test_multimodal_fsod_detector_forward_with_mock_backbone():
    detector = MultimodalFSODDetector(
        backbone=MockBackbone(),
        num_queries=100,
        num_decoder_layers=1,
        ffn_dim=1024,
    )
    query_images = torch.randn(2, 3, 518, 518)
    visual_prototypes = torch.randn(3, 768)
    text_prototypes = torch.randn(3, 512)

    outputs = detector(query_images, visual_prototypes, text_prototypes)

    assert outputs["class_logits"].shape == (2, 100, 4)
    assert outputs["class_logits_zhang"].shape == (2, 100, 4)
    assert outputs["class_logits_ours"].shape == (2, 100, 4)
    assert outputs["pred_boxes"].shape == (2, 100, 4)
    assert outputs["debug_info"]["class_logits_zhang"].shape == (2, 100, 4)
    assert outputs["debug_info"]["class_logits_ours"].shape == (2, 100, 4)
    assert outputs["debug_info"]["logits_fg"].shape == (2, 100, 3)
    assert outputs["debug_info"]["objectness_logits"].shape == (2, 100, 1)
    assert outputs["debug_info"]["objectness_prob"].shape == (2, 100, 1)
    assert outputs["debug_info"]["background_logits"].shape == (2, 100, 1)
    assert outputs["debug_info"]["multimodal_prototypes"].shape == (3, 512)
    assert outputs["debug_info"]["prototype_fusion_gate"].shape == (3, 1)
    assert outputs["debug_info"]["selected_query_features"].shape == (2, 100, 512)
    assert outputs["debug_info"]["selected_positions"].shape == (2, 100)
    assert outputs["debug_info"]["selected_class_ids"].shape == (2, 100)
    assert outputs["debug_info"]["token_scores"].shape == (2, 37 * 37)
    assert outputs["debug_info"]["token_class_scores"].shape == (2, 37 * 37, 3)
    assert outputs["debug_info"]["query_attention_map"].shape == (2, 1, 37, 37)
    assert outputs["debug_info"]["query_foreground_prior"].shape == (2, 37 * 37)
    assert outputs["debug_info"]["relational_valid"] is True
