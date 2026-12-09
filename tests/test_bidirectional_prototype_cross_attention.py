import pytest
import torch

from models.modules import BidirectionalPrototypeCrossAttention


def test_cross_attention_accepts_unbatched_prototypes():
    module = BidirectionalPrototypeCrossAttention(d_model=512, num_heads=8, ffn_dim=1024)
    visual_proto = torch.randn(3, 512)
    text_proto = torch.randn(3, 512)

    visual_enhanced, text_enhanced, debug = module(visual_proto, text_proto)

    assert visual_enhanced.shape == (3, 512)
    assert text_enhanced.shape == (3, 512)
    assert debug["vis_to_txt_attn"].shape == (8, 3, 3)
    assert debug["txt_to_vis_attn"].shape == (8, 3, 3)
    assert torch.isfinite(visual_enhanced).all()
    assert torch.isfinite(text_enhanced).all()


def test_cross_attention_accepts_batched_prototypes():
    module = BidirectionalPrototypeCrossAttention(d_model=512, num_heads=8, ffn_dim=1024)
    visual_proto = torch.randn(2, 3, 512)
    text_proto = torch.randn(2, 3, 512)

    visual_enhanced, text_enhanced, debug = module(visual_proto, text_proto)

    assert visual_enhanced.shape == (2, 3, 512)
    assert text_enhanced.shape == (2, 3, 512)
    assert debug["vis_to_txt_attn"].shape == (2, 8, 3, 3)
    assert debug["txt_to_vis_attn"].shape == (2, 8, 3, 3)


def test_cross_attention_rejects_wrong_feature_dim():
    module = BidirectionalPrototypeCrossAttention(d_model=512, num_heads=8)
    visual_proto = torch.randn(3, 256)
    text_proto = torch.randn(3, 512)

    with pytest.raises(ValueError, match="visual_proto last dim"):
        module(visual_proto, text_proto)


def test_cross_attention_rejects_mismatched_prototype_count():
    module = BidirectionalPrototypeCrossAttention(d_model=512, num_heads=8)
    visual_proto = torch.randn(3, 512)
    text_proto = torch.randn(4, 512)

    with pytest.raises(ValueError, match="share batch/prototype"):
        module(visual_proto, text_proto)
