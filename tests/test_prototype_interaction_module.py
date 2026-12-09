import torch

from models.modules import PrototypeInteractionModule


def test_prototype_interaction_module_runs_on_mock_prototypes():
    module = PrototypeInteractionModule(
        visual_dim=768,
        text_dim=512,
        out_dim=512,
        num_heads=8,
        ffn_dim=1024,
    )
    visual_proto = torch.randn(3, 768)
    text_proto = torch.randn(3, 512)

    z_vis, z_txt, h_vis_txt, h_txt_vis, loss_rel, debug = module(visual_proto, text_proto)

    assert z_vis.shape == (3, 512)
    assert z_txt.shape == (3, 512)
    assert h_vis_txt.shape == (3, 512)
    assert h_txt_vis.shape == (3, 512)
    assert torch.isfinite(loss_rel)
    assert debug["relational_valid"] is True
    assert debug["cross_attention"]["vis_to_txt_attn"].shape == (8, 3, 3)
    assert debug["cross_attention"]["txt_to_vis_attn"].shape == (8, 3, 3)


def test_prototype_interaction_module_single_class_has_invalid_relation():
    module = PrototypeInteractionModule(
        visual_dim=768,
        text_dim=512,
        out_dim=512,
        num_heads=8,
        ffn_dim=1024,
    )
    visual_proto = torch.randn(1, 768)
    text_proto = torch.randn(1, 512)

    z_vis, z_txt, h_vis_txt, h_txt_vis, loss_rel, debug = module(visual_proto, text_proto)

    assert z_vis.shape == (1, 512)
    assert z_txt.shape == (1, 512)
    assert h_vis_txt.shape == (1, 512)
    assert h_txt_vis.shape == (1, 512)
    assert loss_rel.item() == 0.0
    assert debug["relational_valid"] is False
