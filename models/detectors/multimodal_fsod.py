from typing import Dict, Optional

import torch
from torch import nn

from models.modules import (
    DualPrototypePredictionHead,
    MultimodalPrototypeFusion,
    ObjectDecoder,
    PrototypeGuidedQuerySelector,
    PrototypeInteractionModule,
    QueryFeatureExtractor,
)


class MultimodalFSODDetector(nn.Module):
    """Minimal multimodal few-shot detector forward path."""

    def __init__(
        self,
        backbone: Optional[nn.Module] = None,
        weights_path: str = "weights/dinov2_vitb14.pth",
        dinov2_repo_dir: Optional[str] = None,
        visual_dim: int = 768,
        text_dim: int = 512,
        d_model: int = 512,
        num_queries: int = 900,
        num_decoder_layers: int = 3,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.prototype_interaction = PrototypeInteractionModule(
            visual_dim=visual_dim,
            text_dim=text_dim,
            out_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            ffn_dim=ffn_dim,
        )
        self.query_extractor = QueryFeatureExtractor(
            backbone=backbone,
            weights_path=weights_path,
            dinov2_repo_dir=dinov2_repo_dir,
            feature_dim=visual_dim,
        )
        self.object_decoder = ObjectDecoder(
            input_dim=visual_dim,
            d_model=d_model,
            num_queries=num_queries,
            num_layers=num_decoder_layers,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
        )
        self.prototype_fusion = MultimodalPrototypeFusion(d_model=d_model, hidden_dim=d_model)
        self.query_selector = PrototypeGuidedQuerySelector(
            input_dim=visual_dim,
            d_model=d_model,
            num_queries=num_queries,
        )
        self.prediction_head = DualPrototypePredictionHead(
            d_model=d_model,
            hidden_dim=ffn_dim // 2,
        )

    def forward(
        self,
        query_images: torch.Tensor,
        visual_prototypes: torch.Tensor,
        text_prototypes: torch.Tensor,
        visual_role_subprototypes: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor | Dict[str, object]]:
        z_vis, z_txt, h_vis_txt, h_txt_vis, loss_rel, interaction_debug = self.prototype_interaction(
            visual_prototypes,
            text_prototypes,
        )
        multimodal_prototypes, prototype_gate = self.prototype_fusion(h_vis_txt, h_txt_vis)
        query_debug = self.query_extractor(query_images)
        selection_debug = self.query_selector(query_debug["query_tokens"], multimodal_prototypes)
        object_features = self.object_decoder(
            memory=selection_debug["memory"],
            selected_query_features=selection_debug["selected_query_features"],
            selected_class_ids=selection_debug["selected_class_ids"],
            multimodal_prototypes=multimodal_prototypes,
        )
        class_logits, pred_boxes, prediction_debug = self.prediction_head(
            object_features=object_features,
            multimodal_prototypes=multimodal_prototypes,
        )
        class_logits_zhang = prediction_debug.get("class_logits_zhang")
        class_logits_ours = class_logits

        debug_info = {
            "visual_aligned": z_vis.detach(),
            "text_aligned": z_txt.detach(),
            "visual_enhanced": h_vis_txt.detach(),
            "text_enhanced": h_txt_vis.detach(),
            "multimodal_prototypes": multimodal_prototypes.detach(),
            "prototype_fusion_gate": prototype_gate.detach(),
            "class_logits_zhang": class_logits_zhang.detach() if class_logits_zhang is not None else None,
            "class_logits_ours": class_logits_ours.detach(),
            "class_logits_ours_final": class_logits_ours.detach(),
            "query_tokens": query_debug["query_tokens"].detach(),
            "query_feature_map": query_debug["query_feature_map"].detach(),
            "query_attention_map": query_debug["query_attention_map"].detach(),
            "query_foreground_prior": query_debug["query_foreground_prior"].detach(),
            "global_feature": query_debug["global_feature"].detach(),
            "object_features": object_features.detach(),
            "selected_query_features": selection_debug["selected_query_features"].detach(),
            "selected_positions": selection_debug["selected_positions"].detach(),
            "selected_class_ids": selection_debug["selected_class_ids"].detach(),
            "selected_scores": selection_debug["selected_scores"].detach(),
            "token_scores": selection_debug["token_scores"].detach(),
            "token_class_scores": selection_debug["token_class_scores"].detach(),
            "relational_loss": loss_rel,
            "relational_valid": interaction_debug["relational_valid"],
            **prediction_debug,
        }
        return {
            "class_logits": class_logits,
            "class_logits_zhang": class_logits_zhang if class_logits_zhang is not None else class_logits,
            "class_logits_ours": class_logits_ours,
            "pred_boxes": pred_boxes,
            "debug_info": debug_info,
        }
