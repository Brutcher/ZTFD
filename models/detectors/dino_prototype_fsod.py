import importlib.util
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
from torch import nn
from torch.nn import functional as F

from models.detectors.multimodal_fsod import MultimodalFSODDetector
from models.modules import (
    DualPrototypePredictionHead,
    MultimodalPrototypeFusion,
    PrototypeInteractionModule,
    TextGuidedSubprototypeCrossAttention,
)
from models.modules.prediction_heads import cosine_logits, prototype_context


class DINOPrototypeFSODDetector(nn.Module):
    """DINO-DETR based multimodal prototype FSOD detector.

    `backend="external"` loads the official IDEA-Research DINO-DETR repo from
    `DINO-main` and reuses its mature localization branch. The official DINO
    decoder features are projected to the prototype space and classified with
    our fused visual/text prototypes.
    """

    def __init__(
        self,
        backend: str = "external",
        dino_repo_dir: str = "DINO-main",
        dino_config: Optional[str] = None,
        dino_checkpoint: Optional[str] = None,
        dino_checkpoint_load_mode: str = "full",
        dino_visual_transfer_checkpoint: Optional[str] = None,
        weights_path: str = "weights/dinov2_vitb14.pth",
        dinov2_repo_dir: Optional[str] = "dinov2-main",
        visual_dim: int = 768,
        text_dim: int = 512,
        d_model: int = 512,
        num_queries: int = 900,
        num_classes: int = 91,
        freeze_dino_backbone: bool = False,
        lightweight_num_queries: int = 900,
        lightweight_decoder_layers: int = 3,
        lightweight_ffn_dim: int = 2048,
        use_dino_objectness_prior: bool = False,
        use_prototype_box_residual: bool = False,
        use_prototype_feature_residual: bool = False,
        use_prototype_query_prior: bool = False,
        use_small_object_prototype_query_prior: bool = False,
        use_prototype_topk_query_selection: bool = False,
        use_prototype_deep_query_guidance: bool = False,
        use_text_guided_subprototype_fusion: bool = True,
        use_subprototype_context_fusion: bool = False,
        prototype_classifier_style: str = "softmax_bg",
        use_dino_dn: bool = False,
        train_dino_decoder_layers: int = 0,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.dino_repo_dir = dino_repo_dir
        self.dino_config = dino_config
        self.dino_checkpoint = dino_checkpoint
        if backend == "external":
            self.detector = ExternalDINOPrototypeBackend(
                dino_repo_dir=dino_repo_dir,
                dino_config=dino_config,
                dino_checkpoint=dino_checkpoint,
                dino_checkpoint_load_mode=dino_checkpoint_load_mode,
                dino_visual_transfer_checkpoint=dino_visual_transfer_checkpoint,
                visual_dim=visual_dim,
                text_dim=text_dim,
                d_model=d_model,
                num_queries=num_queries,
                num_classes=num_classes,
                freeze_dino_backbone=freeze_dino_backbone,
                use_dino_objectness_prior=use_dino_objectness_prior,
                use_prototype_box_residual=use_prototype_box_residual,
                use_prototype_feature_residual=use_prototype_feature_residual,
                use_prototype_query_prior=use_prototype_query_prior,
                use_small_object_prototype_query_prior=use_small_object_prototype_query_prior,
                use_prototype_topk_query_selection=use_prototype_topk_query_selection,
                use_prototype_deep_query_guidance=use_prototype_deep_query_guidance,
                use_text_guided_subprototype_fusion=use_text_guided_subprototype_fusion,
                use_subprototype_context_fusion=use_subprototype_context_fusion,
                prototype_classifier_style=prototype_classifier_style,
                use_dino_dn=use_dino_dn,
                train_dino_decoder_layers=train_dino_decoder_layers,
            )
        elif backend == "lightweight":
            self.detector = MultimodalFSODDetector(
                weights_path=weights_path,
                dinov2_repo_dir=dinov2_repo_dir,
                num_queries=num_queries if lightweight_num_queries is None else min(num_queries, lightweight_num_queries),
                num_decoder_layers=lightweight_decoder_layers,
                ffn_dim=lightweight_ffn_dim,
            )
        else:
            raise ValueError("backend must be 'external' or 'lightweight'")

    def forward(
        self,
        images: torch.Tensor,
        visual_prototypes: torch.Tensor,
        text_prototypes: torch.Tensor,
        visual_role_subprototypes: Optional[torch.Tensor] = None,
        targets: Optional[list[dict]] = None,
    ) -> Dict[str, torch.Tensor | Dict[str, object]]:
        if self.backend == "external":
            return self.detector(images, visual_prototypes, text_prototypes, visual_role_subprototypes, targets=targets)
        return self.detector(images, visual_prototypes, text_prototypes, visual_role_subprototypes)


class ExternalDINOPrototypeBackend(nn.Module):
    """Adapter around official DINO-DETR with prototype-level classification."""

    def __init__(
        self,
        dino_repo_dir: str,
        dino_config: Optional[str],
        dino_checkpoint: Optional[str],
        dino_checkpoint_load_mode: str,
        dino_visual_transfer_checkpoint: Optional[str],
        visual_dim: int,
        text_dim: int,
        d_model: int,
        num_queries: int,
        num_classes: int,
        freeze_dino_backbone: bool,
        use_dino_objectness_prior: bool,
        use_prototype_box_residual: bool,
        use_prototype_feature_residual: bool,
        use_prototype_query_prior: bool,
        use_small_object_prototype_query_prior: bool,
        use_prototype_topk_query_selection: bool,
        use_prototype_deep_query_guidance: bool,
        use_text_guided_subprototype_fusion: bool,
        use_subprototype_context_fusion: bool,
        prototype_classifier_style: str,
        use_dino_dn: bool,
        train_dino_decoder_layers: int,
    ) -> None:
        super().__init__()
        repo = Path(dino_repo_dir).resolve()
        if not repo.exists():
            raise FileNotFoundError(
                f"Official DINO-DETR repo not found: {repo}. "
                "Please place IDEA-Research DINO under DINO-main or pass --dino-repo-dir."
            )

        config_path = Path(dino_config).resolve() if dino_config else repo / "config" / "DINO" / "DINO_4scale.py"
        if not config_path.exists():
            raise FileNotFoundError(f"DINO config not found: {config_path}")

        self.dino_model, self.dino_hidden_dim = build_official_dino(
            repo=repo,
            config_path=config_path,
            num_queries=num_queries,
            num_classes=num_classes,
            use_dino_dn=use_dino_dn,
        )
        if dino_checkpoint:
            load_dino_checkpoint(
                self.dino_model,
                Path(dino_checkpoint).resolve(),
                load_mode=dino_checkpoint_load_mode,
            )
        if dino_visual_transfer_checkpoint:
            load_dino_checkpoint(
                self.dino_model,
                Path(dino_visual_transfer_checkpoint).resolve(),
                load_mode="visual",
            )
        if freeze_dino_backbone:
            for param in self.dino_model.backbone.parameters():
                param.requires_grad = False
        if train_dino_decoder_layers > 0:
            freeze_dino_except_decoder_tail(self.dino_model, train_dino_decoder_layers)

        if prototype_classifier_style not in {"softmax_bg", "sigmoid_focal"}:
            raise ValueError("prototype_classifier_style must be 'softmax_bg' or 'sigmoid_focal'")
        self.prototype_classifier_style = prototype_classifier_style
        self.has_background_class = prototype_classifier_style == "softmax_bg"
        self.use_dino_dn = use_dino_dn
        self.prototype_interaction = PrototypeInteractionModule(
            visual_dim=visual_dim,
            text_dim=text_dim,
            out_dim=d_model,
        )
        self.prototype_fusion = MultimodalPrototypeFusion(d_model=d_model, hidden_dim=d_model)
        self.text_guided_subprototype_attention = TextGuidedSubprototypeCrossAttention(d_model=d_model)
        self.decoder_projection = nn.Sequential(
            nn.LayerNorm(self.dino_hidden_dim),
            nn.Linear(self.dino_hidden_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.prediction_head = DualPrototypePredictionHead(
            d_model=d_model,
            hidden_dim=1024,
            use_background_class=prototype_classifier_style == "softmax_bg",
            add_objectness_to_logits=prototype_classifier_style == "softmax_bg",
        )
        self.use_dino_objectness_prior = use_dino_objectness_prior
        if use_dino_objectness_prior:
            self.dino_objectness_prior_gate = nn.Parameter(torch.zeros(1))
        self.use_prototype_query_prior = use_prototype_query_prior
        if use_prototype_query_prior:
            self.prototype_query_prior_gate = nn.Parameter(torch.zeros(1))
        self.use_small_object_prototype_query_prior = use_small_object_prototype_query_prior
        if use_small_object_prototype_query_prior:
            self.small_object_query_prior_gate = nn.Parameter(torch.tensor(-4.0))
        self.use_prototype_topk_query_selection = use_prototype_topk_query_selection
        if use_prototype_topk_query_selection:
            self.prototype_topk_query_gate = nn.Parameter(torch.tensor(-4.0))
            self.prototype_topk_projection = nn.Sequential(
                nn.LayerNorm(visual_dim),
                nn.Linear(visual_dim, self.dino_hidden_dim),
                nn.GELU(),
                nn.Linear(self.dino_hidden_dim, self.dino_hidden_dim),
                nn.LayerNorm(self.dino_hidden_dim),
            )
        self.use_prototype_deep_query_guidance = use_prototype_deep_query_guidance
        if use_prototype_deep_query_guidance:
            self.prototype_query_selection_gate = nn.Parameter(torch.tensor(-3.0))
            self.prototype_content_query_gate = nn.Parameter(torch.tensor(-3.0))
            self.prototype_query_guidance_projection = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, self.dino_hidden_dim),
                nn.GELU(),
                nn.Linear(self.dino_hidden_dim, self.dino_hidden_dim),
                nn.LayerNorm(self.dino_hidden_dim),
            )
        self.use_text_guided_subprototype_fusion = use_text_guided_subprototype_fusion
        self.use_subprototype_context_fusion = use_subprototype_context_fusion
        if use_subprototype_context_fusion:
            self.subprototype_context_gate = nn.Parameter(torch.tensor(-4.0))
        self.use_prototype_feature_residual = use_prototype_feature_residual
        if use_prototype_feature_residual:
            self.prototype_feature_residual_gate = nn.Parameter(torch.zeros(1))
            self.prototype_feature_residual_head = nn.Sequential(
                nn.LayerNorm(d_model * 2),
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
        self.use_prototype_box_residual = use_prototype_box_residual
        if use_prototype_box_residual:
            self.prototype_box_residual_gate = nn.Parameter(torch.zeros(1))
            self.prototype_box_residual_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, 4),
            )

    def forward(
        self,
        images: torch.Tensor,
        visual_prototypes: torch.Tensor,
        text_prototypes: torch.Tensor,
        visual_role_subprototypes: Optional[torch.Tensor] = None,
        targets: Optional[list[dict]] = None,
    ) -> Dict[str, torch.Tensor | Dict[str, object]]:
        prototype_role_subprototypes = None
        subprototype_attention = None
        if visual_role_subprototypes is not None and self.use_text_guided_subprototype_fusion:
            z_vis, z_txt, prototype_role_subprototypes, subprototype_attention, loss_rel, alignment_debug = (
                zhang_text_guided_subprototype_alignment(
                    visual_role_subprototypes=visual_role_subprototypes,
                    text_prototypes=text_prototypes,
                    prototype_interaction=self.prototype_interaction,
                    text_guided_attention=self.text_guided_subprototype_attention,
                )
            )
            h_vis_txt = z_vis
            h_txt_vis = z_txt
            interaction_debug = {
                "alignment": alignment_debug,
                "cross_attention": alignment_debug["cross_attention"],
                "relational_valid": alignment_debug["relational_valid"],
            }
        else:
            z_vis, z_txt, h_vis_txt, h_txt_vis, loss_rel, interaction_debug = self.prototype_interaction(
                visual_prototypes,
                text_prototypes,
            )
            if visual_role_subprototypes is not None:
                prototype_role_subprototypes = align_visual_role_subprototypes(
                    visual_role_subprototypes,
                    self.prototype_interaction,
                )
        subprototype_visual_context = None
        visual_for_fusion = h_vis_txt
        subprototype_context_gate = None
        if self.use_subprototype_context_fusion and prototype_role_subprototypes is not None:
            subprototype_visual_context, subprototype_attention = text_guided_visual_subprototype_context(
                text_prototypes=z_txt,
                visual_subprototypes=prototype_role_subprototypes,
            )
            subprototype_context_gate = torch.sigmoid(self.subprototype_context_gate) * 0.2
        multimodal_prototypes, prototype_gate = self.prototype_fusion(visual_for_fusion, h_txt_vis)
        prototype_topk_prototypes = None
        prototype_topk_weight = None
        prototype_query_guidance_prototypes = None
        prototype_query_selection_weight = None
        prototype_content_query_weight = None
        if self.use_prototype_deep_query_guidance:
            prototype_query_guidance_prototypes = self.prototype_query_guidance_projection(multimodal_prototypes)
            prototype_query_selection_weight = torch.sigmoid(self.prototype_query_selection_gate) * 0.2
            prototype_content_query_weight = torch.sigmoid(self.prototype_content_query_gate) * 0.2
        if self.use_prototype_topk_query_selection and visual_role_subprototypes is not None:
            prototype_topk_prototypes = project_small_local_roles_for_topk(
                visual_role_subprototypes,
                self.prototype_topk_projection,
            )
            prototype_topk_weight = torch.sigmoid(self.prototype_topk_query_gate) * 0.05
        dino_outputs = self._forward_dino_with_optional_topk_prior(
            images=images,
            prototype_topk_prototypes=prototype_topk_prototypes,
            prototype_topk_weight=prototype_topk_weight,
            prototype_query_guidance_prototypes=prototype_query_guidance_prototypes,
            prototype_query_selection_weight=prototype_query_selection_weight,
            prototype_content_query_weight=prototype_content_query_weight,
            targets=targets,
        )
        if "decoder_features" not in dino_outputs:
            raise RuntimeError(
                "DINO output does not include decoder_features. "
                "Please keep the project patch in DINO-main/models/dino/dino.py."
            )

        decoder_features = dino_outputs["decoder_features"]
        object_features = self.decoder_projection(decoder_features)
        dino_objectness_prior = compute_dino_objectness_prior(dino_outputs["pred_logits"])
        dino_objectness_weight = dino_objectness_prior.sigmoid()
        feature_residual = None
        feature_residual_gate = None
        feature_context = prototype_context(object_features, multimodal_prototypes)
        if self.use_prototype_feature_residual:
            feature_residual_input = torch.cat([object_features, feature_context], dim=-1)
            feature_residual = self.prototype_feature_residual_head(feature_residual_input)
            feature_residual = bound_feature_residual(feature_residual)
            feature_residual_gate = self.prototype_feature_residual_gate.view(1, 1, 1)
            object_features = object_features + feature_residual_gate * dino_objectness_weight * feature_residual

        class_logits, _, prediction_debug = self.prediction_head(
            object_features=object_features,
            multimodal_prototypes=multimodal_prototypes,
        )
        prototype_query_prior = None
        prototype_query_prior_gate = None
        if self.use_prototype_query_prior:
            prototype_query_prior = compute_prototype_query_prior(object_features, multimodal_prototypes)
            prototype_query_prior_gate = self.prototype_query_prior_gate.view(1, 1, 1)
            class_logits = add_foreground_prior(class_logits, prototype_query_prior_gate * prototype_query_prior, self.has_background_class)
        small_object_query_prior = None
        small_object_query_prior_gate = None
        if self.use_small_object_prototype_query_prior and visual_role_subprototypes is not None:
            small_object_query_prior = compute_small_object_prototype_query_prior(
                object_features=object_features,
                role_subprototypes=prototype_role_subprototypes,
                dino_objectness_weight=dino_objectness_weight,
            )
            small_object_query_prior_gate = torch.sigmoid(self.small_object_query_prior_gate).view(1, 1, 1) * 0.2
            class_logits = add_foreground_prior(class_logits, small_object_query_prior_gate * small_object_query_prior, self.has_background_class)
        dino_prior_gate = None
        if self.use_dino_objectness_prior:
            dino_prior_gate = self.dino_objectness_prior_gate.view(1, 1, 1)
            class_logits = add_foreground_prior(class_logits, dino_prior_gate * dino_objectness_prior, self.has_background_class)
        class_logits_zhang = prediction_debug.get("class_logits_zhang")
        class_logits_ours = class_logits
        pred_boxes = dino_outputs["pred_boxes"]
        box_residual = None
        box_residual_gate = None
        if self.use_prototype_box_residual:
            box_context = prototype_context(object_features, multimodal_prototypes)
            box_residual_features = object_features + box_context
            box_residual = 0.05 * torch.tanh(self.prototype_box_residual_head(box_residual_features))
            box_residual_gate = self.prototype_box_residual_gate.view(1, 1, 1)
            pred_boxes = apply_box_residual(pred_boxes, box_residual_gate * box_residual)

        aux_outputs = build_prototype_aux_outputs(
            dino_outputs=dino_outputs,
            decoder_projection=self.decoder_projection,
            prediction_head=self.prediction_head,
            multimodal_prototypes=multimodal_prototypes,
        )
        dn_outputs = build_prototype_dn_outputs(
            dino_outputs=dino_outputs,
            decoder_projection=self.decoder_projection,
            prediction_head=self.prediction_head,
            multimodal_prototypes=multimodal_prototypes,
        )

        debug_info = {
            "visual_aligned": z_vis.detach(),
            "text_aligned": z_txt.detach(),
            "visual_enhanced": h_vis_txt.detach(),
            "text_enhanced": h_txt_vis.detach(),
            "text_guided_subprototype_visual": z_vis.detach() if prototype_role_subprototypes is not None else None,
            "subprototype_visual_context": (
                subprototype_visual_context.detach() if subprototype_visual_context is not None else None
            ),
            "subprototype_attention": subprototype_attention.detach() if subprototype_attention is not None else None,
            "subprototype_context_gate": (
                subprototype_context_gate.detach() if subprototype_context_gate is not None else None
            ),
            "multimodal_prototypes": multimodal_prototypes.detach(),
            "prototype_fusion_gate": prototype_gate.detach(),
            "class_logits_zhang": class_logits_zhang.detach() if class_logits_zhang is not None else None,
            "class_logits_ours": class_logits_ours.detach(),
            "class_logits_ours_final": class_logits_ours.detach(),
            "object_features": object_features.detach(),
            "dino_decoder_features": decoder_features.detach(),
            "dino_pred_logits": dino_outputs["pred_logits"].detach(),
            "dino_objectness_prior": dino_objectness_prior.detach(),
            "dino_objectness_weight": dino_objectness_weight.detach(),
            "dino_objectness_prior_gate": dino_prior_gate.detach() if dino_prior_gate is not None else None,
            "prototype_query_prior": prototype_query_prior.detach() if prototype_query_prior is not None else None,
            "prototype_query_prior_gate": (
                prototype_query_prior_gate.detach() if prototype_query_prior_gate is not None else None
            ),
            "prototype_topk_weight": prototype_topk_weight.detach() if prototype_topk_weight is not None else None,
            "prototype_topk_roles": (
                prototype_topk_prototypes.detach() if prototype_topk_prototypes is not None else None
            ),
            "prototype_query_selection_weight": (
                prototype_query_selection_weight.detach() if prototype_query_selection_weight is not None else None
            ),
            "prototype_content_query_weight": (
                prototype_content_query_weight.detach() if prototype_content_query_weight is not None else None
            ),
            "prototype_query_guidance_prototypes": (
                prototype_query_guidance_prototypes.detach()
                if prototype_query_guidance_prototypes is not None
                else None
            ),
            "prototype_role_subprototypes": (
                prototype_role_subprototypes.detach() if prototype_role_subprototypes is not None else None
            ),
            "small_object_query_prior": (
                small_object_query_prior.detach() if small_object_query_prior is not None else None
            ),
            "small_object_query_prior_gate": (
                small_object_query_prior_gate.detach() if small_object_query_prior_gate is not None else None
            ),
            "prototype_feature_residual": feature_residual.detach() if feature_residual is not None else None,
            "prototype_feature_residual_gate": feature_residual_gate.detach() if feature_residual_gate is not None else None,
            "prototype_box_residual": box_residual.detach() if box_residual is not None else None,
            "prototype_box_residual_gate": box_residual_gate.detach() if box_residual_gate is not None else None,
            "relational_loss": loss_rel,
            "relational_valid": interaction_debug["relational_valid"],
            **prediction_debug,
        }
        return {
            "class_logits": class_logits,
            "class_logits_zhang": class_logits_zhang if class_logits_zhang is not None else class_logits,
            "class_logits_ours": class_logits_ours,
            "pred_boxes": pred_boxes,
            "aux_outputs": aux_outputs,
            "dn_outputs": dn_outputs,
            "debug_info": debug_info,
        }

    def _forward_dino_with_optional_topk_prior(
        self,
        images: torch.Tensor,
        prototype_topk_prototypes: Optional[torch.Tensor],
        prototype_topk_weight: Optional[torch.Tensor],
        prototype_query_guidance_prototypes: Optional[torch.Tensor],
        prototype_query_selection_weight: Optional[torch.Tensor],
        prototype_content_query_weight: Optional[torch.Tensor],
        targets: Optional[list[dict]] = None,
    ) -> Dict[str, torch.Tensor]:
        transformer = getattr(self.dino_model, "transformer", None)
        dino_targets = targets if self.use_dino_dn else None
        has_legacy_topk = prototype_topk_prototypes is not None and prototype_topk_weight is not None
        has_deep_guidance = (
            prototype_query_guidance_prototypes is not None
            and prototype_query_selection_weight is not None
            and prototype_content_query_weight is not None
        )
        if transformer is None or (not has_legacy_topk and not has_deep_guidance):
            return self.dino_model(images, targets=dino_targets)

        previous_prototypes = getattr(transformer, "prototype_topk_prototypes", None)
        previous_weight = getattr(transformer, "prototype_topk_weight", None)
        previous_query_selection_prototypes = getattr(transformer, "prototype_query_selection_prototypes", None)
        previous_query_selection_weight = getattr(transformer, "prototype_query_selection_weight", None)
        previous_content_query_prototypes = getattr(transformer, "prototype_content_query_prototypes", None)
        previous_content_query_weight = getattr(transformer, "prototype_content_query_weight", None)
        transformer.prototype_topk_prototypes = prototype_topk_prototypes
        transformer.prototype_topk_weight = prototype_topk_weight
        transformer.prototype_query_selection_prototypes = prototype_query_guidance_prototypes
        transformer.prototype_query_selection_weight = prototype_query_selection_weight
        transformer.prototype_content_query_prototypes = prototype_query_guidance_prototypes
        transformer.prototype_content_query_weight = prototype_content_query_weight
        try:
            return self.dino_model(images, targets=dino_targets)
        finally:
            transformer.prototype_topk_prototypes = previous_prototypes
            transformer.prototype_topk_weight = previous_weight
            transformer.prototype_query_selection_prototypes = previous_query_selection_prototypes
            transformer.prototype_query_selection_weight = previous_query_selection_weight
            transformer.prototype_content_query_prototypes = previous_content_query_prototypes
            transformer.prototype_content_query_weight = previous_content_query_weight


def build_official_dino(repo: Path, config_path: Path, num_queries: int, num_classes: int, use_dino_dn: bool = False):
    dino_models_dir = repo / "models"
    package_name = "_cme_external_dino_models"
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    ensure_alias_package(package_name, dino_models_dir)

    try:
        from util.slconfig import SLConfig
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Failed to import DINO config utilities. Install DINO requirements, "
            "especially addict and yapf, then retry."
        ) from exc

    try:
        build_dino = import_alias_submodule(package_name, "dino").build_dino
    except Exception as exc:
        raise RuntimeError(
            "Failed to import official DINO model. If the error mentions "
            "MultiScaleDeformableAttention, compile DINO ops with:\n"
            "  cd DINO-main/models/dino/ops && bash make.sh"
        ) from exc

    cfg = SLConfig.fromfile(str(config_path))
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.num_queries = num_queries
    cfg.num_classes = num_classes
    cfg.dn_labelbook_size = num_classes
    cfg.use_dn = bool(use_dino_dn)
    cfg.dn_number = int(getattr(cfg, "dn_number", 100)) if use_dino_dn else 0
    model, _, _ = build_dino(cfg)
    return model, int(cfg.hidden_dim)


def compute_dino_objectness_prior(pred_logits: torch.Tensor) -> torch.Tensor:
    """Return a conservative query-level foreground prior as logits [B, Q, 1]."""
    probabilities = pred_logits.sigmoid()
    objectness = probabilities.amax(dim=-1, keepdim=True).clamp(1e-4, 1.0 - 1e-4)
    return torch.logit(objectness)


def compute_prototype_query_prior(
    object_features: torch.Tensor,
    multimodal_prototypes: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    query_class_scores = cosine_logits(object_features, multimodal_prototypes, temperature=temperature)
    query_prior = query_class_scores.amax(dim=-1, keepdim=True)
    return query_prior.clamp(-5.0, 5.0)


def add_foreground_prior(class_logits: torch.Tensor, prior: torch.Tensor, has_background_class: bool) -> torch.Tensor:
    if has_background_class:
        foreground_logits = class_logits[..., :-1] + prior
        return torch.cat([foreground_logits, class_logits[..., -1:]], dim=-1)
    return class_logits + prior


def build_prototype_aux_outputs(
    dino_outputs: dict,
    decoder_projection: nn.Module,
    prediction_head: DualPrototypePredictionHead,
    multimodal_prototypes: torch.Tensor,
) -> list[dict]:
    aux_decoder_features = dino_outputs.get("aux_decoder_features")
    dino_aux_outputs = dino_outputs.get("aux_outputs") or []
    if aux_decoder_features is None or not dino_aux_outputs:
        return []
    aux_outputs = []
    for layer_idx, aux_features in enumerate(aux_decoder_features):
        object_features = decoder_projection(aux_features)
        class_logits, _, _ = prediction_head(object_features, multimodal_prototypes)
        if layer_idx < len(dino_aux_outputs):
            pred_boxes = dino_aux_outputs[layer_idx]["pred_boxes"]
        else:
            pred_boxes = dino_outputs["pred_boxes"]
        aux_outputs.append({"class_logits": class_logits, "pred_boxes": pred_boxes})
    return aux_outputs


def build_prototype_dn_outputs(
    dino_outputs: dict,
    decoder_projection: nn.Module,
    prediction_head: DualPrototypePredictionHead,
    multimodal_prototypes: torch.Tensor,
) -> Optional[dict]:
    dn_decoder_features = dino_outputs.get("dn_decoder_features")
    dn_meta = dino_outputs.get("dn_meta")
    if dn_decoder_features is None or not dn_meta:
        return None
    dn_known = dn_meta.get("output_known_lbs_bboxes")
    if not dn_known:
        return None
    object_features = decoder_projection(dn_decoder_features)
    class_logits, _, _ = prediction_head(object_features, multimodal_prototypes)
    return {
        "class_logits": class_logits,
        "pred_boxes": dn_known["pred_boxes"],
        "dn_meta": dn_meta,
    }


def freeze_dino_except_decoder_tail(model: nn.Module, train_decoder_layers: int) -> None:
    for param in model.parameters():
        param.requires_grad = False
    decoder_layers = getattr(getattr(model, "transformer", None), "decoder", None)
    layers = getattr(decoder_layers, "layers", None)
    if layers is not None and train_decoder_layers > 0:
        for layer in list(layers)[-train_decoder_layers:]:
            for param in layer.parameters():
                param.requires_grad = True
    trainable_keywords = (
        "bbox_embed",
        "enc_bbox_embed",
        "input_proj",
    )
    for name, param in model.named_parameters():
        if any(keyword in name for keyword in trainable_keywords):
            param.requires_grad = True


def align_visual_role_subprototypes(
    visual_role_subprototypes: torch.Tensor,
    prototype_interaction: PrototypeInteractionModule,
) -> torch.Tensor:
    """Project visual role subprototypes to the detector prototype space."""
    if visual_role_subprototypes.dim() != 3:
        raise ValueError("visual_role_subprototypes must be [N, R, D]")
    num_classes, num_roles, visual_dim = visual_role_subprototypes.shape
    flat_roles = visual_role_subprototypes.reshape(num_classes * num_roles, visual_dim)
    aligned_roles = prototype_interaction.alignment.aligner.visual_proj(flat_roles.float())
    return aligned_roles.reshape(num_classes, num_roles, -1)


def text_guided_subprototype_alignment(
    visual_role_subprototypes: torch.Tensor,
    text_prototypes: torch.Tensor,
    prototype_interaction: PrototypeInteractionModule,
    temperature: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, object]]:
    """Build class visual prototypes by attending from text prototypes to visual subprototypes."""
    if visual_role_subprototypes.dim() != 3:
        raise ValueError("visual_role_subprototypes must be [N, M, Dv]")
    if text_prototypes.dim() != 2:
        raise ValueError("text_prototypes must be [N, Dt]")
    if visual_role_subprototypes.shape[0] != text_prototypes.shape[0]:
        raise ValueError("visual subprototypes and text prototypes must share class dimension")

    text_aligned = prototype_interaction.alignment.aligner.text_proj(
        prototype_interaction.alignment.aligner.text_norm(text_prototypes.float())
    )
    flat_visual = visual_role_subprototypes.reshape(-1, visual_role_subprototypes.shape[-1])
    visual_aligned = prototype_interaction.alignment.aligner.visual_proj(flat_visual.float())
    visual_aligned = visual_aligned.reshape(
        visual_role_subprototypes.shape[0],
        visual_role_subprototypes.shape[1],
        -1,
    )
    if prototype_interaction.alignment.aligner.normalize:
        text_aligned = F.normalize(text_aligned, dim=-1)
        visual_aligned = F.normalize(visual_aligned, dim=-1)

    visual_context, subprototype_attention = text_guided_visual_subprototype_context(
        text_prototypes=text_aligned,
        visual_subprototypes=visual_aligned,
        temperature=temperature,
    )
    loss_rel, relation_debug = prototype_interaction.alignment.relational_loss(visual_context, text_aligned)
    alignment_debug = {
        "visual_aligned": visual_context.detach(),
        "text_aligned": text_aligned.detach(),
        "visual_subprototypes_aligned": visual_aligned.detach(),
        "subprototype_attention": subprototype_attention.detach(),
        "relational_loss": loss_rel.detach(),
        "relational_valid": relation_debug["valid"],
        "visual_distance_matrix": relation_debug["visual_distance_matrix"],
        "text_distance_matrix": relation_debug["text_distance_matrix"],
    }
    if "visual_distance_normalized" in relation_debug:
        alignment_debug["visual_distance_normalized"] = relation_debug["visual_distance_normalized"]
    if "text_distance_normalized" in relation_debug:
        alignment_debug["text_distance_normalized"] = relation_debug["text_distance_normalized"]
    return visual_context, text_aligned, visual_aligned, subprototype_attention, loss_rel, alignment_debug


def zhang_text_guided_subprototype_alignment(
    visual_role_subprototypes: torch.Tensor,
    text_prototypes: torch.Tensor,
    prototype_interaction: PrototypeInteractionModule,
    text_guided_attention: TextGuidedSubprototypeCrossAttention,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, object]]:
    """Zhang-style fusion pre-step: text query attends to same-class visual subprototypes."""
    if visual_role_subprototypes.dim() != 3:
        raise ValueError("visual_role_subprototypes must be [N, M, Dv]")
    if text_prototypes.dim() != 2:
        raise ValueError("text_prototypes must be [N, Dt]")
    if visual_role_subprototypes.shape[0] != text_prototypes.shape[0]:
        raise ValueError("visual subprototypes and text prototypes must share class dimension")

    text_aligned = prototype_interaction.alignment.aligner.text_proj(
        prototype_interaction.alignment.aligner.text_norm(text_prototypes.float())
    )
    flat_visual = visual_role_subprototypes.reshape(-1, visual_role_subprototypes.shape[-1])
    visual_aligned = prototype_interaction.alignment.aligner.visual_proj(flat_visual.float())
    visual_aligned = visual_aligned.reshape(
        visual_role_subprototypes.shape[0],
        visual_role_subprototypes.shape[1],
        -1,
    )
    if prototype_interaction.alignment.aligner.normalize:
        text_aligned = F.normalize(text_aligned, dim=-1)
        visual_aligned = F.normalize(visual_aligned, dim=-1)

    visual_context, text_enhanced, subprototype_attention, cross_attention_debug = text_guided_attention(
        text_proto=text_aligned,
        visual_subprototypes=visual_aligned,
    )
    visual_context = F.normalize(visual_context, dim=-1)
    text_enhanced = F.normalize(text_enhanced, dim=-1)
    loss_rel, relation_debug = prototype_interaction.alignment.relational_loss(visual_context, text_enhanced)
    alignment_debug = {
        "visual_aligned": visual_context.detach(),
        "text_aligned": text_aligned.detach(),
        "text_enhanced": text_enhanced.detach(),
        "visual_subprototypes_aligned": visual_aligned.detach(),
        "subprototype_attention": subprototype_attention.detach(),
        "cross_attention": cross_attention_debug,
        "relational_loss": loss_rel.detach(),
        "relational_valid": relation_debug["valid"],
        "visual_distance_matrix": relation_debug["visual_distance_matrix"],
        "text_distance_matrix": relation_debug["text_distance_matrix"],
    }
    if "visual_distance_normalized" in relation_debug:
        alignment_debug["visual_distance_normalized"] = relation_debug["visual_distance_normalized"]
    if "text_distance_normalized" in relation_debug:
        alignment_debug["text_distance_normalized"] = relation_debug["text_distance_normalized"]
    return visual_context, text_enhanced, visual_aligned, subprototype_attention, loss_rel, alignment_debug


def text_guided_visual_subprototype_context(
    text_prototypes: torch.Tensor,
    visual_subprototypes: torch.Tensor,
    temperature: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select class-specific visual details from multiple subprototypes."""
    if text_prototypes.dim() != 2:
        raise ValueError("text_prototypes must be [N, D]")
    if visual_subprototypes.dim() != 3:
        raise ValueError("visual_subprototypes must be [N, M, D]")
    if text_prototypes.shape[0] != visual_subprototypes.shape[0]:
        raise ValueError("text and visual subprototypes must share class dimension")
    if text_prototypes.shape[-1] != visual_subprototypes.shape[-1]:
        raise ValueError("text and visual subprototypes must share feature dimension")
    text = F.normalize(text_prototypes, dim=-1)
    visual = F.normalize(visual_subprototypes, dim=-1)
    scores = torch.einsum("nd,nmd->nm", text, visual) / temperature
    attention = scores.softmax(dim=-1)
    context = torch.einsum("nm,nmd->nd", attention, visual)
    return F.normalize(context, dim=-1), attention


def project_small_local_roles_for_topk(
    visual_role_subprototypes: torch.Tensor,
    projection: nn.Module,
) -> torch.Tensor:
    if visual_role_subprototypes.dim() != 3:
        raise ValueError("visual_role_subprototypes must be [N, R, D]")
    selected_roles = visual_role_subprototypes
    num_classes, num_roles, visual_dim = selected_roles.shape
    flat_roles = selected_roles.reshape(num_classes * num_roles, visual_dim)
    projected = projection(flat_roles.float())
    return projected.reshape(num_classes, num_roles, -1)


def compute_small_object_prototype_query_prior(
    object_features: torch.Tensor,
    role_subprototypes: torch.Tensor,
    dino_objectness_weight: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    """Return a conservative query prior from small/local role prototypes."""
    if object_features.dim() != 3:
        raise ValueError("object_features must be [B, Q, D]")
    if role_subprototypes.dim() != 3:
        raise ValueError("role_subprototypes must be [N, R, D]")
    if role_subprototypes.shape[-1] != object_features.shape[-1]:
        raise ValueError("role subprototype dim must match object feature dim")
    if dino_objectness_weight.shape[:2] != object_features.shape[:2] or dino_objectness_weight.shape[-1] != 1:
        raise ValueError("dino_objectness_weight must be [B, Q, 1]")

    flat_roles = role_subprototypes.reshape(-1, role_subprototypes.shape[-1])
    query_role_scores = cosine_logits(object_features, flat_roles, temperature=temperature)
    query_prior = query_role_scores.amax(dim=-1, keepdim=True).clamp(-2.0, 2.0)
    return query_prior * dino_objectness_weight


def apply_box_residual(boxes: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    boxes_logit = torch.logit(boxes.clamp(1e-4, 1.0 - 1e-4))
    return torch.sigmoid(boxes_logit + residual)


def bound_feature_residual(residual: torch.Tensor, scale: float = 0.05) -> torch.Tensor:
    return scale * torch.tanh(residual)


def ensure_alias_package(package_name: str, package_dir: Path) -> None:
    existing = sys.modules.get(package_name)
    if existing is not None:
        return
    init_file = package_dir / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        package_name,
        init_file,
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create import spec for DINO package at {package_dir}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = module
    spec.loader.exec_module(module)


def import_alias_submodule(package_name: str, submodule: str):
    module_name = f"{package_name}.{submodule}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.find_spec(module_name)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot find DINO submodule {module_name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


VISUAL_TRANSFER_SKIP_KEYWORDS = (
    "class_embed",
    "bbox_embed",
    "label_enc",
    "refpoint_embed",
    "query_embed",
    "tgt_embed",
    "enc_out_class_embed",
    "enc_out_bbox_embed",
)


def load_dino_checkpoint(model: nn.Module, checkpoint_path: Path, load_mode: str = "full") -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"DINO checkpoint not found: {checkpoint_path}")
    if load_mode not in {"full", "visual"}:
        raise ValueError("load_mode must be 'full' or 'visual'")
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model", checkpoint)
    model_state = model.state_dict()
    loadable_state = {}
    skipped = []
    for key, value in state_dict.items():
        if load_mode == "visual" and should_skip_for_visual_transfer(key):
            skipped.append((key, "visual_transfer_skip", tuple(value.shape) if hasattr(value, "shape") else None, None))
            continue
        if key not in model_state:
            skipped.append((key, "missing_in_model", tuple(value.shape) if hasattr(value, "shape") else None, None))
            continue
        if hasattr(value, "shape") and tuple(value.shape) != tuple(model_state[key].shape):
            skipped.append((key, "shape_mismatch", tuple(value.shape), tuple(model_state[key].shape)))
            continue
        loadable_state[key] = value

    incompatible = model.load_state_dict(loadable_state, strict=False)
    missing = len(incompatible.missing_keys)
    unexpected = len(incompatible.unexpected_keys)
    print(
        f"Loaded DINO checkpoint from {checkpoint_path} "
        f"(load_mode={load_mode}, missing_keys={missing}, unexpected_keys={unexpected}, skipped_keys={len(skipped)})"
    )
    if skipped:
        preview = ", ".join(
            f"{name}:{reason}:{src}->{dst}" for name, reason, src, dst in skipped[:10]
        )
        print(f"Skipped incompatible DINO checkpoint keys: {preview}")


def should_skip_for_visual_transfer(key: str) -> bool:
    return any(keyword in key for keyword in VISUAL_TRANSFER_SKIP_KEYWORDS)
