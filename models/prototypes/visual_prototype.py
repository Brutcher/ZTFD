from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align

from models.backbones import DINOv2Backbone
from models.prototypes.visual_zentropy import ZEntropyPurifier

PROTOTYPE_METHODS = {"zhang", "zentropy", "roi_no_zentropy", "zentropy_residual", "masked_zentropy"}
ZENTROPY_RESIDUAL_ALPHA = 0.3


class SupportRoIExtractor(nn.Module):
    """Crop support object regions from dense feature maps."""

    def __init__(self, output_size: int = 7, sampling_ratio: int = 2) -> None:
        super().__init__()
        self.output_size = output_size
        self.sampling_ratio = sampling_ratio

    def forward(
        self,
        feature_map: torch.Tensor,
        boxes: torch.Tensor,
        image_size: Tuple[int, int],
    ) -> torch.Tensor:
        if feature_map.dim() != 4:
            raise ValueError("feature_map must be [B, C, h, w]")
        if boxes.dim() != 2 or boxes.shape[1] != 4:
            raise ValueError("boxes must be [B, 4]")
        if boxes.shape[0] != feature_map.shape[0]:
            raise ValueError("first version expects one support box per image")

        image_h, image_w = image_size
        feature_h, feature_w = feature_map.shape[-2:]
        spatial_scale = feature_w / float(image_w)
        if abs(spatial_scale - feature_h / float(image_h)) > 1e-6:
            raise ValueError("non-uniform image-to-feature scale is not supported yet")

        batch_indices = torch.arange(boxes.shape[0], device=boxes.device, dtype=boxes.dtype)[:, None]
        rois = torch.cat([batch_indices, boxes], dim=1)
        return roi_align(
            feature_map,
            rois,
            output_size=(self.output_size, self.output_size),
            spatial_scale=spatial_scale,
            sampling_ratio=self.sampling_ratio,
            aligned=True,
        )


class VisualPrototypeBuilder(nn.Module):
    """Aggregate purified support RoI features into class prototypes."""

    def __init__(
        self,
        normalize: bool = True,
        use_role_subprototypes: bool = True,
        num_subprototypes: int = 10,
        subprototype_epochs: int = 10,
        subprototype_momentum: float = 0.5,
        subprototype_temperature: float = 0.1,
        sinkhorn_iters: int = 3,
    ) -> None:
        super().__init__()
        if num_subprototypes <= 0:
            raise ValueError("num_subprototypes must be positive")
        if subprototype_epochs <= 0:
            raise ValueError("subprototype_epochs must be positive")
        if not 0.0 < subprototype_momentum <= 1.0:
            raise ValueError("subprototype_momentum must be in (0, 1]")
        if subprototype_temperature <= 0.0:
            raise ValueError("subprototype_temperature must be positive")
        if sinkhorn_iters <= 0:
            raise ValueError("sinkhorn_iters must be positive")
        self.normalize = normalize
        self.use_role_subprototypes = use_role_subprototypes
        self.num_subprototypes = num_subprototypes
        self.subprototype_epochs = subprototype_epochs
        self.subprototype_momentum = subprototype_momentum
        self.subprototype_temperature = subprototype_temperature
        self.sinkhorn_iters = sinkhorn_iters

    def forward(
        self,
        purified_features: torch.Tensor,
        labels: torch.Tensor,
        boxes: Optional[torch.Tensor] = None,
        image_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if purified_features.dim() != 4:
            raise ValueError("purified_features must be [B, C, H, W]")
        if labels.dim() != 1 or labels.numel() != purified_features.shape[0]:
            raise ValueError("labels must be [B] and match purified_features batch size")

        instance_vectors, quality = build_instance_vectors(purified_features, boxes=boxes, image_size=image_size)
        return self.build_from_instances(instance_vectors, labels, quality)

    def build_from_instances(
        self,
        instance_vectors: torch.Tensor,
        labels: torch.Tensor,
        quality: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if instance_vectors.dim() != 2:
            raise ValueError("instance_vectors must be [B, C]")
        if labels.dim() != 1 or labels.numel() != instance_vectors.shape[0]:
            raise ValueError("labels must be [B] and match instance_vectors batch size")

        class_ids = torch.unique(labels, sorted=True)
        prototypes = []
        subprototype_rows = []
        role_weight_rows = []

        for class_id in class_ids:
            mask = labels == class_id
            vectors = instance_vectors[mask]
            if self.use_role_subprototypes:
                subprototypes, role_weights = build_sinkhorn_subprototypes(
                    vectors,
                    num_subprototypes=self.num_subprototypes,
                    epochs=self.subprototype_epochs,
                    momentum=self.subprototype_momentum,
                    temperature=self.subprototype_temperature,
                    sinkhorn_iters=self.sinkhorn_iters,
                )
                prototype = (role_weights[:, None] * subprototypes).sum(dim=0)
                subprototype_rows.append(subprototypes)
                role_weight_rows.append(role_weights)
            else:
                prototype = vectors.mean(dim=0)
                subprototype_rows.append(prototype.unsqueeze(0).expand(self.num_subprototypes, -1))
                fallback_weights = vectors.new_zeros(self.num_subprototypes)
                fallback_weights[0] = 1.0
                role_weight_rows.append(fallback_weights)
            if self.normalize:
                prototype = F.normalize(prototype, dim=0)
            prototypes.append(prototype)

        debug = {
            "instance_vectors": instance_vectors.detach(),
            "role_subprototypes": torch.stack(subprototype_rows, dim=0).detach(),
            "role_weights": torch.stack(role_weight_rows, dim=0).detach(),
            "subprototype_type": "sinkhorn_multicenter" if self.use_role_subprototypes else "class_mean",
            "num_subprototypes": torch.tensor(self.num_subprototypes),
        }
        if quality is not None:
            debug.update({f"quality_{key}": value.detach() for key, value in quality.items()})
        return torch.stack(prototypes, dim=0), class_ids, debug


class VisualPrototypeModule(nn.Module):
    """End-to-end support-set visual prototype purification module."""

    def __init__(
        self,
        backbone: Optional[nn.Module] = None,
        weights_path: str = "weights/dinov2_vitb14.pth",
        dinov2_repo_dir: Optional[str] = None,
        roi_size: int = 7,
        feature_dim: int = 768,
        num_subprototypes: int = 10,
        subprototype_epochs: int = 10,
        subprototype_momentum: float = 0.5,
        subprototype_temperature: float = 0.1,
        sinkhorn_iters: int = 3,
        prototype_method: str = "zentropy",
        zentropy_entropy_strength: float = 2.0,
        zentropy_stability_temperature: float = 1.0,
        zentropy_background_quantile: float = 0.30,
        zentropy_core_quantile: float = 0.70,
        zentropy_spatial_weight: float = 0.45,
        zentropy_semantic_weight: float = 0.25,
        zentropy_instance_weight: float = 0.30,
        zentropy_redundancy_strength: float = 0.25,
        masked_zentropy_alpha: Optional[float] = None,
        return_debug: bool = True,
    ) -> None:
        super().__init__()
        if prototype_method not in PROTOTYPE_METHODS:
            raise ValueError(f"prototype_method must be one of {sorted(PROTOTYPE_METHODS)}")
        self.feature_dim = feature_dim
        self.return_debug = return_debug
        self.prototype_method = prototype_method
        self.masked_zentropy_alpha = masked_zentropy_alpha
        self.backbone = backbone or DINOv2Backbone(
            weights_path=weights_path,
            repo_dir=dinov2_repo_dir,
            feature_dim=feature_dim,
        )
        self.roi_extractor = SupportRoIExtractor(output_size=roi_size)
        self.purifier = ZEntropyPurifier(
            entropy_strength=zentropy_entropy_strength,
            stability_temperature=zentropy_stability_temperature,
            background_quantile=zentropy_background_quantile,
            core_quantile=zentropy_core_quantile,
            spatial_weight=zentropy_spatial_weight,
            semantic_weight=zentropy_semantic_weight,
            instance_weight=zentropy_instance_weight,
            redundancy_strength=zentropy_redundancy_strength,
        )
        self.prototype_builder = VisualPrototypeBuilder(
            num_subprototypes=num_subprototypes,
            subprototype_epochs=subprototype_epochs,
            subprototype_momentum=subprototype_momentum,
            subprototype_temperature=subprototype_temperature,
            sinkhorn_iters=sinkhorn_iters,
        )

    def forward(
        self,
        images: torch.Tensor,
        boxes: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if images.dim() != 4:
            raise ValueError("images must be [B, 3, H, W]")
        if labels.dtype != torch.long:
            labels = labels.long()
        boxes = boxes.to(device=images.device, dtype=images.dtype)
        labels = labels.to(device=images.device)

        instance_vectors, quality, debug_info = self.extract_instance_vectors(images, boxes, labels)
        prototypes, class_ids, builder_debug = self.prototype_builder.build_from_instances(
            instance_vectors,
            labels,
            quality,
        )
        if self.return_debug:
            debug_info.update(builder_debug)
        else:
            debug_info = {}

        return prototypes, class_ids, debug_info

    def extract_instance_vectors(
        self,
        images: torch.Tensor,
        boxes: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        if self.prototype_method in {"zentropy", "zentropy_residual"}:
            purified_features, debug_info = self.extract_purified_features(images, boxes, labels)
            instance_vectors, quality = build_instance_vectors(
                purified_features,
                boxes=boxes,
                image_size=images.shape[-2:],
            )
            if self.return_debug:
                debug_info["prototype_method"] = self.prototype_method
            return instance_vectors, quality, debug_info

        if self.prototype_method == "roi_no_zentropy":
            roi_features, roi_attention, backbone_debug = self.extract_roi_features(images, boxes)
            instance_vectors, quality = build_instance_vectors(
                roi_features,
                boxes=boxes,
                image_size=images.shape[-2:],
            )
            debug_info = {}
            if self.return_debug:
                debug_info = {
                    **backbone_debug,
                    "prototype_method": self.prototype_method,
                    "roi_features": roi_features.detach(),
                    "roi_attention": roi_attention.detach() if roi_attention is not None else None,
                }
            return instance_vectors, quality, debug_info

        backbone_output = self.backbone(images)
        if isinstance(backbone_output, dict):
            feature_map = backbone_output["feature_map"]
            attention_map = backbone_output.get("attention_map")
            global_feature = backbone_output.get("global_feature")
        else:
            feature_map = backbone_output
            attention_map = None
            global_feature = None

        if feature_map.shape[1] != self.feature_dim:
            raise RuntimeError(f"Expected feature dim {self.feature_dim}, got {feature_map.shape[1]}")
        if self.prototype_method == "masked_zentropy":
            if attention_map is None:
                attention_map = torch.ones(
                    feature_map.shape[0],
                    1,
                    feature_map.shape[2],
                    feature_map.shape[3],
                    device=feature_map.device,
                    dtype=feature_map.dtype,
                )
            instance_vectors, quality, method_debug = build_masked_zentropy_instance_vectors(
                feature_map=feature_map,
                attention_map=attention_map,
                boxes=boxes,
                labels=labels,
                image_size=images.shape[-2:],
                purifier=self.purifier,
                alpha=self.masked_zentropy_alpha,
            )
        else:
            instance_vectors, quality = build_masked_patch_instance_vectors(
                feature_map=feature_map,
                boxes=boxes,
                image_size=images.shape[-2:],
            )
            method_debug = {}
        debug_info = {}
        if self.return_debug:
            debug_info = {
                "prototype_method": self.prototype_method,
                "feature_map": feature_map.detach(),
                "global_feature": global_feature.detach() if global_feature is not None else None,
                "attention_map": attention_map.detach() if attention_map is not None else None,
                "instance_vectors": instance_vectors.detach(),
                **method_debug,
            }
        return instance_vectors, quality, debug_info

    def extract_roi_features(
        self,
        images: torch.Tensor,
        boxes: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        backbone_output = self.backbone(images)
        if isinstance(backbone_output, dict):
            feature_map = backbone_output["feature_map"]
            attention_map = backbone_output.get("attention_map")
            global_feature = backbone_output.get("global_feature")
        else:
            feature_map = backbone_output
            attention_map = None
            global_feature = None

        if feature_map.shape[1] != self.feature_dim:
            raise RuntimeError(f"Expected feature dim {self.feature_dim}, got {feature_map.shape[1]}")
        if attention_map is None:
            attention_map = torch.ones(
                feature_map.shape[0],
                1,
                feature_map.shape[2],
                feature_map.shape[3],
                device=feature_map.device,
                dtype=feature_map.dtype,
            )

        roi_features = self.roi_extractor(feature_map, boxes, image_size=images.shape[-2:])
        roi_attention = self.roi_extractor(attention_map, boxes, image_size=images.shape[-2:])
        debug = {
            "feature_map": feature_map.detach(),
            "global_feature": global_feature.detach() if global_feature is not None else None,
            "attention_map": attention_map.detach(),
        }
        return roi_features, roi_attention, debug

    def extract_purified_features(
        self,
        images: torch.Tensor,
        boxes: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        roi_features, roi_attention, backbone_debug = self.extract_roi_features(images, boxes)
        residual_alpha = ZENTROPY_RESIDUAL_ALPHA if self.prototype_method == "zentropy_residual" else None
        purified_features, channel_weights, zentropy_debug = self.purifier(
            roi_features,
            roi_attention,
            labels,
            residual_alpha=residual_alpha,
        )
        debug_info = {}
        if self.return_debug:
            debug_info = {
                **backbone_debug,
                "roi_features": roi_features.detach(),
                "roi_attention": roi_attention.detach(),
                "purified_features": purified_features.detach(),
                "channel_weights": channel_weights.detach(),
                **zentropy_debug,
            }
        return purified_features, debug_info


def build_instance_vectors(
    purified_features: torch.Tensor,
    boxes: Optional[torch.Tensor] = None,
    image_size: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    instance_vectors = purified_features.mean(dim=(2, 3))
    spatial_energy = purified_features.square().mean(dim=1)
    flat_energy = spatial_energy.flatten(1)
    concentration = flat_energy.max(dim=1).values / flat_energy.sum(dim=1).clamp_min(1e-6)
    detail = purified_features.std(dim=(2, 3)).mean(dim=1)
    if boxes is not None and image_size is not None:
        image_h, image_w = image_size
        widths = (boxes[:, 2] - boxes[:, 0]).clamp_min(0.0)
        heights = (boxes[:, 3] - boxes[:, 1]).clamp_min(0.0)
        area_ratio = (widths * heights) / max(float(image_h * image_w), 1.0)
    else:
        area_ratio = purified_features.new_ones(purified_features.shape[0])
    return instance_vectors, {
        "area_ratio": area_ratio,
        "concentration": concentration,
        "detail": detail,
    }


def build_masked_patch_instance_vectors(
    feature_map: torch.Tensor,
    boxes: torch.Tensor,
    image_size: Tuple[int, int],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Zhang-style masked average pooling over DINOv2 patch tokens inside each box."""
    masks = build_patch_box_masks(feature_map, boxes, image_size)
    mask_weights = masks.to(feature_map.dtype).unsqueeze(1)
    vectors = (feature_map * mask_weights).sum(dim=(2, 3)) / mask_weights.sum(dim=(2, 3)).clamp_min(1.0)
    quality = build_masked_patch_quality(feature_map, masks, boxes, image_size)
    return vectors, quality


def build_patch_box_masks(
    feature_map: torch.Tensor,
    boxes: torch.Tensor,
    image_size: Tuple[int, int],
) -> torch.Tensor:
    if feature_map.dim() != 4:
        raise ValueError("feature_map must be [B, C, H, W]")
    if boxes.dim() != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes must be [B, 4]")
    if boxes.shape[0] != feature_map.shape[0]:
        raise ValueError("boxes must match feature_map batch size")

    batch_size, _, feature_h, feature_w = feature_map.shape
    image_h, image_w = image_size
    device = feature_map.device
    dtype = feature_map.dtype
    y_centers = (torch.arange(feature_h, device=device, dtype=dtype) + 0.5) * (float(image_h) / feature_h)
    x_centers = (torch.arange(feature_w, device=device, dtype=dtype) + 0.5) * (float(image_w) / feature_w)
    yy, xx = torch.meshgrid(y_centers, x_centers, indexing="ij")
    yy = yy.unsqueeze(0)
    xx = xx.unsqueeze(0)

    x1 = boxes[:, 0].view(batch_size, 1, 1)
    y1 = boxes[:, 1].view(batch_size, 1, 1)
    x2 = boxes[:, 2].view(batch_size, 1, 1)
    y2 = boxes[:, 3].view(batch_size, 1, 1)
    masks = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)

    empty_masks = masks.flatten(1).sum(dim=1) == 0
    if empty_masks.any():
        x1_idx = (boxes[:, 0] / float(image_w) * feature_w).floor().long().clamp(0, feature_w - 1)
        y1_idx = (boxes[:, 1] / float(image_h) * feature_h).floor().long().clamp(0, feature_h - 1)
        x2_idx = ((boxes[:, 2] / float(image_w) * feature_w).ceil().long() - 1).clamp(0, feature_w - 1)
        y2_idx = ((boxes[:, 3] / float(image_h) * feature_h).ceil().long() - 1).clamp(0, feature_h - 1)
        for idx in torch.nonzero(empty_masks, as_tuple=False).flatten().tolist():
            masks[idx, y1_idx[idx] : y2_idx[idx] + 1, x1_idx[idx] : x2_idx[idx] + 1] = True

    return masks


def build_masked_patch_quality(
    feature_map: torch.Tensor,
    masks: torch.Tensor,
    boxes: torch.Tensor,
    image_size: Tuple[int, int],
) -> Dict[str, torch.Tensor]:
    image_h, image_w = image_size
    dtype = feature_map.dtype
    spatial_energy = feature_map.square().mean(dim=1)
    masked_energy = spatial_energy * masks.to(dtype)
    flat_energy = masked_energy.flatten(1)
    concentration = flat_energy.max(dim=1).values / flat_energy.sum(dim=1).clamp_min(1e-6)
    detail = masked_energy.flatten(1).std(dim=1)
    widths = (boxes[:, 2] - boxes[:, 0]).clamp_min(0.0)
    heights = (boxes[:, 3] - boxes[:, 1]).clamp_min(0.0)
    area_ratio = (widths * heights) / max(float(image_h * image_w), 1.0)
    return {
        "area_ratio": area_ratio,
        "concentration": concentration,
        "detail": detail,
    }


def build_masked_zentropy_instance_vectors(
    feature_map: torch.Tensor,
    attention_map: torch.Tensor,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    image_size: Tuple[int, int],
    purifier: ZEntropyPurifier,
    alpha: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Apply Zentropy channel selection on original DINOv2 box patch tokens."""
    if attention_map.dim() != 4 or attention_map.shape[1] != 1:
        raise ValueError("attention_map must be [B, 1, H, W]")
    if attention_map.shape[0] != feature_map.shape[0] or attention_map.shape[-2:] != feature_map.shape[-2:]:
        raise ValueError("attention_map must match feature_map batch and spatial size")

    masks = build_patch_box_masks(feature_map, boxes, image_size)
    patch_features, patch_attention, valid_mask = crop_and_pad_patch_regions(feature_map, attention_map, masks)
    _, channel_weights, zentropy_debug = purifier(
        patch_features,
        patch_attention,
        labels,
        valid_mask=valid_mask,
    )
    if alpha is not None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        effective_channel_weights = 1.0 - alpha + alpha * channel_weights
    else:
        effective_channel_weights = channel_weights
    mask_weights = masks.to(feature_map.dtype).unsqueeze(1)
    weighted_features = feature_map * mask_weights * effective_channel_weights[:, :, None, None]
    vectors = weighted_features.sum(dim=(2, 3)) / mask_weights.sum(dim=(2, 3)).clamp_min(1.0)
    quality = build_masked_patch_quality(feature_map, masks, boxes, image_size)
    debug = {
        "patch_masks": masks.detach(),
        "masked_zentropy_features": patch_features.detach(),
        "masked_zentropy_attention": patch_attention.detach(),
        "masked_zentropy_valid_mask": valid_mask.detach(),
        "channel_weights": channel_weights.detach(),
        "effective_channel_weights": effective_channel_weights.detach(),
        "masked_zentropy_alpha": torch.tensor(
            -1.0 if alpha is None else alpha,
            device=feature_map.device,
            dtype=feature_map.dtype,
        ),
        **zentropy_debug,
    }
    return vectors, quality, debug


def crop_and_pad_patch_regions(
    feature_map: torch.Tensor,
    attention_map: torch.Tensor,
    masks: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, channels, feature_h, feature_w = feature_map.shape
    crop_boxes = []
    max_h = 1
    max_w = 1
    for sample_index in range(batch_size):
        coords = torch.nonzero(masks[sample_index], as_tuple=False)
        if coords.numel() == 0:
            y1 = x1 = y2 = x2 = 0
        else:
            y1 = int(coords[:, 0].min().item())
            x1 = int(coords[:, 1].min().item())
            y2 = int(coords[:, 0].max().item())
            x2 = int(coords[:, 1].max().item())
        crop_boxes.append((y1, x1, y2, x2))
        max_h = max(max_h, y2 - y1 + 1)
        max_w = max(max_w, x2 - x1 + 1)

    cropped_features = feature_map.new_zeros((batch_size, channels, max_h, max_w))
    cropped_attention = attention_map.new_zeros((batch_size, 1, max_h, max_w))
    valid_mask = feature_map.new_zeros((batch_size, 1, max_h, max_w))
    for sample_index, (y1, x1, y2, x2) in enumerate(crop_boxes):
        crop_h = y2 - y1 + 1
        crop_w = x2 - x1 + 1
        cropped_features[sample_index, :, :crop_h, :crop_w] = feature_map[sample_index, :, y1 : y2 + 1, x1 : x2 + 1]
        cropped_attention[sample_index, :, :crop_h, :crop_w] = attention_map[
            sample_index,
            :,
            y1 : y2 + 1,
            x1 : x2 + 1,
        ]
        valid_mask[sample_index, :, :crop_h, :crop_w] = masks[sample_index, y1 : y2 + 1, x1 : x2 + 1].to(
            feature_map.dtype
        )
    return cropped_features, cropped_attention, valid_mask


def build_sinkhorn_subprototypes(
    vectors: torch.Tensor,
    num_subprototypes: int = 10,
    epochs: int = 10,
    momentum: float = 0.5,
    temperature: float = 0.1,
    sinkhorn_iters: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Learn Zhang-style data-driven visual subprototypes with Sinkhorn assignment."""
    if vectors.dim() != 2:
        raise ValueError("vectors must be [N, D]")
    if num_subprototypes <= 0:
        raise ValueError("num_subprototypes must be positive")
    if vectors.shape[0] == 0:
        raise ValueError("cannot build subprototypes from an empty class")
    if vectors.shape[0] == 1:
        prototype = F.normalize(vectors[0], dim=0)
        weights = vectors.new_full((num_subprototypes,), 1.0 / float(num_subprototypes))
        return prototype.unsqueeze(0).expand(num_subprototypes, -1).contiguous(), weights

    normalized_vectors = F.normalize(vectors.float(), dim=-1)
    subprototypes = initialize_diverse_subprototypes(normalized_vectors, num_subprototypes)
    assignment = normalized_vectors.new_full(
        (num_subprototypes, normalized_vectors.shape[0]),
        1.0 / float(num_subprototypes * normalized_vectors.shape[0]),
    )

    for _ in range(epochs):
        similarities = subprototypes @ normalized_vectors.t()
        assignment = sinkhorn_soft_assignment(
            similarities,
            temperature=temperature,
            num_iters=sinkhorn_iters,
        )
        updated = assignment @ normalized_vectors
        updated = updated / assignment.sum(dim=1, keepdim=True).clamp_min(1e-6)
        subprototypes = F.normalize((1.0 - momentum) * subprototypes + momentum * updated, dim=-1)

    weights = assignment.sum(dim=1)
    weights = weights / weights.sum().clamp_min(1e-6)
    return subprototypes.to(vectors.dtype), weights.to(vectors.dtype)


def initialize_diverse_subprototypes(vectors: torch.Tensor, num_subprototypes: int) -> torch.Tensor:
    """Deterministic farthest-point initialization, with repeats when M exceeds shots."""
    mean_vector = F.normalize(vectors.mean(dim=0), dim=0)
    first = torch.argmax(vectors @ mean_vector).item()
    selected = [first]
    while len(selected) < min(num_subprototypes, vectors.shape[0]):
        selected_vectors = vectors[selected]
        max_similarity = (vectors @ selected_vectors.t()).amax(dim=1)
        max_similarity[selected] = float("inf")
        selected.append(torch.argmin(max_similarity).item())

    if len(selected) < num_subprototypes:
        repeats = []
        cursor = 0
        while len(selected) + len(repeats) < num_subprototypes:
            repeats.append(selected[cursor % len(selected)])
            cursor += 1
        selected = selected + repeats
    return vectors[selected[:num_subprototypes]].clone()


def sinkhorn_soft_assignment(
    similarities: torch.Tensor,
    temperature: float = 0.1,
    num_iters: int = 3,
) -> torch.Tensor:
    """Balanced soft assignment matrix [M, N] with total mass 1."""
    if similarities.dim() != 2:
        raise ValueError("similarities must be [M, N]")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    num_subprototypes, num_instances = similarities.shape
    scores = similarities / temperature
    scores = scores - scores.max()
    assignment = scores.exp().clamp_min(1e-12)
    for _ in range(num_iters):
        assignment = assignment / assignment.sum(dim=1, keepdim=True).clamp_min(1e-12)
        assignment = assignment / float(num_subprototypes)
        assignment = assignment / assignment.sum(dim=0, keepdim=True).clamp_min(1e-12)
        assignment = assignment / float(num_instances)
    return assignment / assignment.sum().clamp_min(1e-12)


def build_role_subprototypes(
    vectors: torch.Tensor,
    quality: Optional[Dict[str, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    return build_sinkhorn_subprototypes(vectors, num_subprototypes=3)


def normalize_scores(scores: torch.Tensor) -> torch.Tensor:
    if scores.numel() <= 1:
        return torch.ones_like(scores)
    min_value = scores.min()
    max_value = scores.max()
    return (scores - min_value) / (max_value - min_value).clamp_min(1e-6)


def weighted_mean(vectors: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    weights = weights.to(vectors.device, vectors.dtype).clamp_min(0.0)
    if float(weights.sum().detach().cpu()) <= 1e-8:
        weights = torch.ones_like(weights)
    prototype = (weights[:, None] * vectors).sum(dim=0) / weights.sum().clamp_min(1e-6)
    return F.normalize(prototype, dim=0)
