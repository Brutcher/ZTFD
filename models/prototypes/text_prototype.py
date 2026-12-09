import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F


TEXT_VIEWS = (
    "shape",
    "parts",
    "texture",
    "surface_detail",
    "function",
    "discriminative",
)

ROLE_TEXT_VIEWS = (
    "whole_object",
    "partial_interior",
    "background_suppression",
)

DETAILED_TEXT_VIEW_PROMPTS = (
    (
        "shape",
        "overall contour and shape",
        (
            "Analyze basic geometry, aspect ratio, symmetry, edge characteristics, "
            "contour complexity, and the first visual impression of the contour. "
            "Describe only visible contour features and do not infer occluded parts."
        ),
    ),
    (
        "parts",
        "visible parts and structural composition",
        (
            "Analyze visible components in a main body - component - sub-component "
            "hierarchy, including component function, spatial layout, connection "
            "method if visible, structural features, and proportional relationships. "
            "List only components visible in the image and mark unclear connections as not visible."
        ),
    ),
    (
        "texture",
        "color, texture, and material",
        (
            "Analyze dominant and secondary colors, color scheme, color consistency, "
            "tactile texture quality, texture orientation and density, special textures, "
            "primary material inference, material evidence, material combinations, "
            "and surface treatment. Use suspected or undetermined when uncertain."
        ),
    ),
    (
        "surface_detail",
        "fine-grained surface and material evidence",
        (
            "Re-check fine-grained color distribution, local discoloration, directional "
            "texture patterns, sparse or dense texture elements, special surface effects, "
            "material confidence, and visual cues supporting material inference."
        ),
    ),
    (
        "function",
        "category, function, and semantic association",
        (
            "Analyze broad category, mid-level subcategory, fine-grained class, core "
            "and auxiliary functions, operation method, interaction target, usage "
            "scenarios, target users, usage frequency, superordinate concept, "
            "subordinate instances if visible, and functional alternatives. "
            "Base inference on visual morphology, not brand identity."
        ),
    ),
    (
        "discriminative",
        "similar-category discriminative cues",
        (
            "Determine the most likely category with visual justification, list easily "
            "confused similar categories, compare visual differences item by item, "
            "and summarize the most distinctive observable identifying features. "
            "Avoid vague expressions and mark uncertain cues as suspected."
        ),
    ),
)

DOMAIN_HINTS = {
    "artaxor": "in an arthropod detection dataset",
    "clipart1k": "in a clipart-style detection dataset",
    "dior": "in an aerial remote-sensing detection dataset",
    "fish": "in an underwater fish detection dataset",
    "deepfish": "in an underwater fish detection dataset",
    "neu-det": "in an industrial surface defect detection dataset",
    "neu_det": "in an industrial surface defect detection dataset",
    "uodd": "in an underwater object detection dataset",
}


@dataclass
class InstanceDescriptions:
    dataset: str
    image_id: object
    annotation_id: object
    category_id: int
    category_name: str
    file_name: str
    descriptions: List[str]


@dataclass(frozen=True)
class CategoryInfo:
    id: int
    name: str
    supercategory: str = ""


class QwenVLDescriptionGenerator:
    """Generate multi-view object descriptions from cropped support instances."""

    def __init__(
        self,
        model_path: str = "Qwen3-VL-4B-Instruct",
        device_map: str = "auto",
        dtype: str = "auto",
        max_new_tokens: int = 220,
    ) -> None:
        self.model_path = model_path
        self.device_map = device_map
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None

    def generate(self, image: Image.Image, category_name: str) -> List[str]:
        model, processor = self._load()
        prompt = build_multiview_prompt(category_name)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output = processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return parse_description_lines(output, category_name)

    def _load(self):
        if self._model is not None and self._processor is not None:
            return self._model, self._processor

        try:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as exc:
            raise ImportError(
                "Qwen3-VL inference requires a recent transformers install. "
                "Install the dependencies in requirements.txt first."
            ) from exc

        dtype = self.dtype
        if dtype == "bfloat16":
            dtype = torch.bfloat16
        elif dtype == "float16":
            dtype = torch.float16

        self._validate_local_checkpoint()
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_path,
            dtype=dtype,
            device_map=self.device_map,
        )
        self._processor = AutoProcessor.from_pretrained(self.model_path)
        self._model.eval()
        return self._model, self._processor

    def _validate_local_checkpoint(self) -> None:
        model_dir = Path(self.model_path)
        if not model_dir.exists() or not model_dir.is_dir():
            return

        index_path = model_dir / "model.safetensors.index.json"
        shard_paths = sorted(model_dir.glob("*.safetensors"))
        if not index_path.exists() or not shard_paths:
            return

        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            expected_total = int(index.get("metadata", {}).get("total_size", 0))
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            expected_total = 0

        actual_total = sum(path.stat().st_size for path in shard_paths)
        lfs_pointers = [path for path in shard_paths if _looks_like_git_lfs_pointer(path)]
        too_small = [path for path in shard_paths if path.stat().st_size < 1024 * 1024]
        if lfs_pointers or too_small or (expected_total and actual_total < expected_total * 0.95):
            expected_gb = expected_total / (1024**3) if expected_total else 0
            actual_gb = actual_total / (1024**3)
            bad_names = ", ".join(path.name for path in (lfs_pointers or too_small)[:4])
            raise RuntimeError(
                "Qwen checkpoint appears incomplete. The local .safetensors files look like "
                "Git LFS pointer files or are far smaller than expected. "
                f"Expected about {expected_gb:.2f} GB, found {actual_gb:.6f} GB. "
                f"Problem files: {bad_names}. Download the full model weights before running Qwen extraction."
            )


class CLIPTextEncoder(nn.Module):
    """Frozen CLIP text encoder wrapper returning normalized sentence features."""

    def __init__(
        self,
        model_name: str = "ViT-B-16",
        pretrained: str = "openai",
        device: Optional[str] = None,
    ) -> None:
        super().__init__()
        try:
            import open_clip
        except ImportError as exc:
            raise ImportError("CLIP text encoding requires open_clip_torch.") from exc

        self.open_clip = open_clip
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
        pretrained = self._resolve_pretrained(pretrained)
        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = model.eval().to(self.device_name)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @property
    def output_dim(self) -> int:
        return int(self.model.text_projection.shape[1])

    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        tokens = self.tokenizer(list(texts)).to(self.device_name)
        with torch.no_grad():
            features = self.model.encode_text(tokens)
        return F.normalize(features.float(), dim=-1)

    def _resolve_pretrained(self, pretrained: str) -> str:
        path = Path(pretrained)
        looks_like_path = path.suffix or "/" in pretrained or "\\" in pretrained
        if not looks_like_path:
            return pretrained
        if not path.exists():
            raise FileNotFoundError(
                "Local CLIP checkpoint not found. Put OpenCLIP weights at "
                f"{path} or pass --clip-pretrained with a valid local checkpoint path."
            )
        if path.is_file() and path.stat().st_size == 0:
            raise RuntimeError(f"Local CLIP checkpoint is empty: {path}")
        return str(path)


class TextPrototypeBuilder(nn.Module):
    """Debias CLIP text features and aggregate them into class prototypes."""

    def __init__(
        self,
        input_dim: int = 512,
        output_dim: int = 512,
        pca_components: int = 0,
        use_global_decentering: bool = True,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.pca_components = pca_components
        self.use_global_decentering = use_global_decentering
        self.normalize = normalize
        if input_dim == output_dim:
            self.projection = nn.Identity()
        else:
            self.projection = nn.Linear(input_dim, output_dim, bias=False)
        self.reset_projection()

    def reset_projection(self) -> None:
        if isinstance(self.projection, nn.Identity):
            return
        nn.init.zeros_(self.projection.weight)
        dim = min(self.input_dim, self.output_dim)
        with torch.no_grad():
            self.projection.weight[:dim, :dim] = torch.eye(dim)

    def forward(
        self,
        text_features: torch.Tensor,
        labels: torch.Tensor,
        global_center: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if text_features.dim() != 2:
            raise ValueError("text_features must be [M, D]")
        if labels.dim() != 1 or labels.numel() != text_features.shape[0]:
            raise ValueError("labels must be [M] and match text_features")

        if self.use_global_decentering:
            if global_center is None:
                global_center = text_features.mean(dim=0, keepdim=True)
            else:
                global_center = global_center.to(text_features.device, text_features.dtype).view(1, -1)
            debiased = text_features - global_center
        else:
            global_center = text_features.new_zeros(1, text_features.shape[-1])
            debiased = text_features
        debiased = self._remove_top_components(debiased, self.pca_components)
        projected = self.projection(debiased)

        class_ids = torch.unique(labels, sorted=True)
        prototypes = []
        for class_id in class_ids:
            prototype = projected[labels == class_id].mean(dim=0)
            if self.normalize:
                prototype = F.normalize(prototype, dim=0)
            prototypes.append(prototype)

        debug = {
            "global_center": global_center.detach(),
            "debiased_features": debiased.detach(),
            "projected_features": projected.detach(),
        }
        return torch.stack(prototypes, dim=0), class_ids, debug

    def _remove_top_components(self, features: torch.Tensor, components: int) -> torch.Tensor:
        if components <= 0 or features.shape[0] <= 1:
            return features
        components = min(components, features.shape[0] - 1, features.shape[1])
        _, _, vh = torch.linalg.svd(features, full_matrices=False)
        basis = vh[:components]
        return features - (features @ basis.T) @ basis


class TextPrototypeModule(nn.Module):
    """Encode cached/generated descriptions and build text prototypes."""

    def __init__(
        self,
        text_encoder: Optional[nn.Module] = None,
        prototype_builder: Optional[TextPrototypeBuilder] = None,
        clip_model_name: str = "ViT-B-16",
        clip_pretrained: str = "openai",
        output_dim: int = 512,
        pca_components: int = 1,
        use_global_decentering: bool = True,
    ) -> None:
        super().__init__()
        self.text_encoder = text_encoder or CLIPTextEncoder(
            model_name=clip_model_name,
            pretrained=clip_pretrained,
        )
        input_dim = getattr(self.text_encoder, "output_dim", 512)
        self.prototype_builder = prototype_builder or TextPrototypeBuilder(
            input_dim=input_dim,
            output_dim=output_dim,
            pca_components=pca_components,
            use_global_decentering=use_global_decentering,
        )

    def forward(self, records: Sequence[InstanceDescriptions]):
        texts = []
        labels = []
        role_texts = []
        role_labels = []
        for record in records:
            for index, description in enumerate(record.descriptions):
                texts.append(description)
                labels.append(record.category_id)
                if index >= len(TEXT_VIEWS):
                    role_texts.append(description)
                    role_labels.append(record.category_id)

        if not texts:
            raise ValueError("No descriptions were provided")

        features = self.text_encoder(texts)
        labels_tensor = torch.tensor(labels, dtype=torch.long, device=features.device)
        self.prototype_builder.to(features.device)
        prototypes, class_ids, debug = self.prototype_builder(features, labels_tensor)
        debug["texts"] = texts
        if role_texts:
            role_features = self.text_encoder(role_texts)
            role_labels_tensor = torch.tensor(role_labels, dtype=torch.long, device=role_features.device)
            role_prototypes, role_class_ids, _ = self.prototype_builder(role_features, role_labels_tensor)
            debug["role_texts"] = role_texts
            debug["role_text_prototypes"] = role_prototypes.detach()
            debug["role_text_class_ids"] = role_class_ids.detach()
        return prototypes, class_ids, debug


def build_multiview_prompt(category_name: str) -> str:
    view_lines = []
    for key, title, instruction in DETAILED_TEXT_VIEW_PROMPTS:
        view_lines.append(f"{key}: {title}. {instruction}")

    return (
        "You are generating visual descriptions for few-shot object detection.\n"
        f"The cropped image contains one target object from class '{category_name}'.\n"
        "Ignore the background and avoid guessing scene context.\n"
        "Return exactly six short English lines, one for each view. "
        "Each line must start with its view key followed by a colon.\n"
        + "\n".join(view_lines)
        + "\n"
        "Do not use markdown bullets."
    )


def parse_description_lines(raw_text: str, category_name: str) -> List[str]:
    lines = []
    for line in raw_text.splitlines():
        cleaned = line.strip().strip("-*0123456789. ")
        if not cleaned:
            continue
        lower = cleaned.lower()
        for prefix in TEXT_VIEWS:
            if lower.startswith(prefix + ":"):
                cleaned = cleaned.split(":", 1)[1].strip()
                break
        lines.append(cleaned)

    lines = [line for line in lines if line]
    expected = len(TEXT_VIEWS)
    if len(lines) >= expected:
        return lines[:expected]
    return lines + fallback_descriptions(category_name)[len(lines) :]


def fallback_descriptions(category_name: str) -> List[str]:
    readable = normalize_category_name(category_name)
    return [
        f"a {readable} with its overall visible object shape",
        f"a {readable} described by its main visible parts",
        f"a {readable} described by its surface texture and appearance",
        f"a {readable} described by fine-grained surface details and material evidence",
        f"a {readable} described by its object-level semantic function",
        f"a {readable} described by discriminative visual cues",
    ]


def normalize_category_name(category_name: str) -> str:
    """Convert folder/category names into CLIP-friendly English noun phrases."""

    name = str(category_name).strip()
    name = re.sub(r"[_\-]+", " ", name)
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    name = re.sub(r"\s+", " ", name)
    return name.lower() or "object"


def build_category_descriptions(
    category_name: str,
    dataset_name: str = "",
    supercategory: str = "",
) -> List[str]:
    """Create deterministic multi-view descriptions from category/folder names.

    This is the first-stage text-prototype path for CDFSOD, where many target
    domains only provide useful semantics through category names or folder names.
    """

    readable = normalize_category_name(category_name)
    dataset_key = normalize_category_name(dataset_name).replace(" ", "-")
    domain_hint = DOMAIN_HINTS.get(dataset_key, "")
    context = f" {domain_hint}" if domain_hint else ""
    super_text = normalize_category_name(supercategory) if supercategory else ""
    if super_text and super_text not in {"none", readable}:
        semantic_parent = f" as a kind of {super_text}"
    else:
        semantic_parent = ""

    return [
        (
            f"a photo of a {readable}{context}, emphasizing basic geometry, aspect ratio, "
            "symmetry, edge characteristics, contour complexity, and visible overall shape"
        ),
        (
            f"a photo of a {readable}{context}, emphasizing visible components, component "
            "functions, spatial layout, structural connections, and proportional relationships"
        ),
        (
            f"a photo of a {readable}{context}, emphasizing dominant colors, secondary colors, "
            "color scheme, texture quality, material cues, and surface treatment"
        ),
        (
            f"a photo of a {readable}{context}, emphasizing fine-grained surface details, "
            "local color variation, texture direction, texture density, and material evidence"
        ),
        (
            f"a photo of a {readable}{context}{semantic_parent}, emphasizing category hierarchy, "
            "core function, auxiliary function, usage scenario, and semantic association"
        ),
        (
            f"a photo of a {readable}{context}, emphasizing similar-category differences, "
            "comparative visual clues, and distinctive identifying features"
        ),
    ]


def build_role_category_descriptions(
    category_name: str,
    dataset_name: str = "",
    supercategory: str = "",
) -> List[str]:
    readable = normalize_category_name(category_name)
    dataset_key = normalize_category_name(dataset_name).replace(" ", "-")
    domain_hint = DOMAIN_HINTS.get(dataset_key, "")
    context = f" {domain_hint}" if domain_hint else ""
    super_text = normalize_category_name(supercategory) if supercategory else ""
    parent = f" as a kind of {super_text}" if super_text and super_text not in {"none", readable} else ""
    return [
        (
            f"a complete visible {readable}{context}{parent}, showing the whole object, "
            "overall contour, canonical external appearance, and typical object silhouette"
        ),
        (
            f"a close-up partial or interior-facing view of a {readable}{context}, where only "
            "internal parts, local structures, cropped surfaces, or object details are visible"
        ),
        (
            f"a {readable}{context} distinguished from background regions, scene textures, "
            "non-object surfaces, and visually similar surrounding context"
        ),
    ]


def build_category_description_records(
    dataset_name: str,
    categories: Sequence[CategoryInfo | Mapping[str, object] | Tuple[int, str] | str],
) -> List[InstanceDescriptions]:
    """Build category-level records compatible with TextPrototypeModule."""

    records: List[InstanceDescriptions] = []
    for index, category in enumerate(categories, start=1):
        info = _coerce_category_info(category, fallback_id=index)
        records.append(
            InstanceDescriptions(
                dataset=dataset_name,
                image_id=None,
                annotation_id=None,
                category_id=info.id,
                category_name=info.name,
                file_name="",
                descriptions=build_category_descriptions(
                    info.name,
                    dataset_name=dataset_name,
                    supercategory=info.supercategory,
                )
                + build_role_category_descriptions(
                    info.name,
                    dataset_name=dataset_name,
                    supercategory=info.supercategory,
                ),
            )
        )
    return records


def load_cdfsod_categories(dataset_root: str, split: str = "1_shot") -> List[CategoryInfo]:
    """Read CDFSOD categories, falling back to the dataset folder name if needed."""

    root = Path(dataset_root)
    annotation_path = root / "annotations" / f"{split}.json"
    categories: List[CategoryInfo] = []
    if annotation_path.exists():
        payload = json.loads(annotation_path.read_text(encoding="utf-8"))
        for item in payload.get("categories", []):
            categories.append(_coerce_category_info(item, fallback_id=len(categories) + 1))

    if categories:
        return categories

    folder_name = root.name or "object"
    return [CategoryInfo(id=1, name=folder_name, supercategory="")]


def build_cdfsod_category_records(dataset_root: str, split: str = "1_shot") -> List[InstanceDescriptions]:
    root = Path(dataset_root)
    categories = load_cdfsod_categories(str(root), split=split)
    return build_category_description_records(root.name, categories)


def _coerce_category_info(
    category: CategoryInfo | Mapping[str, object] | Tuple[int, str] | str,
    fallback_id: int,
) -> CategoryInfo:
    if isinstance(category, CategoryInfo):
        return category
    if isinstance(category, Mapping):
        return CategoryInfo(
            id=int(category.get("id", fallback_id)),
            name=str(category.get("name", category.get("category_name", fallback_id))),
            supercategory=str(category.get("supercategory", "")),
        )
    if isinstance(category, tuple):
        category_id, category_name = category
        return CategoryInfo(id=int(category_id), name=str(category_name), supercategory="")
    return CategoryInfo(id=fallback_id, name=str(category), supercategory="")


def save_description_cache(records: Sequence[InstanceDescriptions], path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(record) for record in records]
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_description_cache(path: str) -> List[InstanceDescriptions]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [InstanceDescriptions(**item) for item in payload]


def _looks_like_git_lfs_pointer(path: Path) -> bool:
    try:
        if path.stat().st_size > 1024:
            return False
        prefix = path.read_text(encoding="utf-8", errors="ignore")[:128]
    except OSError:
        return False
    return prefix.startswith("version https://git-lfs.github.com/spec/")


def descriptions_by_view(descriptions: Sequence[str]) -> List[Dict[str, str]]:
    output = []
    for index, view_name in enumerate(TEXT_VIEWS):
        output.append(
            {
                "view": view_name,
                "description": descriptions[index] if index < len(descriptions) else "",
            }
        )
    return output


def save_structured_description_report(
    records: Sequence[InstanceDescriptions],
    path: str,
    source: str,
    split: str,
    dataset_root: str = "",
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    categories: Dict[str, Dict[str, object]] = {}
    samples = []
    for record in records:
        category_key = str(record.category_id)
        category_item = categories.setdefault(
            category_key,
            {
                "category_id": record.category_id,
                "category_name": record.category_name,
                "num_samples": 0,
            },
        )
        category_item["num_samples"] = int(category_item["num_samples"]) + 1
        samples.append(
            {
                "dataset": record.dataset,
                "split": split,
                "source": source,
                "image_id": record.image_id,
                "annotation_id": record.annotation_id,
                "file_name": record.file_name,
                "category_id": record.category_id,
                "category_name": record.category_name,
                "descriptions_by_view": descriptions_by_view(record.descriptions),
                "descriptions": record.descriptions,
            }
        )

    payload = {
        "dataset_root": dataset_root,
        "split": split,
        "source": source,
        "text_views": list(TEXT_VIEWS),
        "num_records": len(records),
        "num_categories": len(categories),
        "categories": list(categories.values()),
        "samples": samples,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
