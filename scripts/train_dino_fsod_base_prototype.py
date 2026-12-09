import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.cdfsod_query import CDFSODQueryDataset, MixedDomainEpisodeSampler
from engine import save_checkpoint, train_one_epoch
from losses import DetectionCriterion, HungarianMatcher
from models.detectors import DINOPrototypeFSODDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prototype-aware base training for DINO FSOD.")
    parser.add_argument("--coco-root", default="MS-COCO")
    parser.add_argument("--backend", choices=["external", "lightweight"], default="external")
    parser.add_argument("--dino-repo-dir", default="DINO-main")
    parser.add_argument("--dino-config", default="DINO-main/config/DINO/DINO_4scale.py")
    parser.add_argument("--dino-checkpoint", default="DINO_models/checkpoint0033_4scale.pth")
    parser.add_argument("--dino-checkpoint-load-mode", choices=["full", "visual"], default="full")
    parser.add_argument("--support-per-class", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-iters", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--loss-cls-type", choices=["ce", "sigmoid_focal"], default="sigmoid_focal")
    parser.add_argument("--loss-aux-weight", type=float, default=1.0)
    parser.add_argument("--loss-dn-weight", type=float, default=1.0)
    parser.add_argument("--loss-pgcl-weight", type=float, default=0.0)
    parser.add_argument("--num-queries", type=int, default=900)
    parser.add_argument("--prototype-classifier-style", choices=["softmax_bg", "sigmoid_focal"], default="sigmoid_focal")
    parser.add_argument("--use-dino-dn", action="store_true")
    parser.add_argument("--train-dino-decoder-layers", type=int, default=2)
    parser.add_argument("--use-prototype-feature-residual", action="store_true")
    parser.add_argument("--use-prototype-deep-query-guidance", action="store_true")
    parser.add_argument("--visual-prototype-dir", default="outputs/visual_prototypes")
    parser.add_argument("--text-prototype-dir", default="outputs/text_prototypes")
    parser.add_argument("--checkpoint-dir", default="outputs/checkpoints_dino_fsod_base_prototype_v3")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coco_root = resolve_project_path(args.coco_root)
    prototype_bank = BasePrototypeBank(
        visual_dir=resolve_project_path(args.visual_prototype_dir),
        text_dir=resolve_project_path(args.text_prototype_dir),
        support_per_class=args.support_per_class,
        seed=args.seed,
    )
    class_ids = prototype_bank.class_ids("MS-COCO_base")
    dataset = CDFSODQueryDataset(coco_root, split="base_train", image_size=518, class_ids=class_ids)
    sampler = MixedDomainEpisodeSampler({"MS-COCO_base": dataset}, batch_size=args.batch_size)
    model = DINOPrototypeFSODDetector(
        backend=args.backend,
        dino_repo_dir=str(resolve_project_path(args.dino_repo_dir)),
        dino_config=str(resolve_project_path(args.dino_config)),
        dino_checkpoint=str(resolve_project_path(args.dino_checkpoint)) if args.dino_checkpoint else None,
        dino_checkpoint_load_mode=args.dino_checkpoint_load_mode,
        num_queries=args.num_queries,
        num_classes=len(class_ids),
        use_prototype_feature_residual=args.use_prototype_feature_residual,
        use_prototype_deep_query_guidance=args.use_prototype_deep_query_guidance,
        prototype_classifier_style=args.prototype_classifier_style,
        use_dino_dn=args.use_dino_dn,
        train_dino_decoder_layers=args.train_dino_decoder_layers,
    ).to(args.device)
    criterion = DetectionCriterion(
        matcher=HungarianMatcher(
            cost_class=2.0,
            cost_bbox=5.0,
            cost_giou=2.0,
            class_prob_type="sigmoid" if args.loss_cls_type == "sigmoid_focal" else "softmax",
        ),
        loss_cls_weight=2.0,
        loss_bbox_weight=5.0,
        loss_giou_weight=2.0,
        loss_rel_weight=0.0,
        loss_objectness_weight=1.0,
        loss_pgcl_weight=args.loss_pgcl_weight,
        loss_cls_type=args.loss_cls_type,
        loss_aux_weight=args.loss_aux_weight,
        loss_dn_weight=args.loss_dn_weight,
    )
    optimizer = torch.optim.AdamW([param for param in model.parameters() if param.requires_grad], lr=args.lr, weight_decay=1e-4)
    final_metrics = {}
    for epoch in range(1, args.epochs + 1):
        final_metrics = train_one_epoch(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            sampler=sampler,
            prototype_bank=prototype_bank,
            device=args.device,
            epoch=epoch,
            max_iters=args.max_iters,
        )
        path = resolve_project_path(args.checkpoint_dir) / f"dino_fsod_base_proto_epoch{epoch}.pt"
        save_checkpoint(path, model, optimizer, epoch=epoch, metrics=final_metrics)
        print(json.dumps({"checkpoint": str(path), "metrics": final_metrics}, ensure_ascii=False))


class BasePrototypeBank:
    def __init__(self, visual_dir: Path, text_dir: Path, support_per_class: int, seed: int) -> None:
        self.visual_path = visual_dir / f"MS-COCO_base_{support_per_class}shot_seed{seed}_visual_prototypes.pt"
        self.text_path = text_dir / f"MS-COCO_base_{support_per_class}shot_seed{seed}_text_prototypes.pt"
        if not self.visual_path.exists():
            raise FileNotFoundError(f"Missing base visual prototypes: {self.visual_path}")
        if not self.text_path.exists():
            raise FileNotFoundError(f"Missing base text prototypes: {self.text_path}")
        self.visual_payload = load_checkpoint(self.visual_path)
        self.text_payload = load_checkpoint(self.text_path)
        visual_ids = self.visual_payload["class_ids"].long()
        text_ids = self.text_payload["class_ids"].long()
        if visual_ids.tolist() != text_ids.tolist():
            raise ValueError(f"base class_ids mismatch: {visual_ids.tolist()} vs {text_ids.tolist()}")
        self.ids = visual_ids

    def class_ids(self, domain: str):
        return self.ids.tolist()

    def get(self, domain: str, device: str):
        return (
            self.visual_payload["prototypes"].float().to(device),
            self.text_payload["prototypes"].float().to(device),
        )

    def get_role_subprototypes(self, domain: str, device: str):
        role_subprototypes = self.visual_payload.get("role_subprototypes")
        if role_subprototypes is None:
            return None
        return role_subprototypes.float().to(device)


def resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


def load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


if __name__ == "__main__":
    main()
