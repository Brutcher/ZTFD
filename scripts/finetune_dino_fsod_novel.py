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
    parser = argparse.ArgumentParser(description="Fine-tune DINO prototype FSOD detector on COCO novel K-shot split.")
    parser.add_argument("--coco-root", default="MS-COCO")
    parser.add_argument("--backend", choices=["external", "lightweight"], default="external")
    parser.add_argument("--dino-repo-dir", default="DINO-main")
    parser.add_argument("--dino-config", default="DINO-main/config/DINO/DINO_4scale.py")
    parser.add_argument("--dino-checkpoint", default=None)
    parser.add_argument("--dino-checkpoint-load-mode", choices=["full", "visual"], default="full")
    parser.add_argument("--dino-visual-transfer-checkpoint", default=None)
    parser.add_argument("--shot", type=int, default=5, choices=[1, 2, 3, 5, 10, 30])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base-checkpoint", default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--max-iters", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--loss-pgcl-weight", type=float, default=1.0)
    parser.add_argument("--loss-query-subproto-align-weight", type=float, default=0.0)
    parser.add_argument("--loss-cls-type", choices=["ce", "sigmoid_focal"], default="ce")
    parser.add_argument("--loss-aux-weight", type=float, default=1.0)
    parser.add_argument("--loss-dn-weight", type=float, default=1.0)
    parser.add_argument("--num-queries", type=int, default=900)
    parser.add_argument("--prototype-classifier-style", choices=["softmax_bg", "sigmoid_focal"], default="softmax_bg")
    parser.add_argument("--use-dino-dn", action="store_true")
    parser.add_argument("--train-dino-decoder-layers", type=int, default=0)
    parser.add_argument(
        "--use-safe-prototype-guidance",
        action="store_true",
        help="Enable DINO objectness prior, prototype box residual, and safe prototype feature residual.",
    )
    parser.add_argument("--use-dino-objectness-prior", action="store_true")
    parser.add_argument("--use-prototype-query-prior", action="store_true")
    parser.add_argument("--use-small-object-prototype-query-prior", action="store_true")
    parser.add_argument("--use-prototype-topk-query-selection", action="store_true")
    parser.add_argument("--use-prototype-deep-query-guidance", action="store_true")
    parser.add_argument("--disable-text-guided-subprototype-fusion", action="store_true")
    parser.add_argument("--use-subprototype-context-fusion", action="store_true")
    parser.add_argument("--use-prototype-box-residual", action="store_true")
    parser.add_argument("--use-prototype-feature-residual", action="store_true")
    parser.add_argument("--visual-prototype-dir", default="outputs/visual_prototypes")
    parser.add_argument("--text-prototype-dir", default="outputs/text_prototypes")
    parser.add_argument("--checkpoint-dir", default="outputs/checkpoints_dino_fsod_novel")
    parser.add_argument(
        "--save-final-only",
        action="store_true",
        help="Only save the last epoch checkpoint to reduce disk usage.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    apply_ablation_preset(args)
    coco_root = resolve_project_path(args.coco_root)
    dino_checkpoint = resolve_default_dino_checkpoint(args)
    prototype_bank = SeededNovelPrototypeBank(
        visual_dir=resolve_project_path(args.visual_prototype_dir),
        text_dir=resolve_project_path(args.text_prototype_dir),
        shot=args.shot,
        seed=args.seed,
    )
    class_ids = prototype_bank.class_ids("MS-COCO_novel")
    dataset = CDFSODQueryDataset(coco_root, split=f"novel_{args.shot}_shot_seed{args.seed}", image_size=518, class_ids=class_ids)
    sampler = MixedDomainEpisodeSampler({"MS-COCO_novel": dataset}, batch_size=args.batch_size)
    model = DINOPrototypeFSODDetector(
        backend=args.backend,
        dino_repo_dir=str(resolve_project_path(args.dino_repo_dir)),
        dino_config=str(resolve_project_path(args.dino_config)),
        dino_checkpoint=str(dino_checkpoint) if dino_checkpoint else None,
        dino_checkpoint_load_mode=args.dino_checkpoint_load_mode,
        dino_visual_transfer_checkpoint=(
            str(resolve_project_path(args.dino_visual_transfer_checkpoint))
            if args.dino_visual_transfer_checkpoint
            else None
        ),
        num_queries=args.num_queries,
        use_dino_objectness_prior=args.use_dino_objectness_prior,
        use_prototype_query_prior=args.use_prototype_query_prior,
        use_small_object_prototype_query_prior=args.use_small_object_prototype_query_prior,
        use_prototype_topk_query_selection=args.use_prototype_topk_query_selection,
        use_prototype_deep_query_guidance=args.use_prototype_deep_query_guidance,
        use_text_guided_subprototype_fusion=not args.disable_text_guided_subprototype_fusion,
        use_subprototype_context_fusion=args.use_subprototype_context_fusion,
        use_prototype_box_residual=args.use_prototype_box_residual,
        use_prototype_feature_residual=args.use_prototype_feature_residual,
        prototype_classifier_style=args.prototype_classifier_style,
        use_dino_dn=args.use_dino_dn,
        train_dino_decoder_layers=args.train_dino_decoder_layers,
    ).to(args.device)
    if args.base_checkpoint:
        checkpoint = load_checkpoint(resolve_project_path(args.base_checkpoint))
        model.load_state_dict(checkpoint["model"], strict=False)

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
        loss_query_subproto_align_weight=args.loss_query_subproto_align_weight,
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
        should_save = (not args.save_final_only) or epoch == args.epochs
        if should_save:
            path = resolve_project_path(args.checkpoint_dir) / f"dino_fsod_novel_{args.shot}shot_seed{args.seed}_epoch{epoch}.pt"
            save_checkpoint(path, model, optimizer, epoch=epoch, metrics=final_metrics)
            print(json.dumps({"checkpoint": str(path), "metrics": final_metrics}, ensure_ascii=False))
        else:
            print(json.dumps({"checkpoint": None, "epoch": epoch, "metrics": final_metrics}, ensure_ascii=False))


def resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


def apply_ablation_preset(args: argparse.Namespace) -> None:
    if args.use_safe_prototype_guidance:
        args.use_dino_objectness_prior = True
        args.use_prototype_box_residual = True
        args.use_prototype_feature_residual = True


def resolve_default_dino_checkpoint(args: argparse.Namespace) -> Path | None:
    if args.backend != "external":
        return None
    if args.dino_checkpoint:
        return resolve_project_path(args.dino_checkpoint)
    if args.base_checkpoint:
        print("No --dino-checkpoint provided; using --base-checkpoint to initialize the full detector.")
        return None

    candidates = [
        PROJECT_ROOT / "DINO_models" / "checkpoint0033_4scale.pth",
        PROJECT_ROOT / "DINO_models" / "checkpoint0023_4scale.pth",
        PROJECT_ROOT / "DINO_models" / "checkpoint0011_4scale.pth",
    ]
    for candidate in candidates:
        if candidate.exists():
            print(f"No --dino-checkpoint provided; using default external DINO checkpoint: {candidate}")
            return candidate
    raise FileNotFoundError(
        "External DINO backend needs a pretrained DINO checkpoint or a full --base-checkpoint. "
        "Pass --dino-checkpoint, for example DINO_models/checkpoint0033_4scale.pth."
    )


def load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


class SeededNovelPrototypeBank:
    def __init__(self, visual_dir: Path, text_dir: Path, shot: int, seed: int) -> None:
        self.visual_path = visual_dir / f"MS-COCO_novel_{shot}shot_seed{seed}_visual_prototypes.pt"
        self.text_path = text_dir / f"MS-COCO_novel_{shot}shot_seed{seed}_text_prototypes.pt"
        if not self.visual_path.exists():
            raise FileNotFoundError(f"Missing visual prototypes: {self.visual_path}")
        if not self.text_path.exists():
            raise FileNotFoundError(f"Missing text prototypes: {self.text_path}")
        self.visual_payload = load_checkpoint(self.visual_path)
        self.text_payload = load_checkpoint(self.text_path)
        visual_ids = self.visual_payload["class_ids"].long()
        text_ids = self.text_payload["class_ids"].long()
        if visual_ids.tolist() != text_ids.tolist():
            raise ValueError(f"class_ids mismatch: {visual_ids.tolist()} vs {text_ids.tolist()}")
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


if __name__ == "__main__":
    main()
