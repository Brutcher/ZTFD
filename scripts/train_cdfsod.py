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
from models.detectors import MultimodalFSODDetector


DEFAULT_DOMAINS = ["ArTaxOr", "clipart1k", "DIOR", "FISH", "NEU-DET", "UODD"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the first CDFSOD multimodal detector loop.")
    parser.add_argument("--dataset-root", default="CDFSOD-benchmark")
    parser.add_argument("--domains", nargs="+", default=DEFAULT_DOMAINS)
    parser.add_argument("--shot", type=int, default=5, choices=[1, 5, 10])
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-iters", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss-objectness-weight", type=float, default=1.0)
    parser.add_argument("--num-queries", type=int, default=900)
    parser.add_argument("--weights-path", default="weights/dinov2_vitb14.pth")
    parser.add_argument("--dinov2-repo-dir", default="dinov2-main")
    parser.add_argument("--visual-prototype-dir", default="outputs/visual_prototypes")
    parser.add_argument("--text-prototype-dir", default="outputs/text_prototypes")
    parser.add_argument("--checkpoint-dir", default="outputs/checkpoints")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-interval", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    dataset_root = _resolve_project_path(args.dataset_root)
    prototype_bank = PrototypeBank(
        visual_dir=_resolve_project_path(args.visual_prototype_dir),
        text_dir=_resolve_project_path(args.text_prototype_dir),
        domains=args.domains,
        shot=args.shot,
    )

    datasets = {}
    for domain in args.domains:
        class_ids = prototype_bank.class_ids(domain)
        datasets[domain] = CDFSODQueryDataset(
            dataset_root=dataset_root / domain,
            split="train",
            image_size=args.image_size,
            class_ids=class_ids,
        )
    sampler = MixedDomainEpisodeSampler(datasets, batch_size=args.batch_size, seed=args.seed)

    model = MultimodalFSODDetector(
        weights_path=str(_resolve_project_path(args.weights_path)),
        dinov2_repo_dir=str(_resolve_project_path(args.dinov2_repo_dir)),
        num_queries=args.num_queries,
    ).to(args.device)
    _freeze_backbone(model)

    matcher = HungarianMatcher(cost_class=2.0, cost_bbox=5.0, cost_giou=2.0)
    criterion = DetectionCriterion(
        matcher=matcher,
        loss_cls_weight=1.0,
        loss_bbox_weight=5.0,
        loss_giou_weight=2.0,
        loss_rel_weight=0.1,
        loss_objectness_weight=args.loss_objectness_weight,
        eos_coef=0.1,
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    checkpoint_dir = _resolve_project_path(args.checkpoint_dir)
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
            log_interval=args.log_interval,
        )
        checkpoint_path = checkpoint_dir / f"cdfsod_shot{args.shot}_epoch{epoch}.pt"
        save_checkpoint(checkpoint_path, model, optimizer, epoch=epoch, metrics=final_metrics)
        print(json.dumps({"checkpoint": str(checkpoint_path), "metrics": final_metrics}, ensure_ascii=False))


class PrototypeBank:
    def __init__(self, visual_dir: Path, text_dir: Path, domains, shot: int) -> None:
        self.visual_dir = visual_dir
        self.text_dir = text_dir
        self.domains = list(domains)
        self.shot = shot
        self.payloads = {domain: self._load_domain(domain) for domain in self.domains}

    def get(self, domain: str, device: str):
        payload = self.payloads[domain]
        return payload["visual"].to(device), payload["text"].to(device)

    def class_ids(self, domain: str):
        return self.payloads[domain]["class_ids"].tolist()

    def _load_domain(self, domain: str):
        visual_path = self._find_visual_path(domain)
        text_path = self._find_text_path(domain)
        visual_payload = _load_checkpoint(visual_path)
        text_payload = _load_checkpoint(text_path)
        visual_class_ids = visual_payload["class_ids"].long()
        text_class_ids = text_payload["class_ids"].long()
        if visual_class_ids.tolist() != text_class_ids.tolist():
            raise ValueError(
                f"class_ids mismatch for {domain}: "
                f"{visual_class_ids.tolist()} vs {text_class_ids.tolist()}"
            )
        return {
            "visual": visual_payload["prototypes"].float(),
            "text": text_payload["prototypes"].float(),
            "class_ids": visual_class_ids,
            "visual_path": visual_path,
            "text_path": text_path,
        }

    def _find_visual_path(self, domain: str) -> Path:
        candidates = [
            self.visual_dir / f"{domain}_{self.shot}shot_visual_prototypes.pt",
            self.visual_dir / f"{domain.lower()}_{self.shot}shot_visual_prototypes.pt",
            self.visual_dir / f"{domain}_visual_prototypes_{self.shot}shot.pt",
            self.visual_dir / f"{domain.lower()}_visual_prototypes_{self.shot}shot.pt",
        ]
        return _first_existing(candidates, f"visual prototype for {domain}")

    def _find_text_path(self, domain: str) -> Path:
        candidates = [
            self.text_dir / f"{domain}_{self.shot}shot_text_prototypes.pt",
            self.text_dir / f"{domain.lower()}_{self.shot}shot_text_prototypes.pt",
            self.text_dir / f"{domain}_text_prototypes_{self.shot}shot.pt",
            self.text_dir / f"{domain.lower()}_text_prototypes_{self.shot}shot.pt",
            self.text_dir / f"{domain}_text_prototypes.pt",
            self.text_dir / f"{domain.lower()}_text_prototypes.pt",
            self.text_dir / f"{domain}_text_prototype_smoke.pt",
            self.text_dir / f"{domain.lower()}_text_prototype_smoke.pt",
        ]
        return _first_existing(candidates, f"text prototype for {domain} ({self.shot}-shot preferred)")

def _first_existing(candidates, label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    formatted = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Missing {label}. Tried:\n{formatted}")


def _freeze_backbone(model: MultimodalFSODDetector) -> None:
    for parameter in model.query_extractor.backbone.parameters():
        parameter.requires_grad_(False)
    model.query_extractor.backbone.eval()


def _resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


def _load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


if __name__ == "__main__":
    main()
