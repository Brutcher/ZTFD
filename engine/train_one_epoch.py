from pathlib import Path
from typing import Dict

import torch


def train_one_epoch(
    model,
    criterion,
    optimizer,
    sampler,
    prototype_bank,
    device: str,
    epoch: int,
    max_iters: int,
    log_interval: int = 1,
) -> Dict[str, float]:
    model.train()
    if hasattr(model, "query_extractor") and hasattr(model.query_extractor, "backbone"):
        model.query_extractor.backbone.eval()
    metric_sums: Dict[str, float] = {}

    for iteration in range(max_iters):
        domain, images, targets = sampler.sample()
        images = images.to(device)
        targets = _move_targets_to_device(targets, device)
        visual_prototypes, text_prototypes = prototype_bank.get(domain, device=device)
        visual_role_subprototypes = None
        if hasattr(prototype_bank, "get_role_subprototypes"):
            visual_role_subprototypes = prototype_bank.get_role_subprototypes(domain, device=device)

        outputs = model(images, visual_prototypes, text_prototypes, visual_role_subprototypes, targets=targets)
        losses = criterion(outputs, targets)

        optimizer.zero_grad(set_to_none=True)
        losses["loss_total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
        optimizer.step()

        for key, value in losses.items():
            metric_sums[key] = metric_sums.get(key, 0.0) + float(value.detach().cpu())

        if log_interval > 0 and (iteration + 1) % log_interval == 0:
            metrics = {
                key: metric_sums[key] / (iteration + 1)
                for key in sorted(metric_sums)
            }
            metric_text = " ".join(f"{key}={value:.4f}" for key, value in metrics.items())
            print(f"epoch={epoch} iter={iteration + 1}/{max_iters} domain={domain} {metric_text}")

    return {key: value / max_iters for key, value in metric_sums.items()}


def save_checkpoint(path: str | Path, model, optimizer, epoch: int, metrics: Dict[str, float]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )


def _move_targets_to_device(targets, device: str):
    moved = []
    for target in targets:
        moved_target = {}
        for key, value in target.items():
            moved_target[key] = value.to(device) if torch.is_tensor(value) else value
        moved.append(moved_target)
    return moved
