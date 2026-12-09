import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_DOMAINS = ["ArTaxOr", "clipart1k", "DIOR", "FISH", "NEU-DET", "UODD"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze whether low nAP comes from localization, classification, or background false positives."
    )
    parser.add_argument("--dataset-root", default="CDFSOD-benchmark")
    parser.add_argument("--eval-dir", default="outputs/eval_nap")
    parser.add_argument("--output-dir", default="outputs/error_analysis")
    parser.add_argument("--domains", nargs="+", default=DEFAULT_DOMAINS)
    parser.add_argument("--shots", nargs="+", type=int, default=[1, 5, 10], choices=[1, 5, 10])
    parser.add_argument("--tp-iou", type=float, default=0.5, help="IoU threshold for true positives.")
    parser.add_argument("--bg-iou", type=float, default=0.1, help="Below this IoU, a prediction is treated as background FP.")
    parser.add_argument("--score-threshold", type=float, default=0.0, help="Ignore predictions below this score.")
    parser.add_argument("--topk-per-image", type=int, default=None, help="Analyze only top-k predictions per image.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = resolve_project_path(args.dataset_root)
    eval_dir = resolve_project_path(args.eval_dir)
    output_dir = resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    details = {
        "definition": {
            "true_positive": f"same class, unmatched GT, IoU >= {args.tp_iou}",
            "duplicate": f"same class, IoU >= {args.tp_iou}, but GT already matched by a higher-score prediction",
            "classification_error": f"best-overlap GT has different class and IoU >= {args.tp_iou}",
            "localization_error": f"best-overlap GT has same class and {args.bg_iou} <= IoU < {args.tp_iou}",
            "class_and_localization_error": f"best-overlap GT has different class and {args.bg_iou} <= IoU < {args.tp_iou}",
            "background_false_positive": f"best IoU with any GT < {args.bg_iou}",
            "missed_gt": "GT boxes not matched by any true positive prediction",
        },
        "shots": {},
    }

    for shot in args.shots:
        shot_rows = []
        details["shots"][str(shot)] = {}
        for domain in args.domains:
            annotation_path = dataset_root / domain / "annotations" / "test.json"
            prediction_path = eval_dir / f"{domain}_{shot}shot_predictions.json"
            if not annotation_path.exists() or not prediction_path.exists():
                print(f"skip shot={shot} domain={domain}: missing annotation or prediction file")
                continue

            result = analyze_domain(
                annotation_path=annotation_path,
                prediction_path=prediction_path,
                shot=shot,
                domain=domain,
                tp_iou=args.tp_iou,
                bg_iou=args.bg_iou,
                score_threshold=args.score_threshold,
                topk_per_image=args.topk_per_image,
            )
            rows.append(result["summary"])
            shot_rows.append(result["summary"])
            details["shots"][str(shot)][domain] = result
            print(format_console_row(result["summary"]))

        if shot_rows:
            details["shots"][str(shot)]["average"] = average_rows(shot_rows, shot)

    write_json(output_dir / "detection_error_analysis.json", details)
    write_csv(output_dir / "detection_error_analysis.csv", rows)
    write_markdown(output_dir / "detection_error_analysis.md", rows, details)
    print(f"Saved error analysis to: {output_dir}")


def analyze_domain(
    annotation_path: Path,
    prediction_path: Path,
    shot: int,
    domain: str,
    tp_iou: float,
    bg_iou: float,
    score_threshold: float,
    topk_per_image: int | None,
) -> Dict[str, object]:
    coco = json.loads(annotation_path.read_text(encoding="utf-8"))
    predictions = json.loads(prediction_path.read_text(encoding="utf-8"))

    categories = {int(item["id"]): item.get("name", str(item["id"])) for item in coco.get("categories", [])}
    image_ids = [item["id"] for item in coco.get("images", [])]
    gt_by_image = defaultdict(list)
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 0 or h <= 0:
            continue
        gt_by_image[ann["image_id"]].append(
            {
                "category_id": int(ann["category_id"]),
                "bbox_xyxy": [x, y, x + w, y + h],
                "ann_id": ann.get("id"),
            }
        )

    pred_by_image = defaultdict(list)
    for pred in predictions:
        if float(pred.get("score", 0.0)) < score_threshold:
            continue
        x, y, w, h = [float(v) for v in pred["bbox"]]
        if w <= 0 or h <= 0:
            continue
        pred_by_image[pred["image_id"]].append(
            {
                "category_id": int(pred["category_id"]),
                "bbox_xyxy": [x, y, x + w, y + h],
                "score": float(pred["score"]),
            }
        )

    counts = Counter()
    per_class = defaultdict(Counter)
    iou_sums = Counter()
    matched_gt_total = 0
    total_gt = sum(len(gt_by_image[image_id]) for image_id in image_ids)
    analyzed_predictions = 0

    for image_id in image_ids:
        gts = gt_by_image.get(image_id, [])
        preds = sorted(pred_by_image.get(image_id, []), key=lambda item: item["score"], reverse=True)
        if topk_per_image is not None:
            preds = preds[:topk_per_image]
        matched_gt = set()

        for pred in preds:
            analyzed_predictions += 1
            error_type, best_iou, gt_index = classify_prediction(pred, gts, matched_gt, tp_iou, bg_iou)
            counts[error_type] += 1
            iou_sums[error_type] += best_iou
            class_name = categories.get(pred["category_id"], str(pred["category_id"]))
            per_class[class_name][error_type] += 1
            if error_type == "true_positive" and gt_index is not None:
                matched_gt.add(gt_index)

        matched_gt_total += len(matched_gt)
        counts["missed_gt"] += max(0, len(gts) - len(matched_gt))

    fp_total = (
        counts["duplicate"]
        + counts["classification_error"]
        + counts["localization_error"]
        + counts["class_and_localization_error"]
        + counts["background_false_positive"]
    )
    precision = safe_div(counts["true_positive"], counts["true_positive"] + fp_total)
    recall = safe_div(matched_gt_total, total_gt)

    summary = {
        "shot": shot,
        "domain": domain,
        "num_gt": total_gt,
        "num_predictions": analyzed_predictions,
        "true_positive": counts["true_positive"],
        "duplicate": counts["duplicate"],
        "classification_error": counts["classification_error"],
        "localization_error": counts["localization_error"],
        "class_and_localization_error": counts["class_and_localization_error"],
        "background_false_positive": counts["background_false_positive"],
        "missed_gt": counts["missed_gt"],
        "precision_at_predictions": precision,
        "recall_at_iou": recall,
        "background_fp_rate": safe_div(counts["background_false_positive"], analyzed_predictions),
        "localization_error_rate": safe_div(counts["localization_error"], analyzed_predictions),
        "classification_error_rate": safe_div(counts["classification_error"], analyzed_predictions),
        "duplicate_rate": safe_div(counts["duplicate"], analyzed_predictions),
    }

    return {
        "summary": summary,
        "avg_iou_by_type": {
            key: safe_div(iou_sums[key], counts[key])
            for key in [
                "true_positive",
                "duplicate",
                "classification_error",
                "localization_error",
                "class_and_localization_error",
                "background_false_positive",
            ]
        },
        "per_class": {class_name: dict(counter) for class_name, counter in sorted(per_class.items())},
    }


def classify_prediction(
    pred: dict,
    gts: List[dict],
    matched_gt: set,
    tp_iou: float,
    bg_iou: float,
) -> Tuple[str, float, int | None]:
    if not gts:
        return "background_false_positive", 0.0, None

    overlaps = [iou_xyxy(pred["bbox_xyxy"], gt["bbox_xyxy"]) for gt in gts]
    best_index = max(range(len(overlaps)), key=lambda index: overlaps[index])
    best_iou = overlaps[best_index]
    best_gt = gts[best_index]

    same_class_candidates = [
        (index, overlaps[index])
        for index, gt in enumerate(gts)
        if gt["category_id"] == pred["category_id"]
    ]
    if same_class_candidates:
        same_index, same_iou = max(same_class_candidates, key=lambda item: item[1])
        if same_iou >= tp_iou:
            if same_index in matched_gt:
                return "duplicate", same_iou, same_index
            return "true_positive", same_iou, same_index

    if best_iou < bg_iou:
        return "background_false_positive", best_iou, best_index
    if best_gt["category_id"] != pred["category_id"] and best_iou >= tp_iou:
        return "classification_error", best_iou, best_index
    if best_gt["category_id"] == pred["category_id"]:
        return "localization_error", best_iou, best_index
    return "class_and_localization_error", best_iou, best_index


def iou_xyxy(box_a: Iterable[float], box_b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def average_rows(rows: List[dict], shot: int) -> dict:
    numeric_keys = [
        "num_gt",
        "num_predictions",
        "true_positive",
        "duplicate",
        "classification_error",
        "localization_error",
        "class_and_localization_error",
        "background_false_positive",
        "missed_gt",
        "precision_at_predictions",
        "recall_at_iou",
        "background_fp_rate",
        "localization_error_rate",
        "classification_error_rate",
        "duplicate_rate",
    ]
    return {
        "shot": shot,
        "domain": "average",
        **{key: sum(float(row[key]) for row in rows) / len(rows) for key in numeric_keys},
    }


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: List[dict], details: dict) -> None:
    lines = [
        "# Detection Error Analysis",
        "",
        "This report decomposes predictions into true positives, localization errors, classification errors, duplicates, and background false positives.",
        "",
        "## Error Type Definitions",
        "",
    ]
    for key, value in details["definition"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Summary", ""])
    headers = [
        "shot",
        "domain",
        "GT",
        "Pred",
        "TP",
        "LocErr",
        "ClsErr",
        "Cls+Loc",
        "BgFP",
        "Dup",
        "MissGT",
        "Prec",
        "Recall",
        "BgFP%",
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["shot"]),
                    str(row["domain"]),
                    str(row["num_gt"]),
                    str(row["num_predictions"]),
                    str(row["true_positive"]),
                    str(row["localization_error"]),
                    str(row["classification_error"]),
                    str(row["class_and_localization_error"]),
                    str(row["background_false_positive"]),
                    str(row["duplicate"]),
                    str(row["missed_gt"]),
                    f"{row['precision_at_predictions']:.4f}",
                    f"{row['recall_at_iou']:.4f}",
                    f"{100.0 * row['background_fp_rate']:.2f}",
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_console_row(row: dict) -> str:
    return (
        f"shot={row['shot']} domain={row['domain']} "
        f"TP={row['true_positive']} loc_err={row['localization_error']} "
        f"cls_err={row['classification_error']} bg_fp={row['background_false_positive']} "
        f"dup={row['duplicate']} miss_gt={row['missed_gt']} "
        f"precision={row['precision_at_predictions']:.4f} recall={row['recall_at_iou']:.4f}"
    )


def safe_div(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


if __name__ == "__main__":
    main()
