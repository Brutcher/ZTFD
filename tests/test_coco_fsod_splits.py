import json
from pathlib import Path

from datasets.coco_fsod import coco_voc_novel_category_ids, prepare_coco_fsod_splits


def test_coco_voc_novel_category_ids_resolves_20_classes():
    categories = [
        {"id": idx + 1, "name": name}
        for idx, name in enumerate(
            [
                "person",
                "bird",
                "cat",
                "cow",
                "dog",
                "horse",
                "sheep",
                "airplane",
                "bicycle",
                "boat",
                "bus",
                "car",
                "motorcycle",
                "train",
                "bottle",
                "chair",
                "dining table",
                "potted plant",
                "couch",
                "tv",
            ]
        )
    ]

    ids = coco_voc_novel_category_ids(categories)

    assert len(ids) == 20
    assert ids == list(range(1, 21))


def test_prepare_coco_fsod_splits_tiny_dataset(tmp_path: Path):
    root = tmp_path / "MS-COCO"
    ann_dir = root / "annotations"
    ann_dir.mkdir(parents=True)
    categories = [
        {"id": idx + 1, "name": name}
        for idx, name in enumerate(
            [
                "person",
                "bird",
                "cat",
                "cow",
                "dog",
                "horse",
                "sheep",
                "airplane",
                "bicycle",
                "boat",
                "bus",
                "car",
                "motorcycle",
                "train",
                "bottle",
                "chair",
                "dining table",
                "potted plant",
                "couch",
                "tv",
                "zebra",
            ]
        )
    ]
    images = [{"id": image_id, "file_name": f"{image_id:012d}.jpg", "width": 100, "height": 100} for image_id in range(1, 80)]
    annotations = []
    ann_id = 1
    for category in categories:
        for offset in range(2):
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": ann_id,
                    "category_id": category["id"],
                    "bbox": [10, 10, 20, 20],
                    "area": 400,
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    payload = {"images": images, "annotations": annotations, "categories": categories}
    (ann_dir / "instances_train2017.json").write_text(json.dumps(payload), encoding="utf-8")
    (ann_dir / "instances_val2017.json").write_text(json.dumps(payload), encoding="utf-8")

    summary = prepare_coco_fsod_splits(root, shots=[1], seeds=[0])

    assert len(summary["novel_category_ids"]) == 20
    assert len(summary["base_category_ids"]) == 1
    assert (ann_dir / "base_train.json").exists()
    assert (ann_dir / "novel_val.json").exists()
    support = json.loads((ann_dir / "novel_1_shot_seed0.json").read_text(encoding="utf-8"))
    assert len(support["annotations"]) == 20
