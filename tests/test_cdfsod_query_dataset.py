from pathlib import Path

import torch

from datasets.cdfsod_query import CDFSODQueryDataset


def test_cdfsod_query_dataset_reads_fish_train_sample():
    root = Path("CDFSOD-benchmark/FISH")
    if not root.exists():
        return

    dataset = CDFSODQueryDataset(root, split="train", image_size=518, class_ids=[1])
    image, target = dataset[0]

    assert image.shape == (3, 518, 518)
    assert image.dtype == torch.float32
    assert target["boxes"].dim() == 2
    assert target["boxes"].shape[-1] == 4
    assert torch.all(target["boxes"] >= 0)
    assert torch.all(target["boxes"] <= 1)
    assert target["labels"].dtype == torch.long
