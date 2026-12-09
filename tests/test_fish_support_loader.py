from datasets.fish_support import load_fish_support_batch


def test_load_fish_1shot_support_batch_shapes():
    images, boxes, labels, metas = load_fish_support_batch(
        fish_root="CDFSOD-benchmark/FISH",
        shot=1,
        image_size=224,
    )

    assert images.shape == (1, 3, 224, 224)
    assert boxes.shape == (1, 4)
    assert labels.tolist() == [1]
    assert len(metas) == 1
    assert boxes[0, 2] > boxes[0, 0]
    assert boxes[0, 3] > boxes[0, 1]
