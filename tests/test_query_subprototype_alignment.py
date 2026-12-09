import torch

from losses import QuerySubprototypeAlignmentLoss


def test_query_subprototype_alignment_uses_best_positive_subprototype():
    loss_fn = QuerySubprototypeAlignmentLoss(temperature=0.2)
    object_features = torch.tensor([[[1.0, 0.0]]])
    targets = [{"labels": torch.tensor([0]), "boxes": torch.empty(1, 4)}]
    indices = [(torch.tensor([0]), torch.tensor([0]))]
    good_roles = torch.tensor(
        [
            [[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            [[0.0, 1.0], [0.0, -1.0], [-1.0, 0.0]],
        ]
    )
    bad_roles = torch.tensor(
        [
            [[-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
            [[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
        ]
    )

    good_loss = loss_fn(object_features, good_roles, targets, indices)
    bad_loss = loss_fn(object_features, bad_roles, targets, indices)

    assert torch.isfinite(good_loss)
    assert torch.isfinite(bad_loss)
    assert good_loss < bad_loss


def test_query_subprototype_alignment_returns_zero_without_matches():
    loss_fn = QuerySubprototypeAlignmentLoss()
    object_features = torch.randn(1, 3, 4)
    roles = torch.randn(2, 3, 4)
    targets = [{"labels": torch.empty(0, dtype=torch.long), "boxes": torch.empty(0, 4)}]
    indices = [(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))]

    loss = loss_fn(object_features, roles, targets, indices)

    assert loss.item() == 0.0
