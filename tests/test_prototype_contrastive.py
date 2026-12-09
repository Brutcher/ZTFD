import torch

from losses.prototype_contrastive import PrototypeGuidedContrastiveLoss


def test_pgcl_weights_similar_negative_prototypes_more_strongly():
    loss_fn = PrototypeGuidedContrastiveLoss(temperature=0.2)
    object_features = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    targets = [{"labels": torch.tensor([0]), "boxes": torch.empty(1, 4)}]
    indices = [(torch.tensor([0]), torch.tensor([0]))]
    easy_prototypes = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    hard_prototypes = torch.tensor([[1.0, 0.0], [0.9, 0.1]])

    easy_loss = loss_fn(object_features, easy_prototypes, targets, indices)
    hard_loss = loss_fn(object_features, hard_prototypes, targets, indices)

    assert torch.isfinite(easy_loss)
    assert torch.isfinite(hard_loss)
    assert hard_loss > easy_loss
