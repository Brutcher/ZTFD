import torch

from losses import box_cxcywh_to_xyxy, box_xywh_to_cxcywh, generalized_box_iou


def test_box_conversions():
    xywh = torch.tensor([[0.2, 0.3, 0.4, 0.2]])
    cxcywh = box_xywh_to_cxcywh(xywh)
    xyxy = box_cxcywh_to_xyxy(cxcywh)

    assert torch.allclose(cxcywh, torch.tensor([[0.4, 0.4, 0.4, 0.2]]))
    assert torch.allclose(xyxy, torch.tensor([[0.2, 0.3, 0.6, 0.5]]))


def test_generalized_box_iou_is_finite():
    boxes1 = torch.tensor([[0.1, 0.1, 0.4, 0.4], [0.5, 0.5, 0.7, 0.7]])
    boxes2 = torch.tensor([[0.1, 0.1, 0.4, 0.4]])

    giou = generalized_box_iou(boxes1, boxes2)

    assert giou.shape == (2, 1)
    assert torch.isfinite(giou).all()
    assert torch.allclose(giou[0, 0], torch.tensor(1.0))
