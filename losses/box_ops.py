import torch


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, width, height = boxes.unbind(-1)
    half_w = 0.5 * width
    half_h = 0.5 * height
    return torch.stack([cx - half_w, cy - half_h, cx + half_w, cy + half_h], dim=-1)


def box_xywh_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    x, y, width, height = boxes.unbind(-1)
    return torch.stack([x + 0.5 * width, y + 0.5 * height, width, height], dim=-1)


def box_area(boxes: torch.Tensor) -> torch.Tensor:
    return (boxes[..., 2] - boxes[..., 0]).clamp(min=0) * (boxes[..., 3] - boxes[..., 1]).clamp(min=0)


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))

    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    left_top = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    right_bottom = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (right_bottom - left_top).clamp(min=0)
    intersection = wh[:, :, 0] * wh[:, :, 1]

    union = area1[:, None] + area2 - intersection
    iou = intersection / union.clamp(min=1e-6)

    enclosing_left_top = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    enclosing_right_bottom = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])
    enclosing_wh = (enclosing_right_bottom - enclosing_left_top).clamp(min=0)
    enclosing_area = enclosing_wh[:, :, 0] * enclosing_wh[:, :, 1]
    return iou - (enclosing_area - union) / enclosing_area.clamp(min=1e-6)
