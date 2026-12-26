"""Chi so phat hien tren tung epoch, sau NMS."""

import numpy as np


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    # Tranh tran so khi tinh dien tich hop lon voi du doan FP16.
    return np.asarray(value, dtype=np.float32)


def _iou(box, boxes):
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    intersection = np.maximum(bottom_right - top_left, 0).prod(axis=1)
    area_a = np.maximum(box[2:] - box[:2], 0).prod()
    area_b = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
    union = area_a + area_b - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection, dtype=float), where=union > 0)


class EpochMetrics:
    """Ghep mot-mot theo confidence, voi hop du doan va nhan cung he toa do xyxy."""

    def __init__(self, conf=0.25):
        if not 0 <= conf <= 1:
            raise ValueError("conf phai nam trong [0, 1]")
        self.conf = conf
        self.matched = self.correct = 0
        self.iou_sum = 0.0

    def update(self, pred, gt_boxes, gt_classes):
        boxes = _array(pred["bboxes"]).reshape(-1, 4)
        scores = _array(pred["conf"]).reshape(-1)
        classes = _array(pred["cls"]).reshape(-1)
        gt_boxes = _array(gt_boxes).reshape(-1, 4)
        gt_classes = _array(gt_classes).reshape(-1)
        if len(boxes) != len(scores) or len(scores) != len(classes) or len(gt_boxes) != len(gt_classes):
            raise ValueError("So luong hop, confidence va nhan khong khop")

        order = np.flatnonzero(scores >= self.conf)
        order = order[np.argsort(-scores[order], kind="stable")]
        used_agnostic = set()
        for i in order:
            if not len(gt_boxes):
                continue
            overlap = _iou(boxes[i], gt_boxes)
            available = [j for j in range(len(gt_boxes)) if j not in used_agnostic]
            if available:
                j = max(available, key=lambda n: overlap[n])
                if overlap[j] >= 0.5:
                    used_agnostic.add(j)
                    self.matched += 1
                    self.correct += int(classes[i] == gt_classes[j])
                    self.iou_sum += float(overlap[j])

    def compute(self):
        return {
            "accuracy": self.correct / self.matched if self.matched else float("nan"),
            "mean_iou": self.iou_sum / self.matched if self.matched else float("nan"),
            "matched": self.matched,
        }
