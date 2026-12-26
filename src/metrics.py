"""Detection metrics for training and offline evaluation."""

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


def match_boxes(overlap, threshold=0.5):
    """Match ranked predictions to unused targets. Rows are ground-truth boxes."""
    available = np.array(overlap, copy=True)
    if not len(available):
        return
    for j in range(available.shape[1]):
        i = available[:, j].argmax()
        if available[i, j] >= threshold:
            yield i, j
            available[i, :] = 0


def detection_metrics(records, cfg, names):
    """Use YOLO AP integration and report operating-point metrics separately."""
    from ultralytics.utils.metrics import ap_per_class

    n = len(names)
    confusion = np.zeros((n + 1, n + 1), dtype=int)
    fixed = EpochMetrics(cfg["fixed_conf"])
    stats = []
    hits = np.zeros(n, dtype=int)
    counts = np.zeros(n, dtype=int)
    small = small_hits = dark = dark_hits = dark_images = 0
    thresholds = np.linspace(0.5, 0.95, 10)
    for row in records:
        gt = np.asarray(row["gt"], dtype=float).reshape(-1, 5)
        pred = np.asarray(row["pred"], dtype=float).reshape(-1, 6)
        pred = pred[np.argsort(-pred[:, 4], kind="stable")]
        true = gt[:, 4].astype(int)
        classes = pred[:, 5].astype(int)
        overlap = np.zeros((len(gt), len(pred)))
        for i, box in enumerate(gt):
            overlap[i] = _iou(box[:4], pred[:, :4])
        same = overlap * (true[:, None] == classes)
        tp = np.zeros((len(pred), len(thresholds)), dtype=bool)
        for k, threshold in enumerate(thresholds):
            for _, j in match_boxes(same, threshold):
                tp[j, k] = True
        stats.append((tp, pred[:, 4], classes, true))
        fixed.update(dict(bboxes=pred[:, :4], conf=pred[:, 4], cls=classes), gt[:, :4], true)
        limit = int((pred[:, 4] >= cfg["fixed_conf"]).sum())
        counts += np.bincount(classes[:limit], minlength=n)
        detected = np.zeros(len(gt), dtype=bool)
        for i, j in match_boxes(same[:, :limit]):
            hits[true[i]] += 1
            detected[i] = True
        tiny = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]) < cfg["small_area_px"]
        small += int(tiny.sum())
        small_hits += int(detected[tiny].sum())
        if row["gray"] < cfg["dark_mean_gray"]:
            dark_images += 1
            dark += len(gt)
            dark_hits += int(detected.sum())
        # Class-agnostic pairing exposes classification mistakes in the matrix.
        np.add.at(confusion[:, n], true, 1)
        np.add.at(confusion[n], classes[:limit], 1)
        for i, j in match_boxes(overlap[:, :limit]):
            confusion[true[i], classes[j]] += 1
            confusion[true[i], n] -= 1
            confusion[n, classes[j]] -= 1

    tp, scores, classes, targets = (np.concatenate(part) for part in zip(*stats))
    support = np.bincount(targets, minlength=n)
    if not len(targets):
        raise ValueError("The evaluation split has no ground-truth labels")
    _, _, _, _, _, ap, ids, pc, rc, fc, x, pr = ap_per_class(
        tp, scores, classes, targets, names=names)
    precision = hits / np.maximum(counts, 1)
    recall = hits / np.maximum(support, 1)
    f1 = 2 * hits / np.maximum(counts + support, 1)
    per_class = []
    by_id = dict(zip(ids, ap))
    for i, name in names.items():
        per_class.append(dict(class_id=i, code=name, support=support[i], predictions=counts[i],
                              tp=hits[i], precision=precision[i] if support[i] else None,
                              recall=recall[i] if support[i] else None, f1=f1[i] if support[i] else None,
                              ap50=by_id[i][0] if i in by_id else None,
                              ap50_95=by_id[i].mean() if i in by_id else None))
    total = np.mean([r["total_ms"] for r in records])
    summary = dict(images=len(records), boxes=len(targets), classes=len(ids),
                   map50=ap[:, 0].mean(), map50_95=ap.mean(), precision=precision[ids].mean(),
                   recall=recall[ids].mean(), macro_f1=f1[ids].mean(), **fixed.compute(),
                   small_boxes=small, small_hits=small_hits, small_recall=small_hits/small if small else None,
                   dark_images=dark_images, dark_boxes=dark, dark_hits=dark_hits,
                   dark_recall=dark_hits/dark if dark else None,
                   inference_ms=np.mean([r["inference_ms"] for r in records]),
                   total_ms=total, fps=1000/total)
    curves = np.column_stack((x, pc.mean(0), rc.mean(0), fc.mean(0), x, pr.mean(0)))
    return summary, per_class, confusion, curves
