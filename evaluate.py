"""Compare two VOC validation settings using the project's predict.py.
Run python evaluate.py from the repository root. No retraining.
"""
from collections import defaultdict
from pathlib import Path
import csv
import numpy as np

SETTINGS = [(0.25, 0.45), (0.50, 0.30)]  # display score, NMS IoU


def overlap(a, b):
    # Both boxes use normalized ymin, xmin, ymax, xmax.
    size = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    inter = np.prod(size)
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter
    return float(inter / union) if union > 0 else 0.0


def measure(truth, detections, threshold):
    """One class. VOC-style difficult handling and all-points AP."""
    count = sum(not difficult for items in truth.values() for _, difficult in items)
    used = set()
    hits, scores = [], []
    for score, image_id, box in sorted(detections, key=lambda d: -d[0]):
        candidates = truth.get(image_id, [])
        ious = [overlap(box, target) for target, _ in candidates]
        hit = False
        if ious and max(ious) >= 0.50:
            j = int(np.argmax(ious))
            if candidates[j][1]:
                continue
            key = (image_id, j)
            hit = key not in used
            used.add(key)
        hits.append(int(hit))
        scores.append(score)
    tp = np.cumsum(hits, dtype=float)
    precision = tp / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = float(np.dot(envelope, hits) / count) if count else None
    kept = np.asarray(scores) >= threshold
    correct = int(np.asarray(hits, dtype=int)[kept].sum())
    return count, correct, int(kept.sum()) - correct, count - correct, ap


def metrics(tp, fp, fn):
    return (tp / max(tp + fp, 1), tp / max(tp + fn, 1),
            2 * tp / max(2 * tp + fp + fn, 1))


def main():
    import cv2
    import tensorflow_datasets as tfds
    import predict
    from boxes import LABELS

    ds, info = tfds.load("voc/2007", split="validation", with_info=True,
                         shuffle_files=False)
    names = info.features["objects"]["label"].names
    assert set(names) == set(LABELS)
    model = predict.load_model()
    total = info.splits["validation"].num_examples
    truth = {label: defaultdict(list) for label in LABELS}
    pred = {s: defaultdict(list) for s in SETTINGS}
    # Keep all scores for AP. Apply the display cutoff only for P/R/F1.
    predict.CONFIDENCE_THRESHOLD = 0.0
    seen = 0
    for seen, sample in enumerate(tfds.as_numpy(ds), 1):
        obj = sample["objects"]
        for label, box, hard in zip(obj["label"], obj["bbox"], obj["is_difficult"]):
            truth[names[int(label)]][seen].append((box, bool(hard)))
        image = cv2.cvtColor(sample["image"], cv2.COLOR_RGB2BGR)
        # Reuse the same raw output for both calls to the project's decoder.
        output = model(predict.preprocess(image)[None], training=False)
        def cached_model(inputs, training=False):
            return output
        for setting in SETTINGS:
            predict.IOU_THRESHOLD = setting[1]
            for det in predict.detect_objects(cached_model, image):
                pred[setting][det["label"]].append((det["confidence"], seen, det["box"]))
        if seen == 1 or seen % 100 == 0:
            print(f"Processed {seen}/{total}", flush=True)
    if seen != total:
        raise RuntimeError(f"Expected {total} images, got {seen}")
    Path("results").mkdir(exist_ok=True)
    path = Path("results/validation_metrics.csv")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["score_cutoff", "nms_iou", "class", "objects", "TP", "FP",
                         "FN", "precision", "recall", "F1", "AP50"])
        for setting in SETTINGS:
            sums = np.zeros(4, dtype=int)
            aps = []
            for label in LABELS:
                n, tp, fp, fn, ap = measure(truth[label], pred[setting][label], setting[0])
                sums += [n, tp, fp, fn]
                if ap is not None:
                    aps.append(ap)
                writer.writerow([*setting, label, n, tp, fp, fn, *metrics(tp, fp, fn), ap])
            p, r, f1 = metrics(*sums[1:])
            mean_ap = float(np.mean(aps))
            writer.writerow([*setting, "ALL", *sums, p, r, f1, mean_ap])
            print(f"Score {setting[0]:.2f} | NMS {setting[1]:.2f} | Precision {p:.2%} | "
                  f"Recall {r:.2%} | F1 {f1:.2%} | mAP@0.50 {mean_ap:.2%}")
    print(f"Saved {path} for {seen} images. ALL uses micro P/R/F1 and mean class AP.")


if __name__ == "__main__":
    main()
