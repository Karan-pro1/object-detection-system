"""VOC preview and optional validation using the COCO SSD MobileNet V2 export."""
import argparse
import csv
import shutil
import tarfile
import urllib.request
from pathlib import Path
from collections import defaultdict
import numpy as np

NAME = "ssd_mobilenet_v2_320x320_coco17_tpu-8"
URL = "https://storage.googleapis.com/download.tensorflow.org/models/object_detection/tf2/20200711/" + NAME + ".tar.gz"
VOC = {1:"person", 2:"bicycle", 3:"car", 4:"motorbike", 5:"aeroplane",
       6:"bus", 7:"train", 9:"boat", 16:"bird", 17:"cat", 18:"dog",
       19:"horse", 20:"sheep", 21:"cow", 44:"bottle", 62:"chair",
       63:"sofa", 64:"pottedplant", 67:"diningtable", 72:"tvmonitor"}


def model_dir():
    cache = Path.home() / ".keras" / "voc_ssd"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / NAME / "saved_model"
    if (target / "saved_model.pb").exists() and (target / "variables/variables.index").exists():
        return target
    archive = cache / (NAME + ".tar.gz")
    if not archive.exists():
        print("Downloading SSD MobileNet V2 to", cache, flush=True)
        temp = cache / "model.part"
        with urllib.request.urlopen(URL, timeout=120) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
        temp.replace(archive)
    with tarfile.open(archive, "r:gz") as tar:
        for item in tar:
            if item.isfile() and item.name.startswith(NAME + "/saved_model/"):
                tar.extract(item, cache, filter="data")
    if not (target / "saved_model.pb").exists():
        raise FileNotFoundError(target)
    return target


def decode(result):
    n = int(result["num_detections"][0])
    for label, score, box in zip(result["detection_classes"][0][:n],
                                 result["detection_scores"][0][:n],
                                 result["detection_boxes"][0][:n]):
        name = VOC.get(int(label))
        if name:
            yield name, float(score), np.clip(box, 0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    import cv2
    import tensorflow as tf
    import tensorflow_datasets as tfds
    from boxes import LABELS
    from evaluate import measure, metrics

    assert set(VOC.values()) == set(LABELS)
    model = tf.saved_model.load(str(model_dir()))
    infer = model.signatures["serving_default"]
    ds, info = tfds.load("voc/2007", split="validation", with_info=True, shuffle_files=False)
    names = info.features["objects"]["label"].names
    assert set(names) == set(LABELS)
    count = info.splits["validation"].num_examples if args.evaluate else 10
    folder = Path("runs/ssd_v2")
    folder.mkdir(parents=True, exist_ok=True)
    truth = {k: defaultdict(list) for k in LABELS}
    detections = defaultdict(list)
    seen = 0
    for seen, example in enumerate(tfds.as_numpy(ds.take(count)), 1):
        rgb = example["image"]
        obj = example["objects"]
        for c, box, hard in zip(obj["label"], obj["bbox"], obj["is_difficult"]):
            truth[names[int(c)]][seen].append((box, bool(hard)))
        # SavedModel handles resizing and NMS. Keep all returned VOC scores for AP.
        result = infer(tf.convert_to_tensor(rgb[None], dtype=tf.uint8))
        items = list(decode({k: v.numpy() for k, v in result.items()
                             if k in ("num_detections","detection_classes","detection_boxes","detection_scores")}))
        for name, score, box in items:
            detections[name].append((score, seen, box))
        if seen <= 10:
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            h, w = image.shape[:2]
            labels = []
            for name, score, box in items:
                if score < 0.50:
                    continue
                y, x, bottom, right = np.rint(box * [h-1,w-1,h-1,w-1]).astype(int)
                text = f"{name} {score:.0%}"
                labels.append(text)
                cv2.rectangle(image, (x, y), (right, bottom), (30,230,110), 2)
                for color, thickness in [((0,0,0),3), ((255,255,255),1)]:
                    cv2.putText(image,text,(x,max(16,y-4)),0,0.48,color,thickness,cv2.LINE_AA)
            path = folder / f"prediction_{seen}.jpg"
            if not cv2.imwrite(str(path), image):
                raise IOError(path)
            print(path, ", ".join(labels) or "No VOC detections above cutoff")
        if seen % 100 == 0:
            print(f"{seen}/{count}", flush=True)
    if seen != count:
        raise RuntimeError("Incomplete validation split")
    if not args.evaluate:
        print("Preview complete. Use --evaluate for full validation.")
        return
    path = Path("results/ssd_v2_metrics.csv")
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["score_cutoff","nms_iou","class","objects","TP","FP","FN","precision","recall","F1","AP50"])
        for cutoff in (0.25, 0.50):
            totals = np.zeros(4, dtype=int)
            aps = []
            for name in LABELS:
                n, tp, fp, fn, ap = measure(truth[name], detections[name], cutoff)
                writer.writerow([cutoff,"built-in",name,n,tp,fp,fn,*metrics(tp,fp,fn),ap])
                totals += [n,tp,fp,fn]
                if ap is not None:
                    aps.append(ap)
            p,r,f1 = metrics(*totals[1:])
            m = np.mean(aps)
            writer.writerow([cutoff,"built-in","ALL",*totals,p,r,f1,m])
            print(f"Score {cutoff} | Precision {p:.2%} | Recall {r:.2%} | F1 {f1:.2%} | mAP50 {m:.2%}")
    print("Saved", path)


if __name__ == "__main__":
    main()
