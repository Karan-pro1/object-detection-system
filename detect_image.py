"""Detect VOC objects in a local photo. Pass a path or use the file picker."""
import argparse
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from ssd_v2 import decode, model_dir


def choose_photo():
    from tkinter import Tk, filedialog
    root = Tk()
    root.withdraw()
    try:
        return filedialog.askopenfilename(
            title="Choose a photo for SSD MobileNet V2",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp"), ("All files", "*.*")])
    finally:
        root.destroy()


def read_photo(path):
    if not path.is_file():
        raise FileNotFoundError(f"Photo not found: {path}")
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if image is None:
        raise ValueError("Cannot decode this photo. Try a JPEG or PNG.")
    return image


def load_detector():
    import tensorflow as tf
    model = tf.saved_model.load(str(model_dir()))
    infer = model.signatures["serving_default"]

    def detect(frame, threshold):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        output = infer(tf.convert_to_tensor(rgb[None], dtype=tf.uint8))
        keys = ("num_detections", "detection_classes", "detection_scores", "detection_boxes")
        items = decode({key: output[key].numpy() for key in keys})
        return [item for item in items if item[1] >= threshold]
    return detect


def annotate(frame, detections):
    out = frame.copy()
    h, w = out.shape[:2]
    scale = max(.45, min(h, w) / 950)
    thick = max(1, round(2 * scale))
    color = (104, 234, 99)
    for label, score, box in detections:
        y, x, bottom, right = np.rint(box * [h-1, w-1, h-1, w-1]).astype(int)
        text = f"{label} {score:.0%}"
        (tw, th), base = cv2.getTextSize(text, 0, scale, thick)
        left = max(0, min(x, w-tw-9))
        top = y-th-base-8 if y >= th+base+8 else y
        cv2.rectangle(out, (x, y), (right, bottom), color, thick+1)
        cv2.rectangle(out, (left, top), (left+tw+8, top+th+base+8), color, -1)
        cv2.putText(out, text, (left+4, top+th+4), 0, scale, (30,25,15), thick, cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", nargs="?")
    parser.add_argument("--threshold", type=float, default=.5)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("Use a threshold between 0 and 1.")
    selected = args.photo or choose_photo()
    if not selected:
        print("No photo selected.")
        return
    try:
        frame = read_photo(Path(selected))
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
    detections = load_detector()(frame, args.threshold)
    counts = Counter(label for label, _, _ in detections)
    print("Detections:", len(detections))
    for name, count in counts.most_common():
        print(f"  {name}: {count}")
    if not counts:
        print("No supported objects reached the threshold. Saving the unmarked photo.")
    folder = Path(__file__).resolve().parent / "runs" / "custom_images"
    folder.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(".jpg", annotate(frame, detections))
    if not ok:
        raise OSError("Could not encode the output image.")
    from datetime import datetime
    target = folder / datetime.now().strftime("prediction_%Y%m%d_%H%M%S_%f.jpg")
    with target.open("xb") as stream:
        stream.write(data.tobytes())
    print("Saved:", target)


if __name__ == "__main__":
    main()
