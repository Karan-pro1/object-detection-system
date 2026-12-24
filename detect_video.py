"""Export silent annotated video using the existing SSD MobileNet V2 detector."""
import argparse
import math
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2
from detect_image import load_detector, annotate


def choose_video():
    from tkinter import Tk, filedialog
    root = Tk()
    root.withdraw()
    try:
        return filedialog.askopenfilename(
            title="Select a sports clip or another video",
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.m4v"), ("All files", "*.*")])
    finally:
        root.destroy()


def process(path, threshold=.5, people_only=False, seconds=None):
    cap = cv2.VideoCapture(str(path))
    writer = None
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Could not read video. Try a local MP4 file.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video has no usable frame rate.")
        limit = max(1, round(seconds * fps)) if seconds else None
        h, w = frame.shape[:2]
        folder = Path(__file__).resolve().parent / "runs" / "custom_videos"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / datetime.now().strftime("detection_%Y%m%d_%H%M%S_%f.mp4")
        print(f"Source {w} x {h} at {fps:.2f} FPS. Loading SSD...", flush=True)
        detect = load_detector()
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (w + w % 2, h + h % 2))
        if not writer.isOpened():
            raise OSError("MP4 encoder unavailable. Check your OpenCV installation.")
        start = perf_counter()
        count = 0
        while ok:
            if frame.shape[:2] != (h, w):
                raise ValueError("Video dimensions changed during playback.")
            items = detect(frame, threshold)
            if people_only:
                items = [item for item in items if item[0] == "person"]
                # Keep labels out of crowded scenes. Count boxes in this frame only.
                out = frame.copy()
                for _, _, box in items:
                    y, x, bottom, right = (box * [h-1,w-1,h-1,w-1]).round().astype(int)
                    cv2.rectangle(out, (x,y), (right,bottom), (104,234,99), max(2,h//400))
            else:
                out = annotate(frame, items)
            label = "People" if people_only else "Objects"
            text = f"{label}: {len(items)}"
            scale = max(.45, min(w,h)/1000)
            for color, thickness in [((0,0,0),4), ((255,255,255),1)]:
                cv2.putText(out,text,(10,int(35*scale)+5),0,scale,color,thickness,cv2.LINE_AA)
            writer.write(cv2.copyMakeBorder(out,0,h%2,0,w%2,cv2.BORDER_REPLICATE))
            count += 1
            if count % 30 == 0:
                print(f"{count} frames | {count/(perf_counter()-start):.1f} processing FPS", flush=True)
            if limit and count >= limit:
                break
            ok, frame = cap.read()
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    check = cv2.VideoCapture(str(target))
    try:
        if not check.read()[0] or int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != count:
            raise OSError("Export verification failed. Check available disk space.")
    finally:
        check.release()
    print(f"Saved {count} frames without audio to {target}")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?")
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--people-only", action="store_true")
    parser.add_argument("--seconds", type=float, help="Process only the first N seconds")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("Threshold must be between 0 and 1.")
    if args.seconds is not None and not 0 < args.seconds < math.inf:
        parser.error("Seconds must be positive and finite.")
    path = args.video or choose_video()
    if path:
        try:
            process(path, args.threshold, args.people_only, args.seconds)
        except (ValueError, OSError) as error:
            parser.error(str(error))
