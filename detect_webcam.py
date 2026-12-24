"""Live local preview. Use --preview to test camera and display without TensorFlow."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from time import perf_counter
import traceback

import cv2
from PIL import Image, ImageTk


def load():
    from detect_image import load_detector
    return load_detector()


def render(frame, items, people_only):
    if people_only:
        items = [item for item in items if item[0] == "person"]
    if items:
        from detect_image import annotate
        frame = annotate(frame, items)
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), len(items)


def run(args):
    root = tk.Tk()
    root.title("Object detection | Camera " + str(args.camera))
    root.geometry("680x560")
    root.configure(bg="#101928")
    status = tk.Label(root, text="Opening camera...", bg="#101928", fg="#74edd2", pady=8)
    status.pack()
    tk.Label(root, text="P   Toggle people only       Esc or Q   Quit",
             bg="#101928", fg="white").pack(side="bottom", pady=6)
    view = tk.Label(root, bg="#101928")
    view.pack(expand=True)
    root.lift()
    root.attributes("-topmost", True)
    root.after(1800, lambda: root.attributes("-topmost", False))
    pool = ThreadPoolExecutor(max_workers=1)
    camera = None
    pending = detector = None
    items = []
    first = True
    fps = 0
    last = perf_counter()

    def toggle(event):
        args.people_only = not args.people_only

    root.bind("p", toggle)
    for key in ("q", "Q", "<Escape>"):
        root.bind(key, lambda event: root.destroy())

    def update():
        nonlocal camera, pending, detector, items, first, fps, last
        try:
            if camera is None:
                print("Opening camera", args.camera, flush=True)
                camera = cv2.VideoCapture(args.camera)
                if not camera.isOpened():
                    raise RuntimeError("Camera unavailable. Close other camera apps and retry.")
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Camera opened but no frame arrived.")
            h, w = frame.shape[:2]
            scale = min(640/w, 480/h)
            frame = cv2.resize(frame, (round(w*scale), round(h*scale)))
            if pending is not None and pending.done():
                result = pending.result()
                pending = None
                if detector is None:
                    detector = result
                    last = perf_counter()
                    print("SSD loaded. Starting inference.", flush=True)
                else:
                    items = result
                    now = perf_counter()
                    fps = 1 / max(now-last, 1e-6)
                    last = now
            if detector is not None and pending is None:
                pending = pool.submit(detector, frame.copy(), args.threshold)
            image, count = render(frame, items, args.people_only)
            view.image = ImageTk.PhotoImage(image, master=root)
            view.configure(image=view.image)
            if first:
                first = False
                print("First frame ready.", flush=True)
                if not args.preview:
                    pending = pool.submit(load)
            message = "Camera preview | Detection off" if args.preview else "Live preview | Loading SSD..."
            if detector is not None:
                mode = "People" if args.people_only else "Objects"
                message = f"{mode}: {count}    |    Detection FPS: {fps:.1f}    |    Threshold: {args.threshold:.0%}"
            status.configure(text=message)
            root.after(15, update)
        except Exception as exc:
            traceback.print_exc()
            if camera is not None:
                camera.release()
            status.configure(text=f"{type(exc).__name__}: {exc}", wraplength=620, fg="#ff9999")

    root.after(100, update)
    try:
        root.mainloop()
    finally:
        if camera is not None:
            camera.release()
        pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--people-only", action="store_true")
    parser.add_argument("--preview", action="store_true")
    options = parser.parse_args()
    if options.camera < 0 or not 0 <= options.threshold <= 1:
        parser.error("Use a nonnegative camera number and a threshold from 0 to 1.")
    run(options)
