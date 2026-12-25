"""Launch from the project root with python -m streamlit run app.py."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import cv2
import numpy as np
import streamlit as st
from detect_image import load_detector, annotate
from ssd_v2 import VOC

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def detector():
    return load_detector()


def analyze(frame, score, classes):
    if frame is None:
        raise ValueError("Unreadable image. Try a JPEG or PNG.")
    items = [d for d in detector()(frame, score) if not classes or d[0] in classes]
    return annotate(frame, items), Counter(d[0] for d in items)


def jpeg(frame):
    ok, data = cv2.imencode(".jpg", frame)
    if not ok:
        raise ValueError("JPEG export failed.")
    return data.tobytes()


def video(data, score, classes, seconds, progress):
    with TemporaryDirectory() as tmp:
        src, dst = Path(tmp)/"source.mp4", Path(tmp)/"output.mp4"
        src.write_bytes(data)
        cap = cv2.VideoCapture(str(src))
        writer = None
        n, counts = 0, Counter()
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("Could not read video. Try another MP4.")
            limit = max(1, round(seconds*fps))
            while n < limit:
                ok, frame = cap.read()
                if not ok:
                    break
                if writer is None:
                    h,w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (w+w%2, h+h%2))
                    if not writer.isOpened():
                        raise OSError("MP4 export unavailable.")
                if frame.shape[:2] != (h,w):
                    raise ValueError("Video dimensions changed.")
                marked, found = analyze(frame, score, classes)
                counts.update(found)
                if not n:
                    preview = jpeg(marked)
                writer.write(cv2.copyMakeBorder(marked,0,h%2,0,w%2,cv2.BORDER_REPLICATE))
                n += 1
                if n % 5 == 0:
                    progress(n, limit)
        finally:
            cap.release()
            if writer is not None:
                writer.release()
        if not n:
            raise ValueError("No readable frames.")
        check = cv2.VideoCapture(str(dst))
        try:
            if not check.read()[0] or round(check.get(cv2.CAP_PROP_FRAME_COUNT)) != n:
                raise OSError("The MP4 could not be verified.")
        finally:
            check.release()
        return preview, counts, dst.read_bytes(), n


def main():
    st.set_page_config(page_title="Object detection | VOC 20", layout="wide")
    st.markdown("""<style>
    .block-container{max-width:1140px;padding-top:3.6rem}
    [data-testid="stMetric"]{border:1px solid #8699af55;border-radius:14px;padding:14px}
    .tag{font:bold 12px monospace;color:#129e89;letter-spacing:2px}
    div.stButton>button[kind="primary"]{background:#007868;border-color:#007868;color:white}
    </style><div class="tag">SSD MOBILENET V2 &nbsp; / &nbsp; 20 VOC CLASSES</div>""",unsafe_allow_html=True)
    st.title("Object detection")
    mode = st.radio("Workspace", ["Image","Video","Camera snapshot","Model results"],
                    horizontal=True, label_visibility="collapsed")
    if mode == "Model results":
        st.subheader("Pascal VOC 2007 validation")
        st.caption("2,510 images · COCO-pretrained SSD compared with the custom CNN")
        for file in ("model_comparison.png", "class_ap50.png"):
            path = ROOT/"results"/file
            if path.exists():
                st.image(str(path), use_container_width=True)
            else:
                st.info("Run python compare_models.py to generate the charts.")
        return
    is_video = mode == "Video"
    with st.sidebar:
        st.header("Detection settings")
        score = st.slider("Minimum confidence (%)", 5, 95, 50, 5)/100
        classes = st.multiselect("Show classes", sorted(VOC.values()), placeholder="All 20 classes")
        seconds = st.slider("First seconds to process",1,30,5) if is_video else 0
        st.caption("For sports footage, select person and try 60% confidence.")
        st.divider()
        st.caption("For continuous webcam detection, use the desktop script.")
        st.code("python detect_webcam.py")
    if mode == "Camera snapshot":
        upload = st.camera_input("Take a picture")
    else:
        upload = st.file_uploader("Choose a video" if is_video else "Choose an image",
                                  type=["mp4","mov","avi"] if is_video else ["png","jpeg","jpg","webp"])
    if is_video:
        st.caption("Exports silent MP4. Try 5 seconds first. Processing can take longer than playback.")
    if upload is None:
        st.session_state.pop("result",None)
        return
    key = (mode, upload.file_id, score, tuple(classes), seconds)
    if st.session_state.get("result",(None,))[0] != key:
        st.session_state.pop("result",None)
    if st.button("Run detection",type="primary"):
        try:
            with st.spinner("Running SSD MobileNet V2..."):
                data = upload.getvalue()
                if is_video:
                    bar = st.empty()
                    result = video(data,score,classes,seconds,
                                   lambda n,m: bar.progress(n/m,text=f"{n} frames processed"))
                    bar.empty()
                else:
                    frame = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
                    marked, counts = analyze(frame,score,classes)
                    output = jpeg(marked)
                    result = output, counts, output, 1
                st.session_state.result = key,result
        except Exception as exc:
            st.error(f"Detection failed. {exc}")
    if "result" in st.session_state:
        preview,counts,content,n = st.session_state.result[1]
        a,b,c = st.columns(3)
        a.metric("Frames",n)
        b.metric("Detections",sum(counts.values()))
        c.metric("Classes found",len(counts))
        left,right = st.columns([2,1])
        left.image(preview,caption="First processed frame" if is_video else "Detected objects",
                   use_container_width=True)
        with right:
            st.subheader("Detection counts")
            if is_video:
                st.caption("Repeated appearances count once per detection per frame. No tracking.")
            if counts:
                st.table([{"Class":k,"Count":v} for k,v in counts.most_common()])
            else:
                st.info("No matches. Try lowering the confidence threshold.")
            st.download_button("Download result",content,"detection.mp4" if is_video else "detection.jpg",
                               mime="video/mp4" if is_video else "image/jpeg")


if __name__ == "__main__":
    main()
