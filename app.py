"""
Smart Parking Occupancy & Vehicle Classification Dashboard
Combines:
  - Custom PKLot YOLOv8 (models/yolo/best.pt) -> Detects empty & occupied slots
  - Trained Keras CNN (models/cnn/vehicle_cnn.keras) -> Classifies occupied vehicles
Run from the project root:
    streamlit run app.py
"""

import os
os.environ["KERAS_BACKEND"] = "torch"

import json
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import keras
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

YOLO_PATH = Path("models/yolo/best.pt")
CNN_PATH = Path("models/cnn/vehicle_cnn.keras")
CLASSES_PATH = Path("models/cnn/class_names.json")
CNN_IMG_SIZE = (128, 128)

st.set_page_config(page_title="Smart Parking System", page_icon="🅿️", layout="wide")


@st.cache_resource(show_spinner="Loading YOLOv8 and Keras CNN models...")
def load_models():
    if not YOLO_PATH.exists():
        return None, None, []

    yolo = YOLO(str(YOLO_PATH))
    cnn, class_names = None, []
    if CNN_PATH.exists() and CLASSES_PATH.exists():
        cnn = keras.models.load_model(str(CNN_PATH), compile=False)
        class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    return yolo, cnn, class_names


def analyze_frame(frame_bgr, yolo, cnn, class_names, conf_thresh, use_cnn):
    """Detect slots with YOLOv8, classify occupied bays with CNN, and draw overlays."""
    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]

    results = yolo.predict(frame_bgr, conf=conf_thresh, verbose=False)[0]
    boxes = results.boxes

    occupied_boxes, vacant_boxes = [], []
    if boxes is not None:
        for box in boxes:
            cls_id = int(box.cls[0].item())
            name = str(yolo.names[cls_id]).lower()
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if "occupied" in name or ("empty" not in name and cls_id == 1):
                occupied_boxes.append((x1, y1, x2, y2))
            else:
                vacant_boxes.append((x1, y1, x2, y2))

    # Classify all occupied bays in one fast batched CNN pass
    vehicle_labels = ["Vehicle"] * len(occupied_boxes)
    if use_cnn and cnn is not None and occupied_boxes:
        crops, valid_idxs = [], []
        for idx, (x1, y1, x2, y2) in enumerate(occupied_boxes):
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size > 0 and crop.shape[0] >= 10 and crop.shape[1] >= 10:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                crops.append(cv2.resize(rgb, CNN_IMG_SIZE).astype(np.float32))
                valid_idxs.append(idx)

        if crops:
            preds = cnn.predict(np.stack(crops), verbose=0)
            for idx, prob in zip(valid_idxs, preds):
                vehicle_labels[idx] = class_names[int(np.argmax(prob))]

    # Draw vacant slots (Green)
    for x1, y1, x2, y2 in vacant_boxes:
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (50, 205, 50), 2)

    # Draw occupied slots (Red) + vehicle class tag
    for (x1, y1, x2, y2), label in zip(occupied_boxes, vehicle_labels):
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (45, 45, 235), 2)
        tag = label if (use_cnn and cnn is not None) else "Occupied"
        cv2.putText(
            annotated, tag, (x1, max(16, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
        )

    occ_count = len(occupied_boxes)
    vac_count = len(vacant_boxes)
    total_slots = occ_count + vac_count
    occ_pct = round((occ_count / total_slots) * 100, 1) if total_slots else 0.0

    # Top HUD bar
    cv2.rectangle(annotated, (0, 0), (w, 34), (20, 20, 20), -1)
    hud = f"Occupied: {occ_count} | Vacant: {vac_count} | Occupancy: {occ_pct}% | Vehicles: {occ_count}"
    cv2.putText(annotated, hud, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    stats = {
        "total_slots": total_slots,
        "occupied": occ_count,
        "vacant": vac_count,
        "occupancy_pct": occ_pct,
        "vehicle_counts": dict(Counter(vehicle_labels)),
    }
    return annotated, stats


def show_metrics(stats):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Slots", stats["total_slots"], border=True)
    c2.metric("Occupied", stats["occupied"], border=True)
    c3.metric("Vacant", stats["vacant"], border=True)
    c4.metric("Occupancy %", f"{stats['occupancy_pct']}%", border=True)
    c5.metric("Total Vehicles", stats["occupied"], border=True)


def show_vehicle_breakdown(stats, cnn_active):
    if cnn_active and stats["vehicle_counts"]:
        st.subheader("Detected Vehicle Types (Keras CNN)")
        df = pd.DataFrame(
            [{"Vehicle Type": k, "Count": v} for k, v in sorted(stats["vehicle_counts"].items())]
        ).set_index("Vehicle Type")
        col1, col2 = st.columns([1.4, 1])
        col1.bar_chart(df, width="stretch")
        col2.dataframe(df, width="stretch")


# ---------------------------------------------------------------------------
# Main Streamlit UI
# ---------------------------------------------------------------------------
st.title("Smart Parking Occupancy & Vehicle Classification")
st.caption("Custom YOLOv8 (PKLot Annotated Dataset) + TensorFlow/Keras CNN + OpenCV")

yolo, cnn, class_names = load_models()
if yolo is None:
    st.error("Trained model `models/yolo/best.pt` not found. Run `python train_yolo.py` first.")
    st.stop()

# Sidebar controls
st.sidebar.header("Settings")
conf_thresh = st.sidebar.slider("YOLOv8 Confidence Threshold", 0.10, 0.80, 0.25, 0.05)
use_cnn = st.sidebar.checkbox("Classify Vehicles with Keras CNN", value=(cnn is not None), disabled=(cnn is None))
frame_skip = st.sidebar.slider("Video Frame Skip (CPU Speed)", 1, 10, 5, 1)

if cnn is None:
    st.sidebar.warning("`models/cnn/vehicle_cnn.keras` not found — running YOLOv8 occupancy only.")

mode = st.radio("Choose Input Type", ["Image", "Video"], horizontal=True)

if mode == "Image":
    uploaded = st.file_uploader("Upload a parking lot image", type=["jpg", "jpeg", "png"])
    if uploaded:
        raw = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
        frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)

        annotated, stats = analyze_frame(frame, yolo, cnn, class_names, conf_thresh, use_cnn)
        show_metrics(stats)
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Detection Output", width="stretch")
        show_vehicle_breakdown(stats, use_cnn and cnn is not None)

        ok, jpg = cv2.imencode(".jpg", annotated)
        if ok:
            st.download_button("Download Annotated Image", jpg.tobytes(), "parking_result.jpg", "image/jpeg")

else:
    uploaded = st.file_uploader("Upload a parking lot video", type=["mp4", "avi", "mov"])
    if uploaded and st.button("Analyze Video", type="primary"):
        kpi_slot = st.empty()
        progress = st.progress(0.0, text="Processing video...")
        frame_slot = st.empty()

        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / uploaded.name
            out_path = Path(tmp) / "annotated_parking.mp4"
            in_path.write_bytes(uploaded.getvalue())

            cap = cv2.VideoCapture(str(in_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            idx, last_frame, last_stats = 0, None, None

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % frame_skip == 0 or last_frame is None:
                    last_frame, last_stats = analyze_frame(frame, yolo, cnn, class_names, conf_thresh, use_cnn)
                    frame_slot.image(cv2.cvtColor(last_frame, cv2.COLOR_BGR2RGB), width="stretch")
                    with kpi_slot.container():
                        show_metrics(last_stats)
                writer.write(last_frame)
                idx += 1
                progress.progress(min(idx / total_frames, 1.0), text=f"Frame {idx} / {total_frames}")

            cap.release()
            writer.release()
            st.session_state["video_bytes"] = out_path.read_bytes()
            st.session_state["last_stats"] = last_stats

        progress.progress(1.0, text="Video analysis complete!")

    if "video_bytes" in st.session_state:
        show_vehicle_breakdown(st.session_state["last_stats"], use_cnn and cnn is not None)
        st.download_button(
            "Download Annotated Video (.mp4)",
            st.session_state["video_bytes"],
            "annotated_parking.mp4",
            "video/mp4",
        )
