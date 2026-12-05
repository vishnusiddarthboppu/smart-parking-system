# Smart Parking Occupancy & Vehicle Classification System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-MobileNetV2-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)

An end-to-end computer vision web application that detects empty and occupied parking bays directly from overhead camera imagery and classifies parked vehicles by type. Built with **YOLOv8**, **TensorFlow / Keras (MobileNetV2)**, **OpenCV**, and **Streamlit**.

---

## Table of Contents

1. [Problem Statement & Objectives](#problem-statement--objectives)
2. [Technologies & Tools Used](#technologies--tools-used)
3. [Dataset Details & Sources](#dataset-details--sources)
4. [Model Architecture & Working Process](#model-architecture--working-process)
5. [Project Folder Structure](#project-folder-structure)
6. [Installation & Setup](#installation--setup)
7. [Training & Running the Models](#training--running-the-models)
8. [Launching the Streamlit Application](#launching-the-streamlit-application)
9. [Screenshots](#screenshots)
10. [Results & Key Features](#results--key-features)
11. [Future Improvements](#future-improvements)

---

## Problem Statement & Objectives

### Problem Statement
Traditional smart parking lots rely on per-slot ground hardware (ultrasonic, infrared, or magnetic sensors) that is costly to install and maintain across large outdoor areas. Vision-based approaches that depend on manually mapped slot coordinates break whenever camera angles shift or when deployed on a new parking lot.

### Objectives
- **Automate Parking Occupancy Detection:** Train a custom YOLOv8 object detector on annotated overhead parking data to identify `space-empty` and `space-occupied` bays directly—without manual slot-coordinate mapping.
- **Classify Parked Vehicles:** Pair object detection with a dedicated TensorFlow/Keras CNN to classify cropped occupied bays into four vehicle categories (`Bus`, `Car`, `Motorcycle`, `Truck`).
- **Support Images & Videos:** Process both single images and video feeds with OpenCV overlays, HUD status counters, and configurable frame skipping for smooth CPU performance.
- **Provide an Interactive Dashboard:** Deploy the full pipeline in a Streamlit web app displaying live KPIs, vehicle-type distributions, and downloadable annotated outputs.

---

## Technologies & Tools Used

| Category | Technology / Tool | Purpose in Project |
|---|---|---|
| Programming Language | Python | Core application, training, and inference logic |
| Object Detection | Ultralytics YOLOv8 (`yolov8n`) | Fine-tuned detector for empty and occupied parking bays |
| Image Classification | TensorFlow / Keras (`MobileNetV2`) | Transfer-learning CNN for classifying cropped vehicles |
| Computer Vision & Video | OpenCV, NumPy | Image decoding, cropping, bounding-box/HUD rendering, video I/O |
| Web Dashboard | Streamlit, Pandas | Interactive UI, sidebar controls, KPI cards, bar chart, file downloads |
| Evaluation & Plotting | Scikit-learn, Matplotlib | Classification report (Precision, Recall, F1) and training curves |
| Development Environment | VS Code, Virtual Environment (`.venv`) | Local development, dependency isolation, and version control |

---

## Dataset Details & Sources

This project uses two publicly available annotated datasets:

1. **PKLot Dataset (Parking Occupancy Detection — YOLOv8)**
   - **Source:** [Roboflow Universe — PKLot Dataset](https://universe.roboflow.com/brad-dwyer/pklot-1tros/dataset/2) (originally from Universidade Federal do Paraná)
   - **Format:** Pre-annotated YOLOv8 format (`data.yaml` + `train/`, `valid/`, `test/` splits with normalized `.txt` bounding-box labels)
   - **Classes:** `space-empty` and `space-occupied`
   - **Coverage:** Overhead outdoor parking lot surveillance frames across sunny, cloudy, and rainy lighting conditions.

2. **Vehicle Type Recognition Dataset (Vehicle Classification — Keras CNN)**
   - **Source:** [Kaggle — Vehicle Type Recognition by Ashwin S](https://www.kaggle.com/datasets/kaggleashwin/vehicle-type-recognition)
   - **Format:** Image classification dataset organized by class folder, prepared into an 80/20 `train/` and `val/` split under `data/processed/vehicle_cls/`
   - **Classes (4):** `Bus`, `Car`, `Motorcycle`, `Truck`

---

## Model Architecture & Working Process

### End-to-End Inference Pipeline

```text
User Uploads Image (.jpg/.png) or Video (.mp4/.avi/.mov)
                         │
                         ▼
   Stage 1: Custom PKLot YOLOv8 (models/yolo/best.pt)
     ├── space-empty     ──► Draw Green Bounding Box
     └── space-occupied  ──► Draw Red Bounding Box + Crop Region (128x128 RGB)
                                         │
                                         ▼ (Optional toggle in Streamlit)
   Stage 2: MobileNetV2 CNN (models/cnn/vehicle_cnn.keras)
     └── Batched forward pass predicts vehicle class (Bus / Car / Motorcycle / Truck)
                         │
                         ▼
   Stage 3: OpenCV Rendering & Streamlit Analytics
     ├── Renders bounding boxes, class tags, and top HUD counter bar
     ├── Updates KPI cards (Total Slots, Occupied, Vacant, Occupancy %, Total Vehicles)
     └── Displays Vehicle Type bar chart + Downloadable annotated image/video
```

### Model Details
- **Stage 1 — Parking Slot Detector (`train_yolo.py`):**
  - Base model: `yolov8n.pt` (transfer learning on PKLot).
  - Configured for fast local CPU execution (`imgsz=416`, `batch=16`, `epochs=5`, `fraction=0.1`) and easily scalable by increasing `epochs`, `imgsz`, and `fraction` on GPU hardware.
  - Exports the highest-performing checkpoint automatically to `models/yolo/best.pt`.
- **Stage 2 — Vehicle Classifier (`train_cnn.py`):**
  - Backbone: ImageNet-pretrained `MobileNetV2` (`include_top=False`, frozen weights).
  - Built-in preprocessing & augmentation: `RandomFlip("horizontal")`, `RandomRotation(0.15)`, `RandomZoom(0.15)`, and `Rescaling(1/127.5, offset=-1.0)` inside the model graph.
  - Classification head: `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(128, activation="relu")` → `Dense(4, activation="softmax")`.
  - Training callbacks: `ModelCheckpoint` (saves best validation accuracy to `models/cnn/vehicle_cnn.keras`) and `EarlyStopping` (`patience=4`, restores best weights).
  - Batched inference: During runtime, all occupied parking crops from a frame are stacked into a single NumPy batch for faster CPU classification.

---

## Project Folder Structure

```text
smart_parking_system/
├── data/
│   ├── raw/                         # Local only (gitignored): PKLot & raw Kaggle images
│   ├── processed/                   # Local only (gitignored): 80/20 train/val CNN split
│   └── test_media/
│       ├── images/
│       │   ├── parking_sample_1.jpg
│       │   ├── parking_sample_2.jpg
│       │   ├── parking_sample_3.jpg
│       │   ├── parking_sample_4.jpg
│       │   └── parking_sample_5.jpg
│       └── sample_parking.mp4
├── models/
│   ├── cnn/
│   │   ├── class_names.json         # Saved class label mapping
│   │   ├── training_history.png     # Accuracy & loss training curves
│   │   └── vehicle_cnn.keras        # Trained MobileNetV2 classifier
│   └── yolo/
│       └── best.pt                  # Trained PKLot YOLOv8 detector
├── .gitignore
├── README.md
├── app.py                           # Streamlit dashboard & OpenCV inference app
├── requirements.txt                 # Python dependencies
├── train_cnn.py                     # MobileNetV2 CNN training & evaluation script
└── train_yolo.py                    # YOLOv8 PKLot training, evaluation & test script
```

---

## Installation & Setup

### Prerequisites
- Python 3.10 or higher
- Git & VS Code (recommended)

### Step-by-Step Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<vishnusiddarthboppu>/smart_parking_system.git
   cd smart_parking_system
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     source .venv/bin/activate
     ```

4. **Install all required packages:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## Training & Running the Models

Pre-trained project weights (`models/yolo/best.pt` and `models/cnn/vehicle_cnn.keras`) are already stored in `models/`, so you can launch the Streamlit app immediately. To retrain either model from scratch:

### 1. Train & Test YOLOv8 (Parking Slot Detector)
Extract the Roboflow PKLot YOLOv8 dataset into `data/raw/pklot/` (containing `data.yaml`, `train/`, `valid/`, and `test/`), then run:

```bash
python train_yolo.py
```

**What this generates:**
- `models/yolo/best.pt` — best trained YOLOv8 checkpoint.
- `runs/pklot_yolo/` — validation metrics (`Precision`, `Recall`, `mAP@50`, `mAP@50-95`), confusion matrix, and training curves.
- `runs/pklot_test/` — visual prediction tested on an unseen image from `test/images/`.

### 2. Train & Evaluate the Keras CNN (Vehicle Classifier)
Ensure the prepared `train/` and `val/` class folders (`Bus`, `Car`, `Motorcycle`, `Truck`) exist inside `data/processed/vehicle_cls/`, then run:

```bash
python train_cnn.py
```

**What this generates:**
- `models/cnn/vehicle_cnn.keras` — best CNN weights by validation accuracy.
- `models/cnn/class_names.json` — ordered list of class names for inference.
- `models/cnn/training_history.png` — training vs. validation accuracy and loss curves.
- Terminal classification report showing per-class Precision, Recall, and F1-Score.

---

## Launching the Streamlit Application

Start the local web dashboard from the project root directory:

```bash
streamlit run app.py
```

Open your browser to **`http://localhost:8501`**.

### Using the Dashboard
- **Sidebar Controls:**
  - **YOLOv8 Confidence Threshold (`0.10` – `0.80`):** Adjust detection sensitivity in real time.
  - **Classify Vehicles with Keras CNN:** Toggle between Two-Stage Mode (`YOLOv8 + Keras CNN`) and Fast Occupancy Mode (`YOLOv8 Only`).
  - **Video Frame Skip (`1` – `10`):** Run inference every *N* frames to maintain fast CPU video processing.
- **Image Mode:** Upload a `.jpg`, `.jpeg`, or `.png` parking image to view KPI cards, annotated bounding boxes, vehicle class breakdown, and download `parking_result.jpg`.
- **Video Mode:** Upload an `.mp4`, `.avi`, or `.mov` video and click **Analyze Video** to watch live frame-by-frame occupancy updates, progress tracking, final vehicle breakdown, and download `annotated_parking.mp4`.

---


## Key Features

### Implemented Features
- **Zero Manual Slot Calibration:** Directly detects occupied and vacant bays on unseen overhead parking lots without drawing manual ROI polygons.
- **Two-Stage Deep Learning Pipeline:** Integrates PyTorch-based Ultralytics YOLOv8 with TensorFlow/Keras MobileNetV2 cleanly in a single workflow.
- **Cached Model Loading:** Uses `@st.cache_resource` in Streamlit to load both deep learning models once per session for responsive slider updates.
- **Batched CNN Inference & Frame Skipping:** Reduces CPU latency by batching occupied bay crops per frame and skipping intermediate video frames.
- **Downloadable Visual Reports:** Exports annotated `.jpg` images and `.mp4` videos with embedded OpenCV HUD counters.



## Future Improvements

- **Address Overhead Domain Shift:** Fine-tune the Keras CNN using top-down / aerial vehicle crops so classification accuracy improves further on steep overhead CCTV angles.
- **Full-Dataset GPU Training:** Train `train_yolo.py` on 100% of PKLot (`fraction=1.0`, `imgsz=640`, `epochs=25+`) on a GPU for higher recall on tightly packed or distant bays.
- **Multi-Object Tracking & Dwell Time:** Integrate trackers such as **ByteTrack** or **DeepSORT** to assign persistent vehicle IDs and calculate parking duration per bay.
- **Live CCTV / RTSP Stream Support:** Extend video input to handle live IP camera streams with persistent occupancy logging to a database.
- **Edge Deployment Optimization:** Export trained models to **ONNX** or **TensorRT** for lower-latency inference on edge devices like Raspberry Pi or NVIDIA Jetson.