"""
Train, evaluate, test, and save YOLOv8 directly on the annotated PKLot dataset.
Run from project root:
    python train_yolo.py
"""

from pathlib import Path
import shutil
from ultralytics import YOLO

# 1. Auto-locate data.yaml inside data/raw/pklot/
yaml_path = next(Path("data/raw/pklot").rglob("data.yaml"), None)
if yaml_path is None:
    raise FileNotFoundError("Could not find data.yaml inside data/raw/pklot/")
print(f"Using annotated dataset: {yaml_path}")

# 2. Train YOLOv8 directly on PKLot (no preprocessing or subset script needed)
model = YOLO("yolov8n.pt")
results = model.train(
    data=str(yaml_path.resolve()),
    epochs=5,        # Fast local CPU run (~10 mins); increase to 25 on a GPU
    imgsz=416,       # Faster than 640 on CPU with strong parking-slot accuracy
    batch=16,
    fraction=0.1,    # Automatically trains on 10% of PKLot (~860 images)
    project="runs",
    name="pklot_yolo",
    exist_ok=True,
)

# 3. Save the best trained checkpoint to models/yolo/best.pt
best_pt = Path(results.save_dir) / "weights" / "best.pt"
Path("models/yolo").mkdir(parents=True, exist_ok=True)
shutil.copy2(best_pt, "models/yolo/best.pt")
print("\nSaved trained model to: models/yolo/best.pt")

# 4. Test the trained model on 1 unseen image from the PKLot test split
test_dir = yaml_path.parent / "test" / "images"
test_imgs = [p for p in test_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}] if test_dir.exists() else []

if test_imgs:
    best_model = YOLO("models/yolo/best.pt")
    best_model.predict(
        source=str(test_imgs[0]),
        conf=0.25,
        save=True,
        project="runs",
        name="pklot_test",
        exist_ok=True,
    )
    print(f"Saved visual test prediction to: runs/pklot_test/{test_imgs[0].name}")