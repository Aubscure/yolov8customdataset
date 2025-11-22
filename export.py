from ultralytics import YOLO
import os
import shutil

# Load your trained YOLOv8 model
model = YOLO('runs/detect/train3/weights/best.pt')

# Export to TFLite with int8 quantization using your custom dataset
model.export(
    format='tflite',
    imgsz=256,
    int8=True,
    data=r'C:\Users\aubre\OneDrive\Documents\My Docs\YOLO-Train&Export\datasets\now\data.yaml'
)

# Define source and target paths
source_path = r'runs/detect/train3/weights/best_saved_model/best_int8.tflite'
target_dir = r'outputs'
target_path = os.path.join(target_dir, 'yolov8n_int8.tflite')

# Ensure target directory exists
os.makedirs(target_dir, exist_ok=True)

# Move and rename the file
if os.path.exists(source_path):
    shutil.move(source_path, target_path)
    print(f"✅ Model exported and moved to:\n{target_path}")
else:
    print(f"❌ Exported file not found at:\n{source_path}")