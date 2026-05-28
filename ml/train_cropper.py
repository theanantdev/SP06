import os
from ultralytics import YOLO
from roboflow import Roboflow


def main():
    # 1. Authenticate with Roboflow
    rf = Roboflow(api_key="PGFNhinNKAhNDOwfVUhx")

    # 2. Target the 'detection_res' dataset you currently have open
    # Workspace: hhh-3l49s | Project: detection_res-hjahe
    project = rf.workspace("hhh-3l49s").project("detection_res-hjahe")

    # Download Version 1 in YOLOv8 format
    dataset = project.version(1).download("yolov8")
    yaml_path = os.path.join(dataset.location, "data.yaml")

    # 3. Load the YOLOv8 Nano Object Detection model
    # We use 'yolov8n.pt' (Object Detection) because we only need a fast
    # bounding box to crop the image, not the complex pixel masks!
    model = YOLO("yolov8n.pt")

    # 4. M4 Pro Optimized Training Execution
    print("Launching Apple Silicon training for the Resistor Cropper...")
    results = model.train(
        data=yaml_path,
        epochs=50,  # 50 epochs is plenty for finding a single large object
        imgsz=640,
        batch=64,  # Maximizing your 48GB unified RAM
        workers=8,  # Utilizing M4 Pro performance cores
        device="mps",  # Hardware acceleration
        project="resistor_pipeline",
        name="step1_cropper_model",
    )

    print("Cropper Training complete! Model weights saved.", results)


if __name__ == "__main__":
    main()
