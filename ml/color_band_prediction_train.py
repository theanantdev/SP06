import os
from ultralytics import YOLO
from roboflow import Roboflow

api_key = os.getenv("ROBOFLOW_API_KEY")


def main():
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("resistorai").project("band-detection")
    dataset = project.version(2).download("yolov8")
    yaml_path = os.path.join(dataset.location, "data.yaml")
    model = YOLO("yolov8n-seg.pt")
    print("Model loaded. Starting training...")
    results = model.train(
        data=yaml_path,
        epochs=100,
        imgsz=640,
        batch=64,
        workers=8,
        device="mps",
        project="resistor_band_detector",
        name="color_band_prediction_model",
    )

    print("Training complete! Model weights are saved.", results)


if __name__ == "__main__":
    main()
