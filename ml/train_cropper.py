import os
from ultralytics import YOLO
from roboflow import Roboflow


def main():
    api_key = os.getenv("ROBOFLOW_API_KEY")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("hhh-3l49s").project("detection_res-hjahe")
    dataset = project.version(1).download("yolov8")
    yaml_path = os.path.join(dataset.location, "data.yaml")
    model = YOLO("yolov8n.pt")
    print("Training cropper model...")
    results = model.train(
        data=yaml_path,
        epochs=50,
        imgsz=640,
        batch=64,
        workers=8,
        device="mps",
        project="resistor_pipeline",
        name="step1_cropper_model",
    )

    print("Cropper Training complete! Model weights saved.", results)


if __name__ == "__main__":
    main()
