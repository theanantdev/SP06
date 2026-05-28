import cv2
import numpy as np
from ultralytics import YOLO


def main():
    model_path = "runs/segment/resistor_band_detector/color_band_prediction_model/weights/best.pt"
    model = YOLO(model_path)
    image_path = "ml/img.jpeg"
    frame = cv2.imread(image_path)

    if frame is None:
        print("Error: Could not read image.")
        return
    results = model.predict(frame, device="mps", conf=0.5)
    boxes = results[0].boxes.xyxy.cpu().numpy()

    bands = []
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        center_x = (x1 + x2) // 2
        bands.append({"box": (x1, y1, x2, y2), "center_x": center_x})
    bands = sorted(bands, key=lambda b: b["center_x"])

    print(f"Detected {len(bands)} color bands.")
    for i, band in enumerate(bands):
        x1, y1, x2, y2 = band["box"]
        cropped_band = frame[y1:y2, x1:x2]
        average_color_bgr = cv2.mean(cropped_band)[:3]
        avg_b, avg_g, avg_r = map(int, average_color_bgr)

        print(f"Band {i+1} (L-to-R) - RGB: ({avg_r}, {avg_g}, {avg_b})")
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        color_text = f"B{i+1}: R{avg_r} G{avg_g} B{avg_b}"
        cv2.putText(
            frame,
            color_text,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )
    cv2.imshow("Resistor Color Scanner", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
