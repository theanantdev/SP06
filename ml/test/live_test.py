import cv2
import numpy as np
from ultralytics import YOLO


def main():
    # 1. Load your trained model
    model_path = "runs/segment/resistor_band_detector/color_band_prediction_model/weights/best.pt"
    model = YOLO(model_path)

    # 2. Initialize the webcam
    # '0' is usually the built-in Mac webcam. If you use an external camera, try '1' or '2'.
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open the webcam.")
        return

    print("Starting live camera feed... Press 'q' to quit.")

    # 3. Continuous processing loop
    while True:
        # Read a single frame from the camera
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # 4. Run the AI Model on the current frame
        # verbose=False prevents the terminal from getting spammed with text every millisecond
        results = model.predict(frame, device="mps", conf=0.25, verbose=False)

        # Extract bounding boxes
        boxes = results[0].boxes.xyxy.cpu().numpy()

        bands = []
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            center_x = (x1 + x2) // 2
            bands.append({"box": (x1, y1, x2, y2), "center_x": center_x})

        # Sort the detected bands Left-to-Right
        bands = sorted(bands, key=lambda b: b["center_x"])

        # 5. Process and draw each band
        for i, band in enumerate(bands):
            x1, y1, x2, y2 = band["box"]

            # Ensure coordinates are within frame bounds to prevent crashing
            y1, y2 = max(0, y1), min(frame.shape[0], y2)
            x1, x2 = max(0, x1), min(frame.shape[1], x2)

            # Crop the band and calculate average color
            cropped_band = frame[y1:y2, x1:x2]

            # Only process if the crop is valid
            if cropped_band.size > 0:
                average_color_bgr = cv2.mean(cropped_band)[:3]
                avg_b, avg_g, avg_r = map(int, average_color_bgr)

                # Draw the bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Display the RGB values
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

        # 6. Display the live feed
        cv2.imshow("Live Resistor Scanner", frame)

        # 7. Exit condition: Press 'q' on your keyboard to close the window
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Clean up and release hardware
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
