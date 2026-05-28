import cv2
import numpy as np
from ultralytics import YOLO

# --- 1. REFERENCE DICTIONARIES (Empirical LAB values) ---
COLOR_BANDS = {
    "BLACK": (45, 45, 45),
    "BROWN": (65, 55, 75),
    "RED": (55, 45, 110),
    "ORANGE": (50, 100, 175),
    "YELLOW": (55, 145, 170),
    "GREEN": (70, 120, 60),
    "BLUE": (150, 100, 50),
    "VIOLET": (100, 65, 100),
    "GREY": (140, 140, 140),
    "WHITE": (220, 220, 220),
    "GOLD": (90, 133, 156),
    "SILVER": (140, 143, 105),
}

# Pre-compute LAB space references for fast distance calculation
_COLOR_BANDS_LAB = {}
for name, bgr in COLOR_BANDS.items():
    arr = np.uint8([[list(bgr)]])
    _COLOR_BANDS_LAB[name] = cv2.cvtColor(arr, cv2.COLOR_BGR2LAB)[0, 0].astype(
        np.float32
    )

RESISTOR_TABLE = {
    "PINK": {"sig": None, "mult": 0.001, "tol": None, "temp": None},
    "SILVER": {"sig": None, "mult": 0.01, "tol": 10.0, "temp": None},
    "GOLD": {"sig": None, "mult": 0.1, "tol": 5.0, "temp": None},
    "BLACK": {"sig": 0, "mult": 1, "tol": None, "temp": 250},
    "BROWN": {"sig": 1, "mult": 10, "tol": 1.0, "temp": 100},
    "RED": {"sig": 2, "mult": 100, "tol": 2.0, "temp": 50},
    "ORANGE": {"sig": 3, "mult": 1000, "tol": 0.05, "temp": 15},
    "YELLOW": {"sig": 4, "mult": 10000, "tol": 0.02, "temp": 25},
    "GREEN": {"sig": 5, "mult": 100000, "tol": 0.5, "temp": 20},
    "BLUE": {"sig": 6, "mult": 1000000, "tol": 0.25, "temp": 10},
    "VIOLET": {"sig": 7, "mult": 10000000, "tol": 0.1, "temp": 5},
    "GREY": {"sig": 8, "mult": 100000000, "tol": 0.01, "temp": 1},
    "WHITE": {"sig": 9, "mult": 1000000000, "tol": None, "temp": None},
}

# --- 2. CORE FUNCTIONS ---


def format_resistance_value(resistance):
    try:
        r = float(resistance)
    except Exception:
        return f"{resistance} Ω"

    if r >= 1_000_000_000:
        return f"{r/1_000_000_000:.2f} GΩ"
    if r >= 1_000_000:
        return f"{r/1_000_000:.2f} MΩ"
    if r >= 1_000:
        return f"{r/1_000:.2f} kΩ"
    return f"{round(r, 2)} Ω"


def match_color(bgr_value):
    """Strictly uses LAB color distance with empirical reference values."""
    meas = np.uint8([[np.clip(bgr_value, 0, 255)]])
    meas_lab = cv2.cvtColor(meas, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)

    min_diff = float("inf")
    best_color = "UNKNOWN"

    for color_name, ref_lab in _COLOR_BANDS_LAB.items():
        diff = float(np.linalg.norm(meas_lab - ref_lab))
        if diff < min_diff:
            min_diff = diff
            best_color = color_name

    if min_diff > 45.0:
        return "UNKNOWN"

    return best_color


def calculate_resistance(colors):
    if not colors:
        return "???"

    colors = [c for c in colors if c != "UNKNOWN"]
    if len(colors) < 3:
        return "???"

    # Re-orient if the algorithm read the bands backwards (Tolerance band first)
    if colors[0] in ["GOLD", "SILVER"]:
        colors = colors[::-1]

    try:
        if len(colors) == 3:
            val = (
                RESISTOR_TABLE[colors[0]]["sig"] * 10 + RESISTOR_TABLE[colors[1]]["sig"]
            ) * RESISTOR_TABLE[colors[2]]["mult"]
            return f"{format_resistance_value(val)} ±20.00%"
        elif len(colors) == 4:
            val = (
                RESISTOR_TABLE[colors[0]]["sig"] * 10 + RESISTOR_TABLE[colors[1]]["sig"]
            ) * RESISTOR_TABLE[colors[2]]["mult"]
            tol = RESISTOR_TABLE[colors[3]]["tol"]
            return f"{format_resistance_value(val)} ±{tol:.2f}%"
        elif len(colors) >= 5:
            val = (
                RESISTOR_TABLE[colors[0]]["sig"] * 100
                + RESISTOR_TABLE[colors[1]]["sig"] * 10
                + RESISTOR_TABLE[colors[2]]["sig"]
            ) * RESISTOR_TABLE[colors[3]]["mult"]
            tol = RESISTOR_TABLE[colors[4]]["tol"]
            return f"{format_resistance_value(val)} ±{tol:.2f}%"
    except (KeyError, TypeError):
        return "Invalid Color Sequence"


# --- 3. MAIN PIPELINE ---


def main():
    print("Loading models into Apple Metal Performance Shaders...")

    cropper_model = YOLO(
        "/Users/anantkumar/Desktop/Project/sp06/ml/runs/detect/resistor_pipeline/step1_cropper_model/weights/best.pt"
    )
    band_model = YOLO(
        "runs/segment/resistor_band_detector/color_band_prediction_model/weights/best.pt"
    )

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open the webcam.")
        return

    print("Pipeline Ready! Starting live scan... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # High confidence for the body cropper
        crop_results = cropper_model.predict(
            frame, device="mps", conf=0.5, verbose=False
        )
        crop_boxes = crop_results[0].boxes.xyxy.cpu().numpy()

        if len(crop_boxes) > 0:
            cx1, cy1, cx2, cy2 = map(int, crop_boxes[0])

            pad = 15
            cx1, cy1 = max(0, cx1 - pad), max(0, cy1 - pad)
            cx2, cy2 = min(frame.shape[1], cx2 + pad), min(frame.shape[0], cy2 + pad)

            resistor_crop = frame[cy1:cy2, cx1:cx2]

            # Draw the main body box
            cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (255, 0, 0), 2)

            if resistor_crop.size > 0:
                # --- IMAGE ENHANCEMENT ---
                # Apply bilateral filter to smooth out noise but preserve the sharp edges of the bands
                enhanced_crop = cv2.bilateralFilter(
                    resistor_crop, d=5, sigmaColor=45, sigmaSpace=45
                )

                # Feed the enhanced crop to the band model
                band_results = band_model.predict(
                    enhanced_crop, device="mps", conf=0.25, verbose=False
                )
                band_boxes = band_results[0].boxes.xyxy.cpu().numpy()

                bands = []
                for box in band_boxes:
                    bx1, by1, bx2, by2 = map(int, box)
                    bands.append(
                        {"box": (bx1, by1, bx2, by2), "center_x": (bx1 + bx2) // 2}
                    )

                # Sort bands Left-to-Right
                bands = sorted(bands, key=lambda b: b["center_x"])

                detected_colors = []

                for i, band in enumerate(bands):
                    bx1, by1, bx2, by2 = band["box"]

                    by1, by2 = max(0, by1), min(enhanced_crop.shape[0], by2)
                    bx1, bx2 = max(0, bx1), min(enhanced_crop.shape[1], bx2)

                    band_img = enhanced_crop[by1:by2, bx1:bx2]

                    if band_img.size > 0:
                        # --- GLARE REJECTION ---
                        # Use median instead of mean to ignore the bright white reflection lines
                        # running down the cylinder.
                        median_color_bgr = np.median(band_img.reshape(-1, 3), axis=0)

                        # Match the color
                        color_name = match_color(median_color_bgr)
                        detected_colors.append(color_name)

                        # Draw band boxes on the main frame
                        abs_x1, abs_y1 = cx1 + bx1, cy1 + by1
                        abs_x2, abs_y2 = cx1 + bx2, cy1 + by2

                        cv2.rectangle(
                            frame, (abs_x1, abs_y1), (abs_x2, abs_y2), (0, 255, 0), 2
                        )

                        # Display the assigned color name below the band
                        text_y_position = abs_y2 + 20 + (i * 15)
                        cv2.putText(
                            frame,
                            color_name,
                            (abs_x1 - 10, text_y_position),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (0, 255, 0),
                            2,
                        )

                # --- CALCULATE AND DISPLAY FINAL VALUE ---
                if len(detected_colors) >= 3:
                    final_value = calculate_resistance(detected_colors)

                    # Display the final Ohms value above the resistor body
                    cv2.putText(
                        frame,
                        final_value,
                        (cx1, cy1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2,
                    )

        cv2.imshow("Ultimate Resistor Scanner Pipeline", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
