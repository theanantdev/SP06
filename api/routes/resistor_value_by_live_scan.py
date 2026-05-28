from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from flask import Blueprint, jsonify, request
from ultralytics import YOLO

bp = Blueprint(
    "resistor_value_by_live_scan", __name__, url_prefix="/resistor-value-by-scan"
)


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


def format_resistance_value(resistance):
    try:
        resistance_value = float(resistance)
    except Exception:
        return f"{resistance} Ω"

    if resistance_value >= 1_000_000_000:
        return f"{resistance_value / 1_000_000_000:.2f} GΩ"
    if resistance_value >= 1_000_000:
        return f"{resistance_value / 1_000_000:.2f} MΩ"
    if resistance_value >= 1_000:
        return f"{resistance_value / 1_000:.2f} kΩ"
    return f"{round(resistance_value, 2)} Ω"


def match_color(bgr_value):
    measured = np.uint8([[np.clip(bgr_value, 0, 255)]])
    measured_lab = cv2.cvtColor(measured, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)

    min_diff = float("inf")
    best_color = "UNKNOWN"

    for color_name, ref_lab in _COLOR_BANDS_LAB.items():
        diff = float(np.linalg.norm(measured_lab - ref_lab))
        if diff < min_diff:
            min_diff = diff
            best_color = color_name

    if min_diff > 45.0:
        return "UNKNOWN"

    return best_color


def preprocess_crop(crop):
    if crop is None or crop.size == 0:
        return crop
    mean_bgr = np.mean(crop.reshape(-1, 3), axis=0)
    mean_gray = float(np.mean(mean_bgr)) if mean_bgr.size == 3 else 1.0
    scale = mean_gray / (mean_bgr + 1e-6)
    balanced = np.clip(crop * scale, 0, 255).astype(np.uint8)
    denoised = cv2.bilateralFilter(balanced, d=7, sigmaColor=60, sigmaSpace=60)

    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    return enhanced


def extract_band_color(band_img):
    if band_img is None or band_img.size == 0:
        return "UNKNOWN"
    h, w = band_img.shape[:2]
    y1, y2 = int(h * 0.2), int(h * 0.8)
    x1, x2 = int(w * 0.2), int(w * 0.8)
    core = band_img[y1:y2, x1:x2] if y2 > y1 and x2 > x1 else band_img
    lab = cv2.cvtColor(core, cv2.COLOR_BGR2LAB)
    median_lab = np.median(lab.reshape(-1, 3), axis=0)
    median_bgr = cv2.cvtColor(
        np.uint8([[np.clip(median_lab, 0, 255)]]), cv2.COLOR_LAB2BGR
    )[0, 0]

    return match_color(median_bgr)


def calculate_resistance(colors):
    if not colors:
        return "???"

    colors = [color for color in colors if color != "UNKNOWN"]
    if len(colors) < 3:
        return "???"

    if colors[0] in ["GOLD", "SILVER"]:
        colors = colors[::-1]

    try:
        if len(colors) == 3:
            value = (
                RESISTOR_TABLE[colors[0]]["sig"] * 10 + RESISTOR_TABLE[colors[1]]["sig"]
            ) * RESISTOR_TABLE[colors[2]]["mult"]
            return f"{format_resistance_value(value)} ±20.00%"
        if len(colors) == 4:
            value = (
                RESISTOR_TABLE[colors[0]]["sig"] * 10 + RESISTOR_TABLE[colors[1]]["sig"]
            ) * RESISTOR_TABLE[colors[2]]["mult"]
            tolerance = RESISTOR_TABLE[colors[3]]["tol"]
            return f"{format_resistance_value(value)} ±{tolerance:.2f}%"
        if len(colors) >= 5:
            value = (
                RESISTOR_TABLE[colors[0]]["sig"] * 100
                + RESISTOR_TABLE[colors[1]]["sig"] * 10
                + RESISTOR_TABLE[colors[2]]["sig"]
            ) * RESISTOR_TABLE[colors[3]]["mult"]
            tolerance = RESISTOR_TABLE[colors[4]]["tol"]
            return f"{format_resistance_value(value)} ±{tolerance:.2f}%"
    except (KeyError, TypeError):
        return "Invalid Color Sequence"

    return "???"


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_cropper_model() -> YOLO:
    model_path = (
        project_root()
        / "ml"
        / "runs"
        / "detect"
        / "resistor_pipeline"
        / "step1_cropper_model"
        / "weights"
        / "best.pt"
    )
    if not model_path.exists():
        raise FileNotFoundError(f"Cropper model not found: {model_path}")
    return YOLO(str(model_path))


@lru_cache(maxsize=1)
def load_band_model() -> YOLO:
    model_path = (
        project_root()
        / "ml"
        / "runs"
        / "segment"
        / "resistor_band_detector"
        / "color_band_prediction_model"
        / "weights"
        / "best.pt"
    )
    if not model_path.exists():
        raise FileNotFoundError(f"Band model not found: {model_path}")
    return YOLO(str(model_path))


def decode_frame(payload):
    if not isinstance(payload, str) or not payload:
        raise ValueError("frame is required as a base64 string.")

    image_data = payload.split(",", 1)[1] if "," in payload else payload

    try:
        raw_bytes = base64.b64decode(image_data)
    except Exception as exc:
        raise ValueError("frame is not valid base64 image data.") from exc

    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Unable to decode image frame.")
    return frame


def detect_resistor(frame):
    cropper_model = load_cropper_model()
    band_model = load_band_model()

    crop_results = cropper_model.predict(frame, device="mps", conf=0.5, verbose=False)
    crop_boxes = crop_results[0].boxes.xyxy.cpu().numpy()

    if len(crop_boxes) == 0:
        return {
            "status": "scanning",
            "message": "No resistor found yet.",
            "detected_colors": [],
        }

    cx1, cy1, cx2, cy2 = map(int, crop_boxes[0])
    pad = 15
    cx1, cy1 = max(0, cx1 - pad), max(0, cy1 - pad)
    cx2, cy2 = min(frame.shape[1], cx2 + pad), min(frame.shape[0], cy2 + pad)

    resistor_crop = frame[cy1:cy2, cx1:cx2]
    if resistor_crop.size == 0:
        return {
            "status": "scanning",
            "message": "Resistor crop was empty.",
            "detected_colors": [],
        }

    enhanced_crop = preprocess_crop(resistor_crop)
    band_results = band_model.predict(
        enhanced_crop, device="mps", conf=0.25, verbose=False
    )
    band_boxes = band_results[0].boxes.xyxy.cpu().numpy()

    bands = []
    for box in band_boxes:
        bx1, by1, bx2, by2 = map(int, box)
        bands.append({"box": (bx1, by1, bx2, by2), "center_x": (bx1 + bx2) // 2})

    bands = sorted(bands, key=lambda band: band["center_x"])
    detected_colors = []

    for band in bands:
        bx1, by1, bx2, by2 = band["box"]
        by1, by2 = max(0, by1), min(enhanced_crop.shape[0], by2)
        bx1, bx2 = max(0, bx1), min(enhanced_crop.shape[1], bx2)
        band_img = enhanced_crop[by1:by2, bx1:bx2]

        if band_img.size > 0:
            detected_colors.append(extract_band_color(band_img))

    if len(detected_colors) < 3:
        return {
            "status": "scanning",
            "message": "Detecting color bands...",
            "detected_colors": detected_colors,
        }

    resistor_value = calculate_resistance(detected_colors)

    return {
        "status": "ok",
        "detected_colors": detected_colors,
        "resistor_value": resistor_value,
        "crop_box": [cx1, cy1, cx2, cy2],
        "band_count": len(detected_colors),
    }


@bp.route("/", methods=["POST"])
def resistor_value_by_live_scan():
    data = request.get_json(silent=True) or {}
    frame_payload = data.get("frame") or data.get("image") or data.get("image_base64")

    try:
        frame = decode_frame(frame_payload)
        result = detect_resistor(frame)
    except FileNotFoundError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 500
    except ValueError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"status": "error", "error": f"Live scan failed: {exc}"}), 500

    return jsonify(result)
