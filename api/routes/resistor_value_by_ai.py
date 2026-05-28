from __future__ import annotations

import base64
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlrequest

import cv2
import numpy as np
from flask import Blueprint, jsonify, request
from ultralytics import YOLO

bp = Blueprint("resistor_value_by_ai", __name__, url_prefix="/resistor-value-by-ai")


DIGIT_VALUES = {
    "black": 0,
    "brown": 1,
    "red": 2,
    "orange": 3,
    "yellow": 4,
    "green": 5,
    "blue": 6,
    "violet": 7,
    "gray": 8,
    "grey": 8,
    "white": 9,
}

MULTIPLIER_VALUES = {
    "black": 1,
    "brown": 10,
    "red": 100,
    "orange": 1_000,
    "yellow": 10_000,
    "green": 100_000,
    "blue": 1_000_000,
    "violet": 10_000_000,
    "gray": 100_000_000,
    "grey": 100_000_000,
    "white": 1_000_000_000,
    "gold": 0.1,
    "silver": 0.01,
}

TOLERANCE_VALUES = {
    "brown": 1.0,
    "red": 2.0,
    "green": 0.5,
    "blue": 0.25,
    "violet": 0.1,
    "gray": 0.05,
    "grey": 0.05,
    "gold": 5.0,
    "silver": 10.0,
}

TEMPCO_VALUES = {
    "black": 250,
    "brown": 100,
    "red": 50,
    "orange": 15,
    "yellow": 25,
    "blue": 10,
    "violet": 5,
    "white": 1,
}


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _format_ohms(value_ohm):
    try:
        resistance_value = float(value_ohm)
    except Exception:
        return f"{value_ohm} Ω"

    if resistance_value >= 1_000_000_000:
        return f"{resistance_value / 1_000_000_000:.2f} GΩ"
    if resistance_value >= 1_000_000:
        return f"{resistance_value / 1_000_000:.2f} MΩ"
    if resistance_value >= 1_000:
        return f"{resistance_value / 1_000:.2f} kΩ"
    return f"{round(resistance_value, 2)} Ω"


def _normalize_color(color):
    if not isinstance(color, str):
        raise ValueError("Each color band must be a string.")
    return color.strip().lower()


def _normalize_color_list(color_bands):
    if not isinstance(color_bands, list):
        raise ValueError("color_bands must be a list.")
    return [_normalize_color(color) for color in color_bands]


def _calculate_value(color_bands):
    if len(color_bands) not in (3, 4, 5, 6):
        raise ValueError("A resistor must have between 3 and 6 bands.")

    if len(color_bands) in (3, 4):
        first_digits = color_bands[:2]
        multiplier_color = color_bands[2]
        tolerance_color = color_bands[3] if len(color_bands) == 4 else None
    else:
        first_digits = color_bands[:3]
        multiplier_color = color_bands[3]
        tolerance_color = color_bands[4]

    if any(color not in DIGIT_VALUES for color in first_digits):
        raise ValueError("Invalid significant digit color.")

    if multiplier_color not in MULTIPLIER_VALUES:
        raise ValueError("Invalid multiplier color.")

    significant = int("".join(str(DIGIT_VALUES[color]) for color in first_digits))
    value_ohm = significant * MULTIPLIER_VALUES[multiplier_color]

    tolerance_percent = (
        20.0 if len(color_bands) == 3 else TOLERANCE_VALUES.get(tolerance_color)
    )
    if tolerance_percent is None:
        raise ValueError("Invalid tolerance color.")

    result = {
        "value_ohm": value_ohm,
        "value_human": _format_ohms(value_ohm),
        "tolerance_percent": tolerance_percent,
    }

    if len(color_bands) == 6:
        tempco_color = color_bands[5]
        if tempco_color not in TEMPCO_VALUES:
            raise ValueError("Invalid temperature coefficient color.")
        result["temp_coefficient_ppm_per_c"] = TEMPCO_VALUES[tempco_color]

    return result


def _model_path(*parts: str) -> Path:
    return project_root().joinpath(*parts)


@lru_cache(maxsize=1)
def load_cropper_model() -> YOLO:
    model_path = _model_path(
        "ml",
        "runs",
        "detect",
        "resistor_pipeline",
        "step1_cropper_model",
        "weights",
        "best.pt",
    )
    if not model_path.exists():
        raise FileNotFoundError(f"Cropper model not found: {model_path}")
    return YOLO(str(model_path))


@lru_cache(maxsize=1)
def load_band_model() -> YOLO:
    model_path = _model_path(
        "ml",
        "runs",
        "segment",
        "resistor_band_detector",
        "color_band_prediction_model",
        "weights",
        "best.pt",
    )
    if not model_path.exists():
        raise FileNotFoundError(f"Band model not found: {model_path}")
    return YOLO(str(model_path))


def decode_image(payload):
    if not isinstance(payload, str) or not payload:
        raise ValueError("image is required as a base64 string.")

    image_data = payload.split(",", 1)[1] if "," in payload else payload
    try:
        raw_bytes = base64.b64decode(image_data)
    except Exception as exc:
        raise ValueError("image is not valid base64 data.") from exc

    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Unable to decode image.")
    return frame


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


def extract_band_color(band_img, ref_labs):
    if band_img is None or band_img.size == 0:
        return "UNKNOWN", float("inf")

    h, w = band_img.shape[:2]
    y1, y2 = int(h * 0.2), int(h * 0.8)
    x1, x2 = int(w * 0.2), int(w * 0.8)
    core = band_img[y1:y2, x1:x2] if y2 > y1 and x2 > x1 else band_img

    lab = cv2.cvtColor(core, cv2.COLOR_BGR2LAB)
    median_lab = np.median(lab.reshape(-1, 3), axis=0)

    best_color = "UNKNOWN"
    min_diff = float("inf")
    for color_name, ref_lab in ref_labs.items():
        diff = float(np.linalg.norm(median_lab - ref_lab))
        if diff < min_diff:
            min_diff = diff
            best_color = color_name

    return best_color, min_diff


def crop_resistor(frame):
    cropper = load_cropper_model()
    crop_results = cropper.predict(frame, device="mps", conf=0.5, verbose=False)
    crop_boxes = crop_results[0].boxes.xyxy.cpu().numpy()

    if len(crop_boxes) == 0:
        return None, None

    x1, y1, x2, y2 = map(int, crop_boxes[0])
    pad = 15
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(frame.shape[1], x2 + pad), min(frame.shape[0], y2 + pad)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None, None

    return crop, [x1, y1, x2, y2]


def build_annotated_crop(crop):
    band_model = load_band_model()
    enhanced_crop = preprocess_crop(crop)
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
    annotated = crop.copy()

    ref_labs = {}
    for color_name, ref_bgr in {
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
    }.items():
        ref_arr = np.uint8([[list(ref_bgr)]])
        ref_labs[color_name] = cv2.cvtColor(ref_arr, cv2.COLOR_BGR2LAB)[0, 0].astype(
            np.float32
        )

    for index, band in enumerate(bands):
        bx1, by1, bx2, by2 = band["box"]
        by1, by2 = max(0, by1), min(enhanced_crop.shape[0], by2)
        bx1, bx2 = max(0, bx1), min(enhanced_crop.shape[1], bx2)
        band_img = enhanced_crop[by1:by2, bx1:bx2]

        if band_img.size == 0:
            continue

        best_color, min_diff = extract_band_color(band_img, ref_labs)
        if min_diff <= 45.0:
            detected_colors.append(best_color.lower())

        cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (34, 197, 94), 2)
        cv2.putText(
            annotated,
            f"{index + 1}:{best_color}",
            (bx1, max(18, by1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (34, 197, 94),
            1,
        )

    return annotated, detected_colors


def encode_image(frame):
    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        return None
    return base64.b64encode(buffer).decode("utf-8")


def call_gemini(crop, detected_colors):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    data_url = encode_image(crop)
    if not data_url:
        raise RuntimeError("Unable to prepare image for Gemini.")

    prompt = (
        "You are analyzing a resistor image for precise color-code reading. "
        "Focus only on the resistor body and its color bands. Ignore the background, hands, labels, and any unrelated objects. "
        "Return ONLY valid JSON with these keys: band_count, detected_colors, resistor_value, tolerance_percent, temp_coefficient_ppm_per_c, confidence, notes. "
        "detected_colors must be a left-to-right array of lowercase resistor color names. "
        "Use standard resistor conventions for 3-band, 4-band, 5-band, and 6-band resistors. "
        "Infer the band count from the visible bands and the orientation. "
        "If the image is partially unclear, provide the best estimate and lower the confidence instead of guessing wildly. "
        "Keep the output compact and machine-readable."
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": data_url}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.0-flash:generateContent?key=" + api_key
    )
    req = urlrequest.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlrequest.urlopen(req, timeout=60) as response:
            response_text = response.read().decode("utf-8")
    except urlerror.HTTPError as exc:
        raise RuntimeError(f"Gemini request failed with HTTP {exc.code}.") from exc
    except Exception as exc:
        raise RuntimeError(f"Gemini request failed: {exc}") from exc

    raw = json.loads(response_text)
    text = (
        raw.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "")
    )
    if not text:
        raise RuntimeError("Gemini returned an empty response.")

    json_match = re.search(r"\{.*\}", text, re.DOTALL)
    json_text = json_match.group(0) if json_match else text
    result = json.loads(json_text)

    if "detected_colors" not in result:
        result["detected_colors"] = detected_colors
    return result


def build_local_result(detected_colors):
    if len(detected_colors) < 3:
        return {
            "status": "scanning",
            "analysis_source": "local-fallback",
            "message": "Detecting color bands...",
            "detected_colors": detected_colors,
        }

    try:
        result = _calculate_value(detected_colors[:6])
        return {
            "status": "ok",
            "analysis_source": "local-fallback",
            "detected_colors": detected_colors,
            "band_count": len(detected_colors[:6]),
            "resistor_value": f"{result['value_human']} ±{result['tolerance_percent']}%",
            "resistor": result,
        }
    except Exception as exc:
        return {
            "status": "error",
            "analysis_source": "local-fallback",
            "error": str(exc),
            "detected_colors": detected_colors,
        }


@bp.route("/", methods=["POST"])
def resistor_value_by_ai():
    data = request.get_json(silent=True) or {}
    image_payload = data.get("image") or data.get("frame") or data.get("image_base64")

    try:
        frame = decode_image(image_payload)
        crop, crop_box = crop_resistor(frame)
        if crop is None:
            return (
                jsonify(
                    {"status": "error", "error": "No resistor found in the image."}
                ),
                400,
            )

        annotated_crop, detected_colors = build_annotated_crop(crop)

        try:
            gemini_result = call_gemini(crop, detected_colors)
            print(gemini_result)  # Log Gemini's response for debugging.
            if not isinstance(gemini_result, dict):
                raise ValueError("Gemini response was not a JSON object.")

            if "resistor_value" not in gemini_result and len(detected_colors) >= 3:
                fallback = _calculate_value(detected_colors[:6])
                gemini_result["resistor_value"] = (
                    f"{fallback['value_human']} ±{fallback['tolerance_percent']}%"
                )
                gemini_result.setdefault("band_count", len(detected_colors[:6]))
                gemini_result.setdefault(
                    "tolerance_percent", fallback["tolerance_percent"]
                )

            gemini_result.setdefault("detected_colors", detected_colors)
            gemini_result.setdefault("analysis_source", "gemini")
            gemini_result.setdefault("status", "ok")
            gemini_result["crop_box"] = crop_box
            gemini_result["cropped_image_base64"] = encode_image(crop)
            gemini_result["annotated_image_base64"] = encode_image(annotated_crop)
            return jsonify(gemini_result)
        except Exception as exc:
            print(
                f"Error occurred while processing Gemini result: {exc}"
            )  # Log the error for debugging.
            fallback = build_local_result(detected_colors)
            fallback["crop_box"] = crop_box
            fallback["cropped_image_base64"] = encode_image(crop)
            fallback["annotated_image_base64"] = encode_image(annotated_crop)
            return jsonify(fallback)
    except FileNotFoundError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 500
    except ValueError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"status": "error", "error": f"AI scan failed: {exc}"}), 500
