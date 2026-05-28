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
from skimage import color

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

# Empirical BGR values for robust camera color mapping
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

# Pre-compute true CIELAB space references for CIEDE2000 math
_COLOR_BANDS_LAB = {}
for name, bgr in COLOR_BANDS.items():
    rgb = [bgr[2] / 255.0, bgr[1] / 255.0, bgr[0] / 255.0]
    _COLOR_BANDS_LAB[name] = color.rgb2lab([[rgb]])[0][0]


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
    return [
        _normalize_color(color) for color in color_bands if color.upper() != "UNKNOWN"
    ]


def _calculate_value(color_bands):
    color_bands = _normalize_color_list(color_bands)
    if len(color_bands) not in (3, 4, 5, 6):
        raise ValueError("A resistor must have between 3 and 6 recognizable bands.")

    # Direction check fallback in case reading happened backwards
    if color_bands[0] in ["gold", "silver"]:
        color_bands.reverse()

    if len(color_bands) in (3, 4):
        first_digits = color_bands[:2]
        multiplier_color = color_bands[2]
        tolerance_color = color_bands[3] if len(color_bands) == 4 else None
    else:
        first_digits = color_bands[:3]
        multiplier_color = color_bands[3]
        tolerance_color = color_bands[4]

    if any(c not in DIGIT_VALUES for c in first_digits):
        raise ValueError("Invalid significant digit color.")

    if multiplier_color not in MULTIPLIER_VALUES:
        raise ValueError("Invalid multiplier color.")

    significant = int("".join(str(DIGIT_VALUES[c]) for c in first_digits))
    value_ohm = significant * MULTIPLIER_VALUES[multiplier_color]

    if len(color_bands) == 3:
        tolerance_percent = 20.0
    else:
        tolerance_percent = TOLERANCE_VALUES.get(tolerance_color, 20.0)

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


def enhance_frame_for_detection(frame):
    if frame is None or frame.size == 0:
        return frame

    denoised = cv2.bilateralFilter(frame, d=5, sigmaColor=35, sigmaSpace=35)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def preprocess_crop(img):
    """Clean DSP Pipeline: Avoids destructive CLAHE to preserve true color mappings."""
    if img is None or img.size == 0:
        return img
    return cv2.bilateralFilter(img, d=5, sigmaColor=35, sigmaSpace=35)


def extract_true_band_color(band_img, body_color_bgr):
    """Isolates the band pigment from the background body bleed using K-Means (k=2)."""
    pixels = np.float32(band_img.reshape((-1, 3)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)

    _, labels, centers = cv2.kmeans(
        pixels, 2, None, criteria, 3, cv2.KMEANS_RANDOM_CENTERS
    )

    dist_0 = np.linalg.norm(centers[0] - body_color_bgr)
    dist_1 = np.linalg.norm(centers[1] - body_color_bgr)

    # Return the cluster that is furthest from the body background color
    if dist_0 > dist_1:
        return centers[0]
    return centers[1]


def match_color(bgr_value):
    """Uses industry-standard CIEDE2000 math for accurate human eye perception."""
    rgb = [bgr_value[2] / 255.0, bgr_value[1] / 255.0, bgr_value[0] / 255.0]
    meas_lab = color.rgb2lab([[rgb]])[0][0]

    min_diff = float("inf")
    best_color = "UNKNOWN"

    for color_name, ref_lab in _COLOR_BANDS_LAB.items():
        diff = color.deltaE_ciede2000(meas_lab, ref_lab)
        if diff < min_diff:
            min_diff = diff
            best_color = color_name

    if min_diff > 18.0:
        return "UNKNOWN"

    return best_color


def crop_resistor(frame):
    cropper = load_cropper_model()
    detect_frame = enhance_frame_for_detection(frame)
    crop_results = cropper.predict(detect_frame, device="mps", conf=0.5, verbose=False)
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
    """Processes local YOLO bounds and exact math for the AI fallback mechanism."""
    band_model = load_band_model()
    enhanced_crop = preprocess_crop(crop)

    # 1. Isolate the dominant body background color
    body_pixels = np.float32(enhanced_crop.reshape((-1, 3)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
    _, labels, centers = cv2.kmeans(
        body_pixels, 3, None, criteria, 5, cv2.KMEANS_RANDOM_CENTERS
    )
    dominant_body_color = centers[np.argmax(np.bincount(labels.flatten()))]

    # 2. Extract spatial bands via local YOLO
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

    # 3. Process math and annotate
    for index, band in enumerate(bands):
        bx1, by1, bx2, by2 = band["box"]
        by1, by2 = max(0, by1), min(enhanced_crop.shape[0], by2)
        bx1, bx2 = max(0, bx1), min(enhanced_crop.shape[1], bx2)
        band_img = enhanced_crop[by1:by2, bx1:bx2]

        if band_img.size == 0:
            continue

        true_color_bgr = extract_true_band_color(band_img, dominant_body_color)
        best_color = match_color(true_color_bgr)

        if best_color != "UNKNOWN":
            detected_colors.append(best_color.lower())

        cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (34, 197, 94), 2)
        cv2.putText(
            annotated,
            f"{index + 1}:{best_color.lower()}",
            (bx1, max(18, by1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (34, 197, 94),
            2,
        )

    # 4. Spatial gap correction for reverse-read resistors
    if len(bands) >= 3:
        gap_left = bands[1]["center_x"] - bands[0]["center_x"]
        gap_right = bands[-1]["center_x"] - bands[-2]["center_x"]

        if gap_left > gap_right * 1.5:
            detected_colors.reverse()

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
            "message": "Not enough color bands detected locally.",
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
    use_ai = bool(data.get("use_ai"))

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

        # Pre-process math locally as a baseline and annotation provider
        annotated_crop, detected_colors = build_annotated_crop(crop)

        if use_ai:
            try:
                gemini_result = call_gemini(crop, detected_colors)
                print("Gemini Response:", gemini_result)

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
                # FALLBACK TRIGGER: If Gemini fails in any way, immediately compute the Math + YOLO local fallback
                print(
                    f"Gemini AI failed, engaging local fallback pipeline. Error: {exc}"
                )

                fallback = build_local_result(detected_colors)
                fallback["crop_box"] = crop_box
                fallback["cropped_image_base64"] = encode_image(crop)
                fallback["annotated_image_base64"] = encode_image(annotated_crop)
                return jsonify(fallback)

        local_result = build_local_result(detected_colors)
        local_result["analysis_source"] = "local"
        local_result["crop_box"] = crop_box
        local_result["cropped_image_base64"] = encode_image(crop)
        local_result["annotated_image_base64"] = encode_image(annotated_crop)
        return jsonify(local_result)

    except FileNotFoundError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 500
    except ValueError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"status": "error", "error": f"AI scan failed: {exc}"}), 500
