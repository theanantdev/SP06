from flask import Blueprint, jsonify, request

bp = Blueprint(
    "resistor_value_by_color", __name__, url_prefix="/resistor-value-by-color"
)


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


def _normalize_colors(color_bands):
    normalized = []
    for color in color_bands:
        if not isinstance(color, str):
            raise ValueError("Each color band must be a string.")
        normalized.append(color.strip().lower())
    return normalized


def _format_ohms(value_ohm):
    units = [(1_000_000_000, "G"), (1_000_000, "M"), (1_000, "k")]
    for threshold, suffix in units:
        if value_ohm >= threshold:
            pretty = value_ohm / threshold
            return f"{pretty:.2f} {suffix}Ohm"
    return f"{value_ohm:.2f} Ohm"


def calculate_resistor_value(color_bands, band_count):
    if band_count in (3, 4):
        sig_count = 2
        multiplier_idx = 2
        tolerance_idx = 3
    else:
        sig_count = 3
        multiplier_idx = 3
        tolerance_idx = 4

    significant_digits = color_bands[:sig_count]
    multiplier_color = color_bands[multiplier_idx]

    digit_str = ""
    for color in significant_digits:
        if color not in DIGIT_VALUES:
            raise ValueError(f"Invalid significant digit color: '{color}'.")
        digit_str += str(DIGIT_VALUES[color])

    if multiplier_color not in MULTIPLIER_VALUES:
        raise ValueError(f"Invalid multiplier color: '{multiplier_color}'.")

    base_value = int(digit_str)
    value_ohm = base_value * MULTIPLIER_VALUES[multiplier_color]

    if band_count == 3:
        tolerance_percent = 20.0
    else:
        tolerance_color = color_bands[tolerance_idx]
        if tolerance_color not in TOLERANCE_VALUES:
            raise ValueError(f"Invalid tolerance color: '{tolerance_color}'.")
        tolerance_percent = TOLERANCE_VALUES[tolerance_color]

    result = {
        "value_ohm": value_ohm,
        "value_human": _format_ohms(value_ohm),
        "tolerance_percent": tolerance_percent,
    }

    if band_count == 6:
        tempco_color = color_bands[5]
        if tempco_color not in TEMPCO_VALUES:
            raise ValueError(
                f"Invalid temperature coefficient color: '{tempco_color}'."
            )
        result["temp_coefficient_ppm_per_c"] = TEMPCO_VALUES[tempco_color]

    return result


@bp.route("/", methods=["POST"])
def get_resistor_value_by_color():
    data = request.get_json(silent=True) or {}

    # Support a few payload key names to make frontend integration easier.
    raw_color_bands = data.get("color_bands") or data.get("band_colors") or []
    requested_band_count = data.get("band_count") or data.get("resistor_band")

    if not isinstance(raw_color_bands, list):
        return jsonify({"error": "color_bands must be an array of color names."}), 400

    try:
        color_bands = _normalize_colors(raw_color_bands)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    if len(color_bands) < 3 or len(color_bands) > 6:
        return (
            jsonify({"error": "A resistor must have between 3 and 6 color bands."}),
            400,
        )

    band_count = len(color_bands)
    if requested_band_count is not None:
        try:
            requested_band_count = int(requested_band_count)
        except (TypeError, ValueError):
            return (
                jsonify({"error": "band_count must be an integer between 3 and 6."}),
                400,
            )

        if requested_band_count != band_count:
            return (
                jsonify(
                    {
                        "error": "band_count does not match number of provided color bands.",
                        "band_count": requested_band_count,
                        "provided_colors": band_count,
                    }
                ),
                400,
            )

    try:
        resistor = calculate_resistor_value(color_bands, band_count)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(
        {
            "band_count": band_count,
            "color_bands": color_bands,
            "resistor": resistor,
        }
    )
