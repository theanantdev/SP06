from flask import Flask, jsonify

from routes.risistor_value_by_color import bp as resistor_value_by_color_bp
from routes.resistor_value_by_ai import bp as resistor_value_by_ai_bp
from routes.resistor_value_by_live_scan import bp as resistor_value_by_live_scan_bp

app = Flask(__name__)
app.register_blueprint(resistor_value_by_color_bp)
app.register_blueprint(resistor_value_by_ai_bp)
app.register_blueprint(resistor_value_by_live_scan_bp)


@app.route("/")
def python_route():
    return jsonify(message="Hello from Flask!")
