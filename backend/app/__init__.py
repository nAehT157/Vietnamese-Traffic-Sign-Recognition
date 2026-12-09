"""Flask Application Factory — serves RESTful API v1 and static Frontend SPA."""

from __future__ import annotations

import json
from flask import Flask, Response, jsonify, send_from_directory

from app.api.v1_routes import api_v1, build_bootstrap_payload
from app.core.config import CORS_ORIGINS, FRONTEND_DIR, MAX_UPLOAD_MB, MODELS_DIR, PROJECT_ROOT
from app.services.vision_engine import TrafficSignVisionEngine


def create_app() -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    eng = TrafficSignVisionEngine(MODELS_DIR, PROJECT_ROOT)
    app.config["VISION_ENGINE"] = eng

    app.register_blueprint(api_v1)

    @app.after_request
    def apply_cors(response: Response) -> Response:
        response.headers["Access-Control-Allow-Origin"] = CORS_ORIGINS
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return response

    @app.route("/")
    def serve_index():
        html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
        payload_json = json.dumps(build_bootstrap_payload(eng), ensure_ascii=False)
        inject = f"<script>window.__VN_TSR_BOOTSTRAP__ = {payload_json};</script>\n</head>"
        return Response(html.replace("</head>", inject, 1), mimetype="text/html; charset=utf-8")

    @app.route("/<path:asset_path>", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    def serve_frontend_assets(asset_path: str):
        if asset_path.startswith("api/"):
            return jsonify({"error": "API endpoint not found"}), 404
        return send_from_directory(str(FRONTEND_DIR), asset_path)

    return app
