from flask import Flask

from .routes import api


def create_app():
    app = Flask(__name__)
    app.config.from_object("app.config")
    app.register_blueprint(api)
    try:
        from src.detector import Detector

        app.extensions["detector"] = Detector(app.config["WEIGHTS"])
    except Exception:
        app.logger.exception("Failed to load YOLO11m")
        app.extensions["detector"] = None
    return app
