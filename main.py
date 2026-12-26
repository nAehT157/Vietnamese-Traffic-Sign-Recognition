from flask import Flask, render_template

app = Flask(__name__, template_folder="app/templates", static_folder="app/static")


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "yolo_loaded": False, "yolo_model_path": None, "yolo_num_classes": 0}


@app.get("/api/v1/bootstrap")
def bootstrap():
    return {**health(), "sample_cards": [], "initial_result": None}


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
