"""Inference-device fallback tests (CPU only)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

os.environ["VISION_DEVICE"] = "cpu"

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(PROJECT))

from app.services.vision_engine import TrafficSignVisionEngine  # noqa: E402
from app.services.sample_scenes import render_sample_scene  # noqa: E402


class _FakeModel:
    def __init__(self, fail_on_non_cpu: bool = True) -> None:
        self.calls: list[str] = []
        self.fail_on_non_cpu = fail_on_non_cpu

    def predict(self, **kwargs):
        device = str(kwargs.get("device"))
        self.calls.append(device)
        if self.fail_on_non_cpu and device != "cpu":
            raise RuntimeError("Invalid device id")
        return [SimpleNamespace(names={0: "P.102"}, boxes=[])]


def test_cuda_error_falls_back_to_cpu_once() -> None:
    eng = TrafficSignVisionEngine(BACKEND / "models", PROJECT)
    fake = _FakeModel(fail_on_non_cpu=True)
    eng.yolo_model = fake
    eng._yolo_device = "0"
    eng._inference_errors = []
    eng._inference_fallback_events = []
    boxes = eng._predict_yolo_boxes(np.zeros((240, 320, 3), np.uint8), 0.25, 0.45, 640, True)
    assert boxes == []
    assert fake.calls == ["0", "cpu"], fake.calls
    assert eng._yolo_device == "cpu"
    assert eng._inference_errors and "Invalid device id" in eng._inference_errors[0]
    assert eng._inference_fallback_events == [{"source": "detector", "from": "0", "to": "cpu"}]
    print("  [OK] invalid CUDA device -> one CPU retry, error/fallback recorded")


def test_forced_cpu_uses_cpu_and_no_error() -> None:
    eng = TrafficSignVisionEngine(BACKEND / "models", PROJECT)
    fake = _FakeModel(fail_on_non_cpu=True)
    eng.yolo_model = fake
    eng._yolo_device = "cpu"
    eng._inference_errors = []
    eng._inference_fallback_events = []
    eng._predict_yolo_boxes(np.zeros((240, 320, 3), np.uint8), 0.25, 0.45, 640, True)
    assert fake.calls == ["cpu"], fake.calls
    assert eng._inference_errors == []
    assert eng._inference_fallback_events == []
    print("  [OK] forced CPU passes device='cpu' and has no fallback")


def test_cpu_failure_is_inference_error_not_no_sign() -> None:
    eng = TrafficSignVisionEngine(BACKEND / "models", PROJECT)
    fake = _FakeModel(fail_on_non_cpu=False)

    def fail(**kwargs):
        raise RuntimeError("CPU backend broken")

    fake.predict = fail  # type: ignore[method-assign]
    eng.yolo_model = fake
    eng._yolo_device = "cpu"
    eng._inference_errors = []
    eng._inference_fallback_events = []
    eng._predict_yolo_boxes(np.zeros((240, 320, 3), np.uint8), 0.25, 0.45, 640, True)
    assert eng._inference_errors and "CPU backend broken" in eng._inference_errors[0]
    print("  [OK] CPU failure is recorded as inference error, not 'no sign'")


def test_real_yolo_runs_on_cpu_and_reports_device() -> None:
    eng = TrafficSignVisionEngine(BACKEND / "models", PROJECT)
    assert eng._yolo_device == "cpu", eng._yolo_device
    image, _scene = render_sample_scene("urban_no_entry_speed")
    result = eng.process_frame(image, {"detector_mode": "yolo", "yolo_conf": 0.45})
    inf = result.get("inference", {})
    assert inf.get("detector_device") == "cpu", inf
    assert inf.get("status") == "ok", inf
    assert result.get("detections"), result.get("warnings")
    print("  [OK] real YOLO executes on CPU and reports detector_device=cpu")


def run_all() -> None:
    print("[INFERENCE DEVICE TESTS]")
    test_cuda_error_falls_back_to_cpu_once()
    test_forced_cpu_uses_cpu_and_no_error()
    test_cpu_failure_is_inference_error_not_no_sign()
    test_real_yolo_runs_on_cpu_and_reports_device()
    print("[SUMMARY] device selection/fallback checks passed.")


if __name__ == "__main__":
    run_all()
