"""
Kiểm thử hệ thống 2 giai đoạn: YOLO 4 siêu nhóm (Tầng 1) + CNN Cosine/ArcFace (Tầng 2).

Chạy:
    python backend/tests/test_two_stage_pipeline.py
"""

from __future__ import annotations

import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from app.domain.catalog import QCVN_INDEX
from app.domain.supergroups import (
    SUPERGROUP_ID_TO_KEY,
    code_to_supergroup,
    is_supergroup_detector,
    label_to_supergroup,
)
from app.services.cnn_classifier import (
    TrafficSignCNNClassifier,
    TrafficSignCosineCNN,
    is_cnn_checkpoint,
)
from app.services.sample_scenes import render_sample_scene
from scripts.prepare_4group_dataset import _generate_closeup_crop
from scripts.prepare_cnn_dataset import _domain_randomize_template


def test_supergroup_mapping() -> None:
    assert is_supergroup_detector(SUPERGROUP_ID_TO_KEY) is True
    assert is_supergroup_detector({0: "P.102", 1: "W.224"}) is False
    assert is_supergroup_detector({i: f"cls_{i}" for i in range(82)}) is False

    # Every one of the 257 QCVN codes must map cleanly to one of the 4 supergroups
    unmapped = [code for code in QCVN_INDEX if code_to_supergroup(code) not in SUPERGROUP_ID_TO_KEY.values()]
    assert not unmapped, f"Unmapped QCVN codes: {unmapped[:10]}"

    # Traffic lights must be excluded (return None)
    assert label_to_supergroup("Đèn xanh") is None
    assert label_to_supergroup("Đèn đỏ") is None

    # Critical Vietnamese label spot checks
    assert label_to_supergroup("Cấm dừng và đỗ xe") == (0, "prohibitory")
    assert label_to_supergroup("Giới hạn tốc độ 60km/h") == (0, "prohibitory")
    assert label_to_supergroup("Cua gấp trái") == (1, "warning")
    assert label_to_supergroup("Đi theo vòng xuyến") == (2, "mandatory")
    assert label_to_supergroup("Chỗ đỗ xe") == (3, "informatory")
    print(f"  [OK] Ánh xạ 4 siêu nhóm chính xác cho toàn bộ {len(QCVN_INDEX)} mã QCVN.")


def test_cnn_cosine_checkpoint_and_supergroup_prior() -> None:
    torch.manual_seed(42)
    class_names = ["P.102", "P.130", "W.201a", "W.225", "R.303", "I.408"]
    model = TrafficSignCosineCNN(
        arch="mobilenet_v3_large",
        num_classes=len(class_names),
        embedding_dim=128,
        dropout=0.0,
        scale=2.0,
        margin=0.20,
        pretrained=False,
    )
    model.eval()

    # Verify training forward (ArcFace margin) & inference forward
    dummy_x = torch.randn(2, 3, 224, 224)
    dummy_y = torch.tensor([0, 2], dtype=torch.long)
    logits_tr, cos_tr = model(dummy_x, labels=dummy_y)
    assert logits_tr.shape == (2, len(class_names))
    assert cos_tr.shape == (2, len(class_names))
    emb = model.extract_embedding(dummy_x)
    assert emb.shape == (2, 128)
    norms = torch.linalg.norm(emb, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "best_cnn.pt"
        torch.save(
            {
                "checkpoint_type": "vn_tsr_cnn",
                "arch": "mobilenet_v3_large",
                "class_names": class_names,
                "embedding_dim": 128,
                "img_size": 224,
                "scale": 2.0,
                "margin": 0.0,
                "state_dict": model.state_dict(),
            },
            str(ckpt_path),
        )
        assert is_cnn_checkpoint(ckpt_path) is True

        clf = TrafficSignCNNClassifier(Path(tmp), PROJECT_ROOT)
        assert clf.is_loaded is True
        assert clf.backend_kind == "pytorch_cnn"
        assert clf.num_classes == len(class_names)

        # Force equal base probabilities across all 6 classes to verify supergroup prior cleanly
        raw_probs = np.full((len(class_names),), 1.0 / len(class_names), dtype=np.float32)
        guided, applied = clf._apply_supergroup_prior(raw_probs, expected_supergroup="warning", supergroup_conf=0.85)
        assert applied is True
        # Warning indices (2, 3) must strictly exceed off-group indices (0, 1, 4, 5)
        assert guided[2] > guided[0] * 5.0
        assert guided[3] > guided[5] * 5.0

        # End-to-end predict with raw + segmented crop
        crop = np.full((96, 96, 3), 120, dtype=np.uint8)
        cv2.circle(crop, (48, 48), 36, (30, 30, 220), 8)
        res = clf.predict(crop, segmented_crop=crop, expected_supergroup="prohibitory", supergroup_conf=0.90)
        assert res is not None
        assert res["supergroup_applied"] == "prohibitory"
        assert res["code"] in ("P.102", "P.130")
        assert res["cosine_sim"] is not None
    print("  [OK] CNN Cosine/ArcFace save/load, multi-view TTA và ràng buộc 4 siêu nhóm hoạt động chuẩn.")


def test_two_stage_engine_and_api_integration() -> None:
    app = create_app()
    client = app.test_client()
    eng = app.config["VISION_ENGINE"]

    # GET /api/v1/models must expose detector mode & classifier metadata
    resp_m = client.get("/api/v1/models")
    assert resp_m.status_code == 200
    m_data = resp_m.get_json()
    assert "model_info" in m_data
    assert "yolo_is_4group" in m_data
    assert "classifier_loaded" in m_data

    # Create a tiny valid CNN checkpoint & mock 4-supergroup YOLO detector to verify full 2-stage flow
    class_names = ["P.102", "P.127-50", "W.201a", "R.303", "I.408"]
    cnn = TrafficSignCosineCNN(
        arch="mobilenet_v3_large",
        num_classes=len(class_names),
        embedding_dim=64,
        dropout=0.0,
        scale=16.0,
        margin=0.0,
        pretrained=False,
    )
    # Bias class 0 (P.102) weight so dummy input deterministically predicts P.102 inside prohibitory supergroup
    with torch.no_grad():
        cnn.head.weight.zero_()
        cnn.head.weight[0] = 1.0
        cnn.neck[2].weight.fill_(0.05)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "test_best_cnn.pt"
        torch.save(
            {
                "checkpoint_type": "vn_tsr_cnn",
                "arch": "mobilenet_v3_large",
                "class_names": class_names,
                "embedding_dim": 64,
                "img_size": 224,
                "scale": 2.0,
                "margin": 0.0,
                "state_dict": cnn.state_dict(),
            },
            str(ckpt_path),
        )
        ok, msg, role = eng.load_model_auto(ckpt_path)
        assert ok is True and role == "classifier", (ok, msg, role)

        # Temporarily attach a mock 4-supergroup YOLO detector returning box around P.102 in urban_no_entry_speed
        orig_model = eng.yolo_model
        orig_path = eng.yolo_model_path
        orig_4g = eng.is_4group_detector

        class _MockBox:
            def __init__(self, xyxy, cls_id, conf):
                self.xyxy = [torch.tensor(xyxy, dtype=torch.float32)]
                self.cls = [torch.tensor(cls_id, dtype=torch.float32)]
                self.conf = [torch.tensor(conf, dtype=torch.float32)]

        class _Mock4GroupYOLO:
            names = dict(SUPERGROUP_ID_TO_KEY)

            def predict(self, source, **kwargs):
                # P.102 is placed at x=706, y=134, size=116 in urban_no_entry_speed (960x540)
                return [SimpleNamespace(names=self.names, boxes=[_MockBox([706, 134, 822, 250], 0, 0.91)])]

        try:
            eng.yolo_model = _Mock4GroupYOLO()
            eng.yolo_model_path = "backend/models/best_4group.pt"
            eng.is_4group_detector = True

            img, _ = render_sample_scene("urban_no_entry_speed")
            res = eng.process_frame(img, {"detector_mode": "yolo", "enable_tiling": False})
            assert res["yolo_is_4group"] is True
            assert res["classifier_loaded"] is True
            assert len(res["detections"]) >= 1
            det0 = res["detections"][0]
            assert det0["code"] == "P.102", det0
            assert det0["supergroup"] == "prohibitory", det0
            assert det0["supergroup_conf"] == 0.91, det0
            assert det0["source_engine"].startswith("YOLO-4Group"), det0["source_engine"]
        finally:
            eng.yolo_model = orig_model
            eng.yolo_model_path = orig_path
            eng.is_4group_detector = orig_4g

    print("  [OK] Tích hợp 2 giai đoạn YOLO-4Group -> CNN -> VisionEngine & API vượt qua kiểm thử.")


def test_data_preparation_helpers() -> None:
    # 1. Domain randomization on a real QCVN PNG
    qcvn_png = PROJECT_ROOT / "backend" / "app" / "assets" / "qcvn" / "P.102.png"
    tpl = cv2.imdecode(np.fromfile(str(qcvn_png), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert tpl is not None
    out_img = _domain_randomize_template(tpl, 224, random.Random(42), np.random.default_rng(42))
    assert out_img.shape == (224, 224, 3) and out_img.dtype == np.uint8

    # 2. Close-up scale crop generation
    scene, _ = render_sample_scene("urban_no_entry_speed")
    boxes_4g = [(0, (706 + 58) / 960.0, (134 + 58) / 540.0, 116 / 960.0, 116 / 540.0)]
    cu = _generate_closeup_crop(scene, boxes_4g, random.Random(7))
    assert cu is not None
    cu_img, cu_boxes = cu
    assert min(cu_img.shape[:2]) >= 64
    assert len(cu_boxes) >= 1
    sg_id, xc, yc, bw, bh = cu_boxes[0]
    assert sg_id == 0 and 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and bw > 0.20
    print("  [OK] Sinh mẫu Domain Randomization & ảnh cận cảnh (Close-up Crop) hoạt động chuẩn.")


def test_side_by_side_red_blue_not_p130() -> None:
    """Two separate blue and red objects (e.g. raincoats) must NOT pass P.130 red-ring gate."""
    from app.services.vision_engine import TrafficSignVisionEngine

    raincoats = np.full((120, 120, 3), (175, 178, 180), dtype=np.uint8)
    # Blue raincoat on the left, red raincoat on the right (blue is OUTSIDE the red contour)
    cv2.ellipse(raincoats, (32, 68), (22, 30), 0, 0, 360, (195, 90, 20), -1)
    cv2.ellipse(raincoats, (88, 56), (24, 28), 0, 0, 360, (45, 40, 215), -1)
    assert TrafficSignVisionEngine._red_ring_closed(raincoats, allow_colored_center=True) is False
    assert TrafficSignVisionEngine._color_is_hopeless(raincoats, {"code": "P.130", "category": "prohibitory"}) is True
    print("  [OK] Áo mưa xanh/đỏ đứng cạnh nhau bị loại khỏi P.130 (không qua cổng viền đỏ).")


def main() -> None:
    print("== Kiểm thử kiến trúc 2 giai đoạn (YOLO 4 siêu nhóm + CNN) ==")
    test_supergroup_mapping()
    test_cnn_cosine_checkpoint_and_supergroup_prior()
    test_two_stage_engine_and_api_integration()
    test_data_preparation_helpers()
    test_side_by_side_red_blue_not_p130()
    print("[PASS] Toàn bộ kiểm thử 2 giai đoạn đều đạt!")


if __name__ == "__main__":
    main()
