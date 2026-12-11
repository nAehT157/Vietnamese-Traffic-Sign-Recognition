"""
Tầng 2 — Bộ phân loại chi tiết bằng CNN (ConvNeXt-Tiny / EfficientNet-B0 / MobileNetV3-Large
với Cosine/ArcFace Embedding Head) và hỗ trợ tương thích Ultralytics YOLO-cls.

Đặc điểm thiết kế cho biển báo giao thông Việt Nam:
  1. Ràng buộc theo 4 siêu nhóm từ Tầng 1 (YOLO 4-Supergroup) giúp loại bỏ nhầm lẫn chéo nhóm
     (ví dụ tam giác cảnh báo W.* không bị đoán thành biển cấm tròn P.*).
  2. Suy luận đa góc nhìn an toàn (Multi-view TTA: crop gốc + crop chuẩn hóa 224x224 từ
     sign_segmentation.py), TUYỆT ĐỐI KHÔNG lật ngang.
  3. Hỗ trợ đồng thời checkpoint PyTorch Cosine/ArcFace (`best_cnn.pt`) và Ultralytics (`best_cls257.pt`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.domain.catalog import resolve_yolo_label
from app.domain.supergroups import code_to_supergroup, label_to_supergroup

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SUPPORTED_CNN_ARCHS = ("convnext_tiny", "efficientnet_b0", "mobilenet_v3_large")


class CosineMarginHead(nn.Module):
    """
    L2-normalized Cosine / ArcFace classification head.
    During training (when `labels` is passed and `margin > 0`), applies additive angular margin
    to separate visually similar signs (e.g. P.123a vs P.123b, P.127-50 vs P.127-60).
    During inference, returns `(scaled_logits, raw_cosine_similarities)`.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        scale: float = 24.0,
        margin: float = 0.20,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.scale = float(scale)
        self.margin = float(margin)
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        self._cos_m = math.cos(self.margin)
        self._sin_m = math.sin(self.margin)
        self._th = math.cos(math.pi - self.margin)
        self._mm = math.sin(math.pi - self.margin) * self.margin

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb_norm = F.normalize(embeddings, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(emb_norm, w_norm).clamp(-1.0 + 1e-6, 1.0 - 1e-6)

        if labels is None or self.margin <= 0.0:
            return cosine * self.scale, cosine

        sine = torch.sqrt((1.0 - cosine * cosine).clamp(min=1e-6))
        phi = cosine * self._cos_m - sine * self._sin_m
        phi = torch.where(cosine > self._th, phi, cosine - self._mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        return logits * self.scale, cosine


class TrafficSignCosineCNN(nn.Module):
    """Backbone CNN (ConvNeXt / EfficientNet / MobileNetV3) + L2 Cosine/ArcFace Head."""

    def __init__(
        self,
        arch: str = "convnext_tiny",
        num_classes: int = 257,
        embedding_dim: int = 512,
        dropout: float = 0.2,
        scale: float = 24.0,
        margin: float = 0.20,
        pretrained: bool = False,
    ):
        super().__init__()
        from torchvision import models

        arch = arch.lower()
        if arch not in SUPPORTED_CNN_ARCHS:
            raise ValueError(f"Unsupported CNN arch '{arch}'. Choose from {SUPPORTED_CNN_ARCHS}")

        self.arch = arch
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim

        if arch == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            base = models.convnext_tiny(weights=weights)
            in_features = int(base.classifier[2].in_features)
            base.classifier = nn.Sequential(base.classifier[0], nn.Flatten(1))
            self.backbone = base
        elif arch == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            base = models.efficientnet_b0(weights=weights)
            in_features = int(base.classifier[1].in_features)
            base.classifier = nn.Identity()
            self.backbone = base
        else:
            weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            base = models.mobilenet_v3_large(weights=weights)
            in_features = int(base.classifier[0].in_features)
            base.classifier = nn.Identity()
            self.backbone = base

        self.neck = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, embedding_dim, bias=False),
        )
        self.head = CosineMarginHead(
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            scale=scale,
            margin=margin,
        )

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        if feats.ndim > 2:
            feats = feats.flatten(1)
        return F.normalize(self.neck(feats), p=2, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone(x)
        if feats.ndim > 2:
            feats = feats.flatten(1)
        emb = self.neck(feats)
        return self.head(emb, labels=labels)


def preprocess_crop_tensor(bgr: np.ndarray, img_size: int = 224) -> torch.Tensor:
    """Converts an OpenCV BGR crop into a normalized RGB CHW float32 tensor (NO horizontal flip)."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(arr))


def is_cnn_checkpoint(path: Path) -> bool:
    """Checks quickly whether a .pt file is a Stage-2 CNN classifier (PyTorch or YOLO-cls)."""
    if not path.is_file() or path.suffix.lower() != ".pt":
        return False
    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            if ckpt.get("checkpoint_type") == "vn_tsr_cnn":
                return True
            train_args = ckpt.get("train_args")
            if isinstance(train_args, dict) and train_args.get("task") == "classify":
                return True
            model = ckpt.get("model")
            if getattr(model, "task", None) == "classify":
                return True
    except Exception:
        return False
    return False


class TrafficSignCNNClassifier:
    """
    Unified Stage-2 CNN classifier for Vision Engine.
    Supports:
      - Custom PyTorch Cosine/ArcFace CNN (`best_cnn.pt`)
      - Ultralytics YOLO-cls (`best_cls257.pt`, `best_cls.pt`)
    Applies supergroup-constrained prior from Stage-1 YOLO 4-group detector.
    """

    def __init__(self, models_dir: Path, project_root: Path | None = None):
        self.models_dir = models_dir
        self.project_root = project_root or models_dir.parents[1]
        self.backend_kind: str | None = None  # "pytorch_cnn" | "ultralytics_cls"
        self.arch_name: str = ""
        self.model_path: str | None = None
        self.img_size: int = 224
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"

        self._pt_model: TrafficSignCosineCNN | None = None
        self._yolo_cls = None
        self.class_names: list[str] = []
        self.class_codes: list[str] = []
        self.class_supergroups: list[str | None] = []

        self.discover_and_load()

    @property
    def is_loaded(self) -> bool:
        return self._pt_model is not None or self._yolo_cls is not None

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def info(self) -> dict[str, Any]:
        return {
            "loaded": self.is_loaded,
            "path": self.model_path,
            "backend": self.backend_kind,
            "arch": self.arch_name,
            "img_size": self.img_size,
            "num_classes": self.num_classes,
            "device": self.device,
        }

    def discover_and_load(self) -> bool:
        if not self.models_dir.exists():
            return False
        priority_names = ("best_cnn.pt", "best_cls257.pt", "best_cls.pt")
        candidates: list[Path] = []
        for name in priority_names:
            p = self.models_dir / name
            if p.exists():
                candidates.append(p)
        for p in sorted(self.models_dir.glob("*.pt")):
            if p in candidates:
                continue
            low = p.name.lower()
            if "cnn" in low or "cls" in low:
                candidates.append(p)
        for p in candidates:
            ok, _ = self.load(p)
            if ok:
                return True
        return False

    def _register_classes(self, raw_names: list[str]) -> None:
        self.class_names = list(raw_names)
        self.class_codes = []
        self.class_supergroups = []
        for lbl in self.class_names:
            meta = resolve_yolo_label(lbl)
            code = meta["code"] if meta else lbl
            self.class_codes.append(code)
            sg = code_to_supergroup(code)
            if sg is None:
                res = label_to_supergroup(lbl)
                sg = res[1] if res else None
            self.class_supergroups.append(sg)

    def _relative_label(self, path_obj: Path) -> str:
        try:
            return str(path_obj.resolve().relative_to(self.project_root.resolve()))
        except ValueError:
            return path_obj.name

    def load(self, target: Path | str) -> tuple[bool, str]:
        path_obj = Path(target)
        if not path_obj.is_absolute():
            candidate = self.models_dir / path_obj
            if candidate.exists():
                path_obj = candidate
        if not path_obj.is_file():
            return False, f"Không tìm thấy tệp mô hình CNN: {path_obj}"

        # 1. Try PyTorch Cosine/ArcFace CNN checkpoint first
        try:
            ckpt = torch.load(str(path_obj), map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and ckpt.get("checkpoint_type") == "vn_tsr_cnn":
                arch = str(ckpt.get("arch", "convnext_tiny"))
                class_names = [str(c) for c in ckpt["class_names"]]
                embedding_dim = int(ckpt.get("embedding_dim", 512))
                img_size = int(ckpt.get("img_size", 224))
                scale = float(ckpt.get("scale", 24.0))

                model = TrafficSignCosineCNN(
                    arch=arch,
                    num_classes=len(class_names),
                    embedding_dim=embedding_dim,
                    dropout=0.0,
                    scale=scale,
                    margin=0.0,
                    pretrained=False,
                )
                model.load_state_dict(ckpt["state_dict"], strict=True)
                model.eval()
                model.to(self.device)

                self._pt_model = model
                self._yolo_cls = None
                self.backend_kind = "pytorch_cnn"
                self.arch_name = arch
                self.img_size = img_size
                self.model_path = self._relative_label(path_obj)
                self._register_classes(class_names)
                return True, f"Đã nạp CNN Tầng 2 ({arch}): {self.model_path} ({len(class_names)} lớp)"
        except Exception:
            pass

        # 2. Fallback to Ultralytics YOLO-cls checkpoint
        try:
            from ultralytics import YOLO  # type: ignore

            model = YOLO(str(path_obj))
            if getattr(model, "task", "") != "classify":
                return False, f"Tệp {path_obj.name} không phải mô hình phân loại CNN/classify."
            names_dict = getattr(model, "names", {}) or {}
            max_id = max((int(k) for k in names_dict.keys()), default=-1)
            class_names = [str(names_dict.get(i, i)) for i in range(max_id + 1)]

            self._yolo_cls = model
            self._pt_model = None
            self.backend_kind = "ultralytics_cls"
            self.arch_name = "yolo-cls"
            self.img_size = 224
            self.model_path = self._relative_label(path_obj)
            self._register_classes(class_names)
            return True, f"Đã nạp YOLO-cls Tầng 2: {self.model_path} ({len(class_names)} lớp)"
        except Exception as exc:
            return False, f"Không nạp được mô hình CNN Tầng 2: {exc}"

    def _predict_probs_pytorch(self, views: list[np.ndarray], weights: list[float]) -> tuple[np.ndarray, np.ndarray]:
        assert self._pt_model is not None
        tensors = [preprocess_crop_tensor(v, self.img_size) for v in views]
        batch = torch.stack(tensors, dim=0).to(self.device)
        with torch.no_grad():
            try:
                logits, cosines = self._pt_model(batch)
            except Exception:
                self.device = "cpu"
                self._pt_model.to("cpu")
                logits, cosines = self._pt_model(batch.to("cpu"))
            probs = F.softmax(logits, dim=1).cpu().numpy()
            cos_np = cosines.cpu().numpy()

        if len(views) == 2:
            raw_best_cos = float(np.max(cos_np[0]))
            seg_best_cos = float(np.max(cos_np[1]))
            # Only blend the segmented/warped crop when it does not degrade raw cosine;
            # never let segmentation rescue a raw OOD clutter crop (raw_best_cos < 0.36).
            if raw_best_cos < 0.36 or seg_best_cos < raw_best_cos - 0.04:
                return probs[0], cos_np[0]
            if raw_best_cos < seg_best_cos - 0.08:
                return probs[1], cos_np[1]

        w = np.array(weights, dtype=np.float32)
        w = w / float(np.sum(w))
        avg_probs = np.sum(probs * w[:, None], axis=0)
        avg_cos = np.sum(cos_np * w[:, None], axis=0)
        return avg_probs, avg_cos

    def _predict_probs_ultralytics(self, views: list[np.ndarray], weights: list[float]) -> tuple[np.ndarray, np.ndarray | None]:
        assert self._yolo_cls is not None
        num_cls = len(self.class_names)
        accum = np.zeros((num_cls,), dtype=np.float32)
        total_w = 0.0
        for view, weight in zip(views, weights):
            try:
                res = self._yolo_cls.predict(source=view, imgsz=self.img_size, verbose=False, device=self.device)[0]
            except Exception:
                self.device = "cpu"
                res = self._yolo_cls.predict(source=view, imgsz=self.img_size, verbose=False, device="cpu")[0]
            probs = getattr(res, "probs", None)
            if probs is None or probs.data is None:
                continue
            vec = probs.data.detach().cpu().numpy().astype(np.float32).ravel()
            if vec.shape[0] == num_cls:
                accum += vec * float(weight)
                total_w += float(weight)
        if total_w <= 0:
            return np.zeros((num_cls,), dtype=np.float32), None
        return accum / total_w, None

    def _apply_supergroup_prior(
        self,
        probs: np.ndarray,
        expected_supergroup: str | None,
        supergroup_conf: float,
    ) -> tuple[np.ndarray, bool]:
        """
        Applies Stage-1 4-supergroup prior to Stage-2 CNN probabilities.
        Keeps R.122 (red octagon STOP) eligible under both 'prohibitory' and 'mandatory'.
        """
        if not expected_supergroup or supergroup_conf < 0.45:
            return probs, False

        # Stronger detector confidence -> stronger suppression of cross-group classes
        off_group_factor = 0.15 if supergroup_conf >= 0.65 else 0.35
        multipliers = np.full_like(probs, off_group_factor, dtype=np.float32)
        matched_any = False

        for idx, (code, sg) in enumerate(zip(self.class_codes, self.class_supergroups)):
            if sg == expected_supergroup:
                multipliers[idx] = 1.0
                matched_any = True
            elif code in ("R.122", "P.122") and expected_supergroup in ("prohibitory", "mandatory"):
                multipliers[idx] = 0.85
                matched_any = True

        if not matched_any:
            return probs, False

        adjusted = probs * multipliers
        denom = float(np.sum(adjusted))
        if denom <= 1e-8:
            return probs, False
        return adjusted / denom, True

    def predict(
        self,
        raw_crop: np.ndarray,
        segmented_crop: np.ndarray | None = None,
        expected_supergroup: str | None = None,
        supergroup_conf: float = 0.0,
    ) -> dict[str, Any] | None:
        """
        Runs Stage-2 CNN classification using safe multi-view averaging (NO horizontal flip)
        and optional Stage-1 supergroup prior.
        """
        if not self.is_loaded or raw_crop is None or raw_crop.size == 0:
            return None

        views: list[np.ndarray] = [raw_crop]
        weights: list[float] = [0.45 if segmented_crop is not None and segmented_crop.size > 0 else 1.0]
        if segmented_crop is not None and segmented_crop.size > 0:
            views.append(segmented_crop)
            weights.append(0.55)

        if self.backend_kind == "pytorch_cnn":
            probs, cosines = self._predict_probs_pytorch(views, weights)
        elif self.backend_kind == "ultralytics_cls":
            probs, cosines = self._predict_probs_ultralytics(views, weights)
        else:
            return None

        if probs.size == 0 or float(np.max(probs)) <= 0.0:
            return None

        probs_guided, prior_applied = self._apply_supergroup_prior(
            probs, expected_supergroup=expected_supergroup, supergroup_conf=supergroup_conf
        )

        k = min(5, int(probs_guided.shape[0]))
        top_ids = np.argsort(-probs_guided)[:k]
        top: list[dict[str, Any]] = []
        for idx in top_ids:
            i = int(idx)
            entry: dict[str, Any] = {
                "code": self.class_codes[i],
                "label": self.class_names[i],
                "score": float(probs_guided[i]),
                "raw_score": float(probs[i]),
                "supergroup": self.class_supergroups[i],
            }
            if cosines is not None:
                entry["cosine_sim"] = round(float(cosines[i]), 4)
            top.append(entry)

        if not top:
            return None
        margin = top[0]["score"] - top[1]["score"] if len(top) > 1 else top[0]["score"]
        return {
            "code": top[0]["code"],
            "label": top[0]["label"],
            "score": top[0]["score"],
            "raw_score": top[0]["raw_score"],
            "margin": margin,
            "cosine_sim": top[0].get("cosine_sim"),
            "supergroup_applied": expected_supergroup if prior_applied else None,
            "arch": self.arch_name,
            "backend": self.backend_kind,
            "top": top,
        }
