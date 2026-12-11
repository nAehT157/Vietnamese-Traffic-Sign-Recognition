"""Ghi checkpoint YOLO trực tiếp ra file (tránh lỗi BytesIO khi RAM thấp)."""

from __future__ import annotations

import os
import shutil
from copy import deepcopy
from datetime import datetime

import torch

from ultralytics.utils.torch_utils import (
    convert_optimizer_state_dict_to_fp16,
    qat_state,
    strip_qat,
)


def safe_save_model(self) -> bool:
    ema = self.ema.ema
    modelopt = qat_state(ema)
    ema = deepcopy(ema).half().to(memory_format=torch.contiguous_format)
    if hasattr(ema, "criterion"):
        ema.criterion = None
    for value in ema.state_dict().values():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            torch.nan_to_num_(value)
    strip_qat(ema)

    ckpt = {
        "epoch": self.epoch,
        "best_fitness": self.best_fitness,
        "stopper": {
            "best_fitness": self.stopper.best_fitness,
            "best_epoch": self.stopper.best_epoch,
        },
        "model": None,
        "ema": ema,
        "updates": self.ema.updates,
        "modelopt": modelopt,
        "optimizer": convert_optimizer_state_dict_to_fp16(deepcopy(self.optimizer.state_dict())),
        "scaler": self.scaler.state_dict(),
        "train_args": vars(self.args),
        "train_metrics": {**self.metrics, "fitness": self.fitness},
        "train_results": self.read_results_csv(),
        "date": datetime.now().astimezone().isoformat(),
    }

    self.wdir.mkdir(parents=True, exist_ok=True)
    tmp = self.last.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, self.last)
    if self.best_fitness == self.fitness:
        shutil.copyfile(self.last, self.best)
    return True
