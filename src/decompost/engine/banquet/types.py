"""Minimal pure-PyTorch shims replacing PyTorch Lightning / torchmetrics for Banquet inference."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from torch import nn


class OperationMode:
    TRAIN = "train"
    VAL = "val"
    TEST = "test"
    PREDICT = "predict"


class SimpleishNamespace(SimpleNamespace):
    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def keys(self):
        return self.__dict__.keys()


InputType = Any


class BaseEndToEndModule(nn.Module):
    """Lightweight replacement for pl.LightningModule during inference."""

    def __init__(self) -> None:
        super().__init__()
