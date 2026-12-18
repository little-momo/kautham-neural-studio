"""Typed configuration shared by the CLI, Qt controls and worker processes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .scene_data import read_json


@dataclass(frozen=True)
class Settings:
    dimension: int = 2
    boxes: int = 7
    size: float = 0.06
    seed: int = 42
    environments: int = 4
    paths: int = 8
    attempts: int = 10
    expansions: int = 1500
    epochs: int = 20
    batch: int = 32
    learning_rate: float = 0.001
    device: str = "auto"
    output: str = "outputs"
    models: str = "models/pretrained"
    problem: str = ""
    model_dir: str = ""
    ros_timeout: int = 60

    def __post_init__(self):
        for key, low, high in (
            ("dimension", 2, 3),
            ("boxes", 1, 100),
            ("seed", 0, 2**31 - 1),
            ("environments", 1, 10000),
            ("paths", 1, 10000),
            ("attempts", 1, 100),
            ("expansions", 1, 10000),
            ("epochs", 1, 10000),
            ("batch", 1, 4096),
            ("ros_timeout", 1, 3600),
        ):
            value = getattr(self, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{key} must be an integer in [{low}, {high}]")
        for key in ("size", "learning_rate"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not 0 < value < 1:
                raise ValueError(f"{key} must be between 0 and 1")
        if self.device not in ("auto", "cpu", "cuda", "mps"):
            raise ValueError("Unknown compute device")
        for key in ("models", "output", "problem", "model_dir"):
            value = getattr(self, key)
            if not isinstance(value, str) or (
                key in ("models", "output") and not value.strip()
            ):
                raise ValueError(f"Invalid path for {key}")

    @classmethod
    def load(cls, file: Path) -> Settings:
        try:
            return cls(**read_json(file))
        except TypeError as exc:
            raise ValueError(f"Invalid settings: {exc}") from exc
