"""Inspect model bundles without importing PyTorch or deserializing weights."""

from __future__ import annotations

import hashlib
from pathlib import Path
from random import Random

from .scene_data import Scene, read_json

PARTS = ("encoder", "decoder", "planner")


def digest(file: Path) -> str:
    with file.open("rb") as stream:
        sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1048576), b""):
            sha.update(chunk)
        return sha.hexdigest()


def verify(root: Path, dim: int) -> Path:
    folder = root if (root / "manifest.json").exists() else root / f"{dim}d"
    meta = read_json(folder / "manifest.json")
    if meta.get("dimension") != dim:
        raise ValueError("Model dimension differs from scene")
    for key in PARTS:
        file = folder / f"{key}.pt"
        if digest(file) != meta["sha256"][file.name]:
            raise ValueError(f"Checkpoint checksum mismatch: {file.name}")
    return folder


def features(scene: Scene) -> list[float]:
    dim = scene.world.dimension
    if len(scene.world.centers) != (7 if dim == 2 else 10) or len(scene.cloud) != (
        1400 if dim == 2 else 2000
    ):
        raise ValueError("MPNet needs 200 samples per box and 7 boxes in 2D or 10 in 3D")
    return [x for point in scene.cloud for x in point]


def split(root: Path, dim: int, seed: int) -> tuple[list[Path], list[Path]]:
    """Hold out whole worlds so adjacent waypoints cannot leak into validation."""
    summary = read_json(root / "complete.json")
    files = sorted(root.glob("scene_*.json"))
    if len(files) < 2 or len(files) != summary["scenes"]:
        raise ValueError("Training requires at least two complete environments")
    seen = set()
    total_paths = 0
    for file in files:
        scene = Scene.load(file)
        features(scene)
        key = tuple(sorted(scene.world.centers))
        if not scene.paths or scene.world.dimension != dim or key in seen:
            raise ValueError(f"Duplicate, empty or wrong-dimensional world in {file}")
        seen.add(key)
        total_paths += len(scene.paths)
    if total_paths != summary["paths"]:
        raise ValueError("Completed run and trajectory counts disagree")
    Random(seed).shuffle(files)
    n = max(1, len(files) // 5)
    return files[n:], files[:n]


def transitions(scene: Scene):
    for path in scene.paths:
        for current, target in zip(path, path[1:]):
            yield current + path[-1], target
