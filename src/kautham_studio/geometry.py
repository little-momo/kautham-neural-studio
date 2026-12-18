"""Exact segment tests for closed, axis-aligned boxes in the unit cube."""

from __future__ import annotations

from dataclasses import dataclass
from math import dist, isfinite
from typing import Iterable

Point = tuple[float, ...]
PathPoints = tuple[Point, ...]


def vector(values: Iterable[float], width: int) -> Point:
    row = tuple(float(x) for x in values)
    if len(row) != width or not all(map(isfinite, row)):
        raise ValueError(f"Expected {width} finite coordinates")
    return row


def intersects(a: Point, b: Point, center: Point, radius: float) -> bool:
    """Intersect the segment's parameter interval with each axis slab."""
    near, far = 0.0, 1.0
    for x, y, c in zip(a, b, center, strict=True):
        if x == y:
            if x < c - radius or x > c + radius:
                return False
            continue
        t1 = (c - radius - x) / (y - x)
        t2 = (c + radius - x) / (y - x)
        near, far = max(near, min(t1, t2)), min(far, max(t1, t2))
        if near > far:
            return False
    return True


@dataclass(frozen=True)
class World:
    dimension: int
    centers: PathPoints
    size: float

    def __post_init__(self):
        if self.dimension not in (2, 3) or not 0 < self.size < 1:
            raise ValueError("Use 2D or 3D and a box side length between 0 and 1")
        if not self.centers or any(not self.inside(c) for c in self.centers):
            raise ValueError("Expected obstacle centers in normalized coordinates")

    def inside(self, p: Point) -> bool:
        return len(p) == self.dimension and all(0 <= x <= 1 for x in p)

    def clear(self, a: Point, b: Point) -> bool:
        return (
            self.inside(a)
            and self.inside(b)
            and not any(intersects(a, b, c, self.size / 2) for c in self.centers)
        )

    def query(self, start: Point, goal: Point) -> None:
        for name, p in (("Start", start), ("Goal", goal)):
            if not self.clear(p, p):
                raise ValueError(f"{name} lies outside the workspace or inside a box")
        if dist(start, goal) < 1e-9:
            raise ValueError("Choose different endpoints")

    def validate(self, path: PathPoints, start: Point, goal: Point) -> None:
        self.query(start, goal)
        if len(path) < 2 or dist(path[0], start) > 1e-5 or dist(path[-1], goal) > 1e-5:
            raise ValueError("Trajectory does not reach the requested endpoints")
        if any(not self.clear(a, b) for a, b in zip(path, path[1:])):
            raise ValueError("A segment crosses an obstacle or workspace boundary")
