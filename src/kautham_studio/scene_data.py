"""Scene files, legacy coordinate import and verified task export."""

from __future__ import annotations

import json
import math
import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from random import Random

from .geometry import PathPoints, Point, World, vector

SAMPLE = Path(__file__).parent / "datasets" / "box_world_2d"


def publish(path: Path, content: str) -> None:
    """Link a fully written file into place, never replacing an earlier result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "result"
        staged.write_text(content, encoding="utf-8")
        os.link(staged, path)


def write_json(path: Path, obj: object) -> None:
    publish(path, json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")


def read_json(path: Path) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Repeated key: {key}")
            result[key] = value
        return result

    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError(f"Expected an object in {path.name}")
    return data


def coordinates(file: Path, dim: int) -> PathPoints:
    """Original files are flattened text, even some with a .npy extension."""
    with file.open("rb") as stream:
        if stream.read(6) == b"\x93NUMPY":
            import numpy as np

            a = np.load(file, allow_pickle=False)
            if (
                a.ndim not in (1, 2)
                or (a.ndim == 2 and a.shape[1] != dim)
                or a.dtype.kind not in "fiu"
            ):
                raise ValueError("Invalid NumPy coordinate matrix")
            return tuple(vector(row, dim) for row in a.reshape(-1, dim))
    values = file.read_text().split()
    return tuple(vector(values[i : i + dim], dim) for i in range(0, len(values), dim))


@dataclass(frozen=True)
class Scene:
    world: World
    cloud: PathPoints
    paths: tuple[PathPoints, ...] = ()
    requested: tuple[Point, Point] | None = None

    def __post_init__(self):
        count = len(self.world.centers)
        if not self.cloud or len(self.cloud) % count:
            raise ValueError("Expected an equal number of cloud samples per obstacle")
        group = len(self.cloud) // count
        for i, point in enumerate(self.cloud):
            center = self.world.centers[i // group]
            if len(point) != self.world.dimension or any(
                not math.isfinite(v) or abs(v - c) > self.world.size / 2 + 1e-6
                for v, c in zip(point, center)
            ):
                raise ValueError("Cloud does not match ordered obstacle centers and box size")
        for path in self.paths:
            if len(path) < 2:
                raise ValueError("Each trajectory needs two or more points")
            self.world.validate(path, path[0], path[-1])
        if self.requested:
            self.world.query(*self.requested)

    def save(self, path: Path) -> None:
        write_json(
            path,
            dict(
                schema=1,
                dimension=self.world.dimension,
                size=self.world.size,
                centers=self.world.centers,
                cloud=self.cloud,
                paths=self.paths,
                requested=self.requested,
            ),
        )

    @classmethod
    def load(cls, path: Path) -> Scene:
        raw = read_json(path)
        if (
            type(raw.get("dimension")) is not int
            or raw.get("schema") != 1
            or raw.get("dimension") not in (2, 3)
        ):
            raise ValueError("Expected a Studio v1 scene in 2D or 3D")
        d = raw["dimension"]

        def rows(values):
            return tuple(vector(p, d) for p in values)

        world = World(d, rows(raw["centers"]), float(raw["size"]))
        query = raw.get("requested")
        if query is not None and len(query) != 2:
            raise ValueError("Expected a start and goal")
        return cls(
            world,
            rows(raw["cloud"]),
            tuple(rows(p) for p in raw["paths"]),
            (vector(query[0], d), vector(query[1], d)) if query else None,
        )


def sample_scene() -> Scene:
    start, goal = coordinates(SAMPLE / "start_goal.txt", 2)
    return Scene(
        World(2, coordinates(SAMPLE / "obstacle_centers.txt", 2), 0.06),
        coordinates(SAMPLE / "obstacle_cloud.txt", 2),
        (coordinates(SAMPLE / "waypoints.txt", 2),),
        (start, goal),
    )


def load_legacy(root: Path, index: int, dim: int, size: float) -> Scene:
    centers = coordinates(root / "obstacle_controls" / f"obstacle_control{index}.npy", dim)
    cloud = coordinates(root / "obs_cloud" / f"obs_cloud{index}.npy", dim)
    files = sorted((root / f"e{index}").glob("path[0-9]*.txt"))
    return Scene(World(dim, centers, size), cloud, tuple(coordinates(f, dim) for f in files))


def random_scene(dimension: int, seed: int, size: float, count: int) -> Scene:
    if dimension not in (2, 3) or not 1 <= count <= 100 or not 0 < size < 1:
        raise ValueError("Invalid scene settings")
    rng = Random(seed)
    centers: list[Point] = []
    for _ in range(5000):
        p = tuple(rng.uniform(size / 2, 1 - size / 2) for _ in range(dimension))
        if all(max(abs(a - b) for a, b in zip(p, other)) > size for other in centers):
            centers.append(p)
            if len(centers) == count:
                break
    if len(centers) != count:
        raise ValueError("Could not fit boxes. Reduce count or size.")
    world = World(dimension, tuple(centers), size)
    cloud = tuple(
        tuple(x + rng.uniform(-size / 2, size / 2) for x in c)
        for c in centers
        for _ in range(200)
    )
    return Scene(world, cloud)


def export_task(
    dest: Path, scene: Scene, path: PathPoints, start: Point, goal: Point, template: Path
) -> None:
    """Retain fixed pose components from a compatible Kautham box task."""
    scene.world.validate(path, start, goal)
    d = scene.world.dimension
    try:
        root = ET.parse(template).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Malformed task template: {exc}") from exc
    if root.tag != "Task" or not root.get("name") or len(root.findall("Transit")) != 1:
        raise ValueError("Expected a named, single-transit task")
    objects = root.findall("Initialstate/Object")
    by_name = {o.get("object"): o for o in objects}
    names = {f"plainbox_{i+1}" for i in range(len(scene.world.centers))}
    if (
        len(by_name) != len(objects)
        or None in by_name
        or names != {s for s in by_name if s and s.startswith("plainbox_")}
    ):
        raise ValueError("Template objects do not match the scene")
    for obj in objects:
        vector((obj.text or "").split(), 7)
    for i, c in enumerate(scene.world.centers, 1):
        obj = by_name[f"plainbox_{i}"]
        pose = vector((obj.text or "").split(), 7)
        obj.text = " ".join(map(str, c + pose[d:]))
    transit = root.find("Transit")
    if transit is None or not transit.findall("Conf"):
        raise ValueError("Missing template configuration")
    tail = vector((transit.findtext("Conf") or "").split(), 7)[d:]
    for node in transit.findall("Conf"):
        transit.remove(node)
    for p in path:
        ET.SubElement(transit, "Conf").text = " ".join(map(str, p + tail))
    ET.indent(root)
    publish(dest, ET.tostring(root, encoding="unicode", xml_declaration=True))
