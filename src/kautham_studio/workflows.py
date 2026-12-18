"""Workflows communicate progress through a callback without importing Qt."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from random import Random
from typing import Callable
from uuid import uuid4

from .scene_data import Scene, random_scene, write_json
from .geometry import Point, PathPoints
from .planning import NoPath, plan
from .settings import Settings

Report = Callable[[float, str, float | None], None]


def new_run(settings: Settings, kind: str) -> Path:
    root = Path(settings.output).expanduser() / f"{kind}-{uuid4().hex[:12]}"
    root.mkdir(parents=True)
    write_json(root / "settings.json", asdict(settings))
    return root


def endpoints(scene: Scene, seed: int) -> tuple[Point, Point]:
    rng = Random(seed)
    for _ in range(1000):
        a = tuple(rng.random() for _ in range(scene.world.dimension))
        b = tuple(rng.random() for _ in range(scene.world.dimension))
        if a != b and scene.world.clear(a, a) and scene.world.clear(b, b):
            return a, b
    raise NoPath("Unable to sample two free points")


def solve(scene: Scene, start: Point, goal: Point, cfg: Settings, engine: str) -> PathPoints:
    scene.world.query(start, goal)
    if engine == "Kautham":
        from .integrations.kautham import problem

        with problem(scene.world, cfg) as query:
            path = query(start, goal, cfg.seed)
    else:
        predictor = None
        if engine in ("MPNet", "MPNet + repair"):
            from .training import predictor_for

            predictor = predictor_for(scene, cfg)
        elif engine != "Offline":
            raise ValueError("Unknown planner")
        path = plan(
            scene.world,
            start,
            goal,
            seed=cfg.seed,
            budget=cfg.expansions,
            predict=predictor,
            repair=engine == "MPNet + repair",
        )
    scene.world.validate(path, start, goal)
    return path


def generate(cfg: Settings, engine: str, report: Report) -> Path:
    if engine not in ("Offline", "Kautham"):
        raise ValueError("Choose Offline or Kautham to generate training labels")
    root = new_run(cfg, "dataset")
    attempts = 0
    for i in range(cfg.environments):
        rng = Random(f"{cfg.seed}:{i}")
        scene = random_scene(cfg.dimension, rng.getrandbits(64), cfg.size, cfg.boxes)
        paths = []
        if engine == "Kautham":
            from .integrations.kautham import problem

            context = problem(scene.world, cfg)
        else:

            def local(a, b, seed, world=scene.world):
                return plan(world, a, b, seed=seed, budget=cfg.expansions)

            context = nullcontext(local)
        with context as query:
            for j in range(cfg.paths):
                for _ in range(cfg.attempts):
                    attempts += 1
                    a, b = endpoints(scene, rng.getrandbits(64))
                    try:
                        path = query(a, b, rng.getrandbits(64))
                    except NoPath:
                        continue
                    scene.world.validate(path, a, b)
                    paths.append(path)
                    break
                else:
                    raise NoPath(f"Environment {i+1}, path {j+1} failed. Partial run: {root}")
                report(
                    (i * cfg.paths + j + 1) / (cfg.paths * cfg.environments),
                    f"World {i+1}/{cfg.environments} · path {j+1}/{cfg.paths}",
                    None,
                )
        replace(scene, paths=tuple(paths)).save(root / f"scene_{i:05d}.json")
    write_json(
        root / "complete.json",
        dict(
            engine=engine,
            scenes=cfg.environments,
            paths=cfg.environments * cfg.paths,
            attempts=attempts,
        ),
    )
    return root


def convert(root: Path, cfg: Settings, report: Report) -> Path:
    """Convert numbered legacy worlds without changing any input files."""
    from .scene_data import load_legacy

    indices = sorted(
        int(p.name[1:])
        for p in root.iterdir()
        if p.is_dir() and p.name.startswith("e") and p.name[1:].isdigit()
    )
    if not indices:
        raise ValueError("No numbered environment directories found")
    dest = new_run(cfg, "import")
    count = 0
    for i, index in enumerate(indices):
        scene = load_legacy(root, index, cfg.dimension, cfg.size)
        if not scene.paths:
            raise ValueError(f"Environment {index} has no trajectories")
        scene.save(dest / f"scene_{i:05d}.json")
        count += len(scene.paths)
        report((i + 1) / len(indices), f"Imported e{index}", None)
    write_json(
        dest / "complete.json",
        dict(engine="legacy", scenes=len(indices), paths=count, indices=indices),
    )
    return dest
