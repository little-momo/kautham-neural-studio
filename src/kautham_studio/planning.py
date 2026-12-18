"""Bounded bidirectional planning with explicit offline and learned policies."""

from __future__ import annotations

from math import dist
from random import Random
from typing import Callable

from .geometry import PathPoints, Point, World

Predictor = Callable[[Point, Point], Point]


class NoPath(RuntimeError):
    """The planner exhausted its budget without a verified connection."""


def shorten(world: World, path: PathPoints) -> PathPoints:
    result = [path[0]]
    index = 0
    while index < len(path) - 1:
        for j in range(len(path) - 1, index, -1):
            if world.clear(path[index], path[j]):
                result.append(path[j])
                index = j
                break
        else:
            raise NoPath("Cannot shorten a disconnected path")
    return tuple(result)


def plan(
    world: World,
    start: Point,
    goal: Point,
    *,
    seed: int = 42,
    budget: int = 1500,
    predict: Predictor | None = None,
    repair: bool = False,
) -> PathPoints:
    """Alternate trees. Optional repair reconnects stalled neural frontiers locally."""
    world.query(start, goal)
    if world.clear(start, goal):
        return start, goal
    rng = Random(seed)
    trees: list[dict[Point, Point | None]] = [{start: None}, {goal: None}]

    def branch(side: int, p: Point) -> list[Point]:
        nodes = [p]
        while (parent := trees[side][nodes[-1]]) is not None:
            nodes.append(parent)
        return nodes

    misses = 0
    for step in range(budget):
        side = step % 2
        tree, other = trees[side], trees[1 - side]
        target = next(reversed(other))
        if predict is None:
            sample = tuple(rng.random() for _ in range(world.dimension))
            base = min(tree, key=lambda p: dist(p, sample))
            ratio = min(1.0, 0.12 / max(dist(base, sample), 1e-12))
            point = tuple(x + ratio * (y - x) for x, y in zip(base, sample))
        else:
            base = next(reversed(tree))
            point = tuple(predict(base, target))
        if point in tree or not world.clear(base, point):
            misses += 1
            if predict is not None and misses >= 2:
                if repair and step + 1 < budget:
                    left, right = next(reversed(trees[0])), next(reversed(trees[1]))
                    middle = plan(world, left, right, seed=seed, budget=budget - step - 1)
                    route = branch(0, left)[::-1] + list(middle[1:-1]) + branch(1, right)
                    path = shorten(world, tuple(route))
                    world.validate(path, start, goal)
                    return path
                # An evaluation-mode network would now see the same two inputs.
                raise NoPath("Both neural expansions stalled. Try the offline planner.")
            continue
        misses = 0
        tree[point] = base
        nearest = min(other, key=lambda p: dist(p, point))
        if world.clear(point, nearest):
            route = branch(side, point)[::-1] + branch(1 - side, nearest)
            if side:
                route.reverse()
            path = shorten(world, tuple(route))
            world.validate(path, start, goal)
            return path
    raise NoPath(f"No verified path within {budget} expansions")
