"""Opt-in ROS 1 adapter for a dedicated, externally managed Kautham node."""

from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path

from ..geometry import World, vector
from ..settings import Settings
from ..planning import NoPath


def unpack(raw, dim):
    if not raw:
        raise NoPath("Kautham found no solution")
    width = max(j for i, j in raw) + 1
    length = max(i for i, j in raw) + 1
    if width < dim or length < 2 or len(raw) != width * length:
        raise ValueError("Incomplete Kautham response")
    return tuple(vector((raw[i, j] for j in range(dim)), dim) for i in range(length))


@contextmanager
def problem(world: World, cfg: Settings):
    if not Path(cfg.problem).is_file() or not cfg.model_dir or not Path(cfg.model_dir).is_dir():
        raise ValueError("Select a Kautham problem XML and models directory")
    import rospy
    import kautham_py.kautham_python_interface as api

    if not rospy.core.is_initialized():
        rospy.init_node("kautham_studio", anonymous=True, disable_signals=True)
    rospy.wait_for_service("/kautham_node/OpenProblem", timeout=cfg.ros_timeout)
    if (
        api.kOpenProblem(
            str(Path(cfg.model_dir).resolve()) + "/", str(Path(cfg.problem).resolve())
        )
        is False
    ):
        raise RuntimeError("Kautham rejected this problem")
    try:
        if api.kSetObstaclesConfig([v for c in world.centers for v in c]) is False:
            raise RuntimeError("Kautham rejected obstacle controls")
        names = {n for n in api.kGetObstaclesNames() if n.startswith("plainbox_")}
        if names != {f"plainbox_{i+1}" for i in range(len(world.centers))}:
            raise ValueError("Box count differs from Kautham problem")
        for i, center in enumerate(world.centers, 1):
            actual = vector(
                api.kGetObstaclePos(f"plainbox_{i}")[: world.dimension], world.dimension
            )
            if any(abs(x - y) > 1e-5 for x, y in zip(actual, center)):
                raise ValueError("Kautham model uses a different coordinate frame")

        def solve(start, goal, seed):
            if not api.kSetQuery(list(start), list(goal)):
                raise NoPath("Kautham rejected query")
            return unpack(api.kGetPath(0), world.dimension)

        yield solve
    finally:
        api.kCloseProblem()
