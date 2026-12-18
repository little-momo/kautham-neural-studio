"""Render the two README scenes without Qt, model loading or a planner service."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from kautham_studio.scene_data import sample_scene, random_scene
from kautham_studio.planning import plan
from kautham_studio.scene_renderer import render
from kautham_studio.workflows import endpoints


def main():
    for scene in (sample_scene(), random_scene(3, 42, 0.14, 10)):
        a, b = endpoints(scene, 1)
        route = plan(scene.world, a, b)
        svg = render(scene, a, b, route, reference=False)
        target = HERE.parent / "docs/images" / f"box_world_{scene.world.dimension}d.svg"
        target.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
