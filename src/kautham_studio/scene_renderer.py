"""Shared SVG rendering and orthographic picking for desktop and offline reports."""

from __future__ import annotations
from itertools import product
from math import cos, sin
from .scene_data import Scene
from .geometry import PathPoints, Point


def project(p: Point, angle: float, zoom: float) -> tuple[float, float]:
    x, y = p[0] - 0.5, p[1] - 0.5
    if len(p) == 3:
        x, y = (x * cos(angle) - y * sin(angle)) * 0.66, (
            (p[2] - 0.5) * 0.82 + (x * sin(angle) + y * cos(angle)) * 0.42
        ) * 0.66
    return 300 + x * 500 * zoom, 300 - y * 500 * zoom


def pick(x: float, y: float, zoom: float) -> Point:
    return (0.5 + (x - 300) / (500 * zoom), 0.5 + (300 - y) / (500 * zoom))


def render(
    scene: Scene,
    start: Point,
    goal: Point,
    path: PathPoints = (),
    angle: float = 0.65,
    zoom: float = 1,
    reference: bool = True,
    cloud: bool = True,
) -> str:
    dim = scene.world.dimension
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 600" width="600" height="600">',
        '<rect width="600" height="600" fill="#0d1c2b"/>',
    ]

    def line(points, color, width=1, extra=""):
        coords = " ".join("%.2f,%.2f" % project(p, angle, zoom) for p in points)
        svg.append(
            f'<polyline points="{coords}" stroke="{color}" stroke-width="{width}" fill="none" stroke-linejoin="round" {extra}/>'
        )

    def dot(p, color, r):
        x, y = project(p, angle, zoom)
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>')

    def box(center, size, color):
        for signs in product((-1, 1), repeat=dim):
            a = tuple(v + s * size / 2 for v, s in zip(center, signs))
            for i, s in enumerate(signs):
                if s < 0:
                    b = list(a)
                    b[i] += size
                    line([a, b], color, 1.25)

    z = () if dim == 2 else (0.0,)
    for i in range(11):
        u = i / 10
        line([(0, u) + z, (1, u) + z], "#203648")
        line([(u, 0) + z, (u, 1) + z], "#203648")
    box((0.5,) * dim, 1, "#3c566c")
    if cloud:
        for p in scene.cloud:
            dot(p, "#659be2", 1.05)
    for c in scene.world.centers:
        box(c, scene.world.size, "#98c6ff")
    if reference and scene.paths:
        line(scene.paths[0], "#b7a0ee", 2, 'stroke-dasharray="5 4"')
    if path:
        line(path, "#4aebc0", 3)
        for p in path[1:-1]:
            dot(p, "#b0ffe9", 3)
    for p, label, color in [(start, "S", "#4aebc0"), (goal, "G", "#ffbc6c")]:
        dot(p, "#0d1c2b", 10)
        dot(p, color, 8)
        x, y = project(p, angle, zoom)
        svg.append(
            f'<text x="{x-4.4:.2f}" y="{y+4:.2f}" font-family="sans-serif" font-weight="bold" font-size="12" fill="#0d1c2b">{label}</text>'
        )
    return "".join(svg) + "</svg>"
