"""Regression suite for the dependency-free domain layer."""

import math
import sys
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kautham_studio.cli import main
from kautham_studio.scene_data import (
    SAMPLE,
    Scene,
    export_task,
    random_scene,
    sample_scene,
    read_json,
)
from kautham_studio.geometry import World, intersects, vector
from kautham_studio.integrations.kautham import unpack
from kautham_studio.workers import Job
from kautham_studio.model_store import features, split, transitions, verify
from kautham_studio.planning import plan, NoPath
from kautham_studio.settings import Settings
from kautham_studio.scene_renderer import pick, project, render
from kautham_studio.workflows import generate, endpoints


class GeometryTests(unittest.TestCase):
    def test_contact_is_blocked(self):
        w = World(2, ((0.5, 0.5),), 0.25)
        self.assertFalse(w.clear((0, 0.375), (1, 0.375)))
        self.assertTrue(w.clear((0, 0.37499), (1, 0.37499)))
        self.assertFalse(w.clear((0, 0), (0.375, 0.375)))
        self.assertFalse(w.clear((0, 0.1), (1.1, 0.1)))
        self.assertFalse(w.clear((0.5, 0.5), (0.5, 0.5)))

    def test_thin_obstacle(self):
        self.assertTrue(intersects((0.0, 0.0), (1.0, 1.0), (0.123456, 0.123456), 1e-8))

    def test_depth(self):
        w = World(3, ((0.5, 0.5, 0.5),), 0.2)
        self.assertTrue(w.clear((0, 0.5, 0.2), (1, 0.5, 0.2)))
        self.assertFalse(w.clear((0, 0.5, 0.5), (1, 0.5, 0.5)))

    def test_bidirectional_detour(self):
        for d in (2, 3):
            w = World(d, ((0.5,) * d,), 0.3)
            a, b = (0.1,) * d, (0.9,) * d
            path = plan(w, a, b)
            self.assertGreater(len(path), 2)
            self.assertEqual(path, plan(w, a, b))
            w.validate(path, a, b)

    def test_neural_policy_with_fake_predictions(self):
        w = World(2, ((0.5, 0.5),), 0.2)
        a, b = (0.1, 0.1), (0.9, 0.9)
        path = plan(w, a, b, predict=lambda left, right: (0.1, 0.9))
        self.assertEqual(path, (a, (0.1, 0.9), b))
        with self.assertRaises(NoPath):
            plan(w, a, b, predict=lambda left, right: (0.5, 0.5), budget=3)

    def test_repair(self):
        w = World(2, ((0.5, 0.5),), 0.2)
        a, b = (0.1, 0.1), (0.9, 0.9)
        route = plan(w, a, b, predict=lambda l, r: (0.5, 0.5), repair=True)
        w.validate(route, a, b)

    def test_invalid_points(self):
        for row in [(1,), (0.2, math.nan), (0.1, math.inf)]:
            with self.assertRaises(ValueError):
                vector(row, 2)
        with self.assertRaises(ValueError):
            plan(World(2, ((0.5, 0.5),), 0.2), (0.5, 0.5), (0.9, 0.9))

    def test_picking(self):
        for zoom in (0.5, 1.0, 2.0):
            point = (0.123, 0.456)
            xy = project(point, 0, zoom)
            self.assertLess(math.dist(point, pick(*xy, zoom)), 1e-12)

    def test_planner_response(self):
        raw = {(i, j): float(i + j) for i in range(3) for j in range(7)}
        self.assertEqual(unpack(raw, 2)[-1], (2, 3))
        del raw[1, 3]
        with self.assertRaises(ValueError):
            unpack(raw, 2)
        with self.assertRaises(NoPath):
            unpack({}, 3)


class DataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.cfg = Settings(output=str(self.tmp), environments=3, paths=3)
        self.scene = sample_scene()

    def generate(self, cfg):
        return generate(cfg, "Offline", lambda *args: None)

    def test_roundtrip(self):
        file = self.tmp / "sample.json"
        self.scene.save(file)
        self.assertEqual(Scene.load(file), self.scene)
        with self.assertRaises(FileExistsError):
            self.scene.save(file)

    def test_malformed_controls(self):
        raw = self.tmp / "bad.json"
        for text in [
            '{"seed":0,"seed":1}',
            '{"seed":true}',
            '{"size":NaN}',
            '{"device":"bad"}',
            '{"danger":123}',
            "[]",
            '__import__("os")',
        ]:
            raw.write_text(text)
            with self.assertRaises(ValueError):
                Settings.load(raw)

    def test_invalid_cloud(self):
        with self.assertRaises(ValueError):
            replace(self.scene, cloud=self.scene.cloud[::-1])

    def test_config(self):
        self.assertEqual(Settings.load(ROOT / "configs/default.json"), Settings())

    def test_prediction_export(self):
        scene = self.scene
        a, b = scene.requested
        dest = self.tmp / "result.xml"
        with self.assertRaises(ValueError):
            export_task(dest, scene, scene.paths[0], a, b, SAMPLE / "task.xml")
        self.assertFalse(dest.exists())
        route = plan(scene.world, a, b)
        export_task(dest, scene, route, a, b, SAMPLE / "task.xml")
        nodes = ET.parse(dest).findall("Transit/Conf")
        rows = [vector(n.text.split(), 7) for n in nodes]
        self.assertEqual(tuple(p[:2] for p in rows), route)
        self.assertEqual(rows[-1][:2], b)
        self.assertNotEqual(rows[-1][:2], scene.paths[0][-1])

    def test_generation_and_splits(self):
        for d in (2, 3):
            cfg = replace(self.cfg, dimension=d, boxes=7 if d == 2 else 10)
            root = self.generate(cfg)
            train, val = split(root, d, cfg.seed)
            self.assertEqual(len(train), 2)
            self.assertTrue(set(train).isdisjoint(val))
            self.assertEqual(len(val), 1)
            scene = Scene.load(val[0])
            self.assertEqual(len(features(scene)), 2800 if d == 2 else 6000)
            self.assertEqual(len(scene.paths), cfg.paths)
            for inp, target in transitions(scene):
                self.assertEqual(len(inp), 2 * d)
                self.assertEqual(len(target), d)
            self.assertEqual(read_json(root / "complete.json")["paths"], 9)
            ET.fromstring(render(scene, *endpoints(scene, 0)))

    def test_long_path(self):
        a, b = self.scene.requested
        path = tuple(tuple(x + (y - x) * i / 299 for x, y in zip(a, b)) for i in range(300))
        self.assertEqual(len(list(transitions(replace(self.scene, paths=(path,))))), 299)

    def test_duplicate_world(self):
        root = self.generate(self.cfg)
        (root / "scene_00001.json").write_bytes((root / "scene_00000.json").read_bytes())
        with self.assertRaises(ValueError):
            split(root, 2, 42)

    def test_reproducible(self):
        first = self.generate(self.cfg)
        second = self.generate(self.cfg)
        self.assertNotEqual(first, second)
        for path in first.glob("scene_*.json"):
            self.assertEqual(path.read_bytes(), (second / path.name).read_bytes())

    def test_density_limits(self):
        with self.assertRaises(ValueError):
            random_scene(2, 42, 0.9, 5)

    def test_reference_is_not_training_data(self):
        with self.assertRaises(FileNotFoundError):
            split(SAMPLE, 2, 42)

    def test_command(self):
        args = [
            "demo",
            "--svg",
            str(self.tmp / "scene.svg"),
            "--xml",
            str(self.tmp / "task.xml"),
        ]
        self.assertEqual(main(args), 0)
        self.assertTrue(ET.parse(self.tmp / "scene.svg").getroot().tag.endswith("svg"))

    def test_spawn_and_cleanup(self):
        job = Job("plan", self.cfg, "Offline", self.scene, *self.scene.requested)
        try:
            deadline = time.monotonic() + 10
            result = None
            while time.monotonic() < deadline and result is None:
                result = job.poll()
                time.sleep(0.01)
            self.assertEqual(result[0], "done")
            self.scene.world.validate(result[1], *self.scene.requested)
        finally:
            job.stop()
        self.assertFalse(job.process.is_alive())

    def test_cancel(self):
        job = Job("generate", replace(self.cfg, environments=10000), "Offline")
        job.stop()
        self.assertFalse(job.process.is_alive())
        self.assertFalse(list(self.tmp.rglob("complete.json")))

    def test_legacy_conversion(self):
        from kautham_studio.workflows import convert

        root = self.tmp / "legacy"
        for target, source in [
            ("e0/path0.txt", "waypoints.txt"),
            ("obs_cloud/obs_cloud0.npy", "obstacle_cloud.txt"),
            ("obstacle_controls/obstacle_control0.npy", "obstacle_centers.txt"),
        ]:
            f = root / target
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes((SAMPLE / source).read_bytes())
        dest = convert(root, self.cfg, lambda *args: None)
        self.assertEqual(Scene.load(dest / "scene_00000.json").paths, self.scene.paths)

    def test_manifest(self):
        for dim in (2, 3):
            self.assertEqual(verify(ROOT / "models/pretrained", dim).name, f"{dim}d")


if __name__ == "__main__":
    unittest.main()
