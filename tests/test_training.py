"""Opt-in CPU smoke test. Only uses newly generated local worlds and weights."""

import os
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(os.getenv("STUDIO_ML_TESTS") == "1", "PyTorch checks are opt-in")
class LearningTests(unittest.TestCase):
    def test_cpu_round_trip(self):
        from dataclasses import replace
        from kautham_studio.settings import Settings
        from kautham_studio.workflows import generate, endpoints
        from kautham_studio.training import train, predictor_for
        from kautham_studio.scene_data import Scene

        def report(*args):
            pass

        with tempfile.TemporaryDirectory() as temp:
            cfg = Settings(environments=2, paths=2, epochs=1, device="cpu", output=temp)
            dataset = generate(cfg, "Offline", report)
            model = train(dataset, cfg, report)
            scene = Scene.load(Path(dataset) / "scene_00000.json")
            predict = predictor_for(scene, replace(cfg, models=str(model)))
            query = endpoints(scene, 42)
            self.assertEqual(len(predict(*query)), 2)
            self.assertEqual(predict(*query), predict(*query))
