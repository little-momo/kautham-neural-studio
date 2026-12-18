"""Launch the desktop workspace or exercise selected local workflows."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .scene_data import SAMPLE, Scene, export_task, publish, sample_scene
from .model_store import verify
from .settings import Settings
from .scene_renderer import render
from .workflows import endpoints, generate, solve


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="kautham-studio")
    parser.add_argument("--config", type=Path)
    tasks = parser.add_subparsers(dest="command")
    tasks.add_parser("gui", help="Open the Qt workspace")
    tasks.add_parser("generate", help="Generate a local dataset with no ROS connection")
    tasks.add_parser("verify", help="Verify checkpoint hashes without loading weights")
    demo = tasks.add_parser("demo", help="Plan in the bundled 2D world")
    demo.add_argument("--scene", type=Path, help="Use a Studio JSON scene instead")
    demo.add_argument("--svg", type=Path)
    demo.add_argument("--xml", type=Path)
    demo.add_argument("--template", type=Path)
    args = parser.parse_args(argv)
    try:
        cfg = Settings.load(args.config) if args.config else Settings()
        if args.command == "demo":
            scene = Scene.load(args.scene) if args.scene else sample_scene()
            if scene.requested:
                a, b = scene.requested
            elif scene.paths:
                a, b = scene.paths[0][0], scene.paths[0][-1]
            else:
                a, b = endpoints(scene, cfg.seed)
            path = solve(scene, a, b, cfg, "Offline")
            if args.xml:
                if args.scene and not args.template:
                    raise ValueError("Supply --template for a custom scene")
                export_task(args.xml, scene, path, a, b, args.template or SAMPLE / "task.xml")
            if args.svg:
                publish(args.svg, render(scene, a, b, path))
            print(f"Verified {len(path)} waypoints in {scene.world.dimension}D")
        elif args.command == "verify":
            print(verify(Path(cfg.models), cfg.dimension))
        elif args.command == "generate":
            print(
                generate(
                    cfg, "Offline", lambda _, message, loss: print(message, file=sys.stderr)
                )
            )
        else:
            from .ui.main_window import start

            return start(cfg)
        return 0
    except ModuleNotFoundError as error:
        print(f"Missing {error.name}. Install the desktop extra or use demo.", file=sys.stderr)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
    return 1
