"""Spawn one local process per expensive operation, reporting over a one-way pipe."""

from __future__ import annotations
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

from .scene_data import Scene, load_legacy
from .settings import Settings
from .workflows import convert, generate, solve


def run_job(pipe, action: str, cfg: Settings, engine: str, args: tuple):
    def report(fraction, message, loss=None):
        pipe.send(("progress", fraction, message, loss))

    try:
        if action == "generate":
            result = generate(cfg, engine, report)
        elif action == "convert":
            result = convert(args[0], cfg, report)
        elif action == "train":
            from .training import train

            result = train(args[0], cfg, report)
        elif action == "plan":
            result = solve(*args, cfg, engine)
        elif action == "verify":
            from .model_store import verify

            result = verify(Path(cfg.models), cfg.dimension)
        elif action == "load":
            result = Scene.load(args[0])
        elif action == "legacy":
            result = load_legacy(args[0], args[1], cfg.dimension, cfg.size)
        else:
            raise ValueError("Invalid operation")
        pipe.send(("done", result))
    except (BrokenPipeError, EOFError):
        return
    except Exception as exc:
        pipe.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        pipe.close()


class Job:
    def __init__(self, action: str, cfg: Settings, engine: str, *args):
        self.action = action
        self.timeout = (
            cfg.ros_timeout if engine == "Kautham" and action in ("generate", "plan") else None
        )
        ctx = get_context("spawn")
        self.channel, output = ctx.Pipe(duplex=False)
        self.process = ctx.Process(target=run_job, args=(output, action, cfg, engine, args))
        self.process.start()
        output.close()
        self.last_update = monotonic()

    def poll(self):
        if self.channel.poll():
            self.last_update = monotonic()
            try:
                return self.channel.recv()
            except EOFError:
                return ("error", "Worker exited before completing the operation")
        if self.timeout and monotonic() - self.last_update > self.timeout:
            return ("error", "Kautham progress timeout. Check the dedicated service.")
        return None

    def stop(self):
        self.process.join(0.05)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(0.4)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.channel.close()
