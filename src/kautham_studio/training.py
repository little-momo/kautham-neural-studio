"""Optional PyTorch backend. Imports only inside a requested ML job."""

from __future__ import annotations

import math
import random
from pathlib import Path

import torch
from torch import nn

from .scene_data import Scene, write_json
from .model_store import digest, features, split, transitions, verify
from .settings import Settings
from .workflows import Report, new_run


def device_for(name: str) -> str:
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.insert(0, "mps")
    if torch.cuda.is_available():
        devices.insert(0, "cuda")
    if name == "auto":
        return devices[0]
    if name not in devices:
        raise ValueError(f"Device {name} unavailable. Choose auto or cpu.")
    return name


def network(name: str, dim: int) -> nn.Module:
    """Preserve the original sequential indices and state dictionary keys."""
    width = 2800 if dim == 2 else 6000
    layers = {
        "encoder": [width, 512, 256, 128, 28],
        "decoder": [28, 128, 256, 512, width],
        "planner": [28 + 2 * dim, 1280, 1024, 896, 768, 512, 384, 256, 256, 128, 64, 32, dim],
    }[name]
    blocks: list[nn.Module] = []
    for i, (source, target) in enumerate(zip(layers, layers[1:])):
        blocks.append(nn.Linear(source, target))
        if i < len(layers) - 2:
            blocks.append(nn.PReLU())
            if name == "planner" and i < 10:
                blocks.append(nn.Dropout())
    model = nn.Sequential()
    model.add_module("fc" if name == "planner" else name, nn.Sequential(*blocks))
    return model


def predictor_for(scene: Scene, cfg: Settings):
    dim = scene.world.dimension
    cloud = features(scene)
    device = device_for(cfg.device)
    folder = verify(Path(cfg.models), dim)

    def load(name):
        model = network(name, dim)
        state = torch.load(folder / f"{name}.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(state, strict=True)
        return model.to(device).eval()

    encoder, planner = load("encoder"), load("planner")
    with torch.inference_mode():
        code = encoder(torch.tensor(cloud, dtype=torch.float32, device=device))

    @torch.inference_mode()
    def predict(current, goal):
        coords = torch.tensor(current + goal, dtype=torch.float32, device=device)
        return tuple(planner(torch.cat((code, coords))).cpu().tolist())

    return predict


def batches(rows, size):
    batch = []
    for row in rows:
        batch.append(row)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def train(root: Path, cfg: Settings, report: Report) -> Path:
    train_files, holdout = split(root, cfg.dimension, cfg.seed)
    device = device_for(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    dest = new_run(cfg, "models")
    nets = {
        name: network(name, cfg.dimension).to(device)
        for name in ("encoder", "decoder", "planner")
    }
    encoder, decoder, planner = nets.values()
    mse = nn.MSELoss()
    history = []

    def tensor(rows):
        return torch.tensor(rows, dtype=torch.float32, device=device)

    def clouds(files):
        for group in batches(files, cfg.batch):
            yield tensor([features(Scene.load(file)) for file in group])

    def waypoint_batches(files):
        for file in files:
            scene = Scene.load(file)
            with torch.no_grad():
                code = encoder(tensor([features(scene)]))
            for group in batches(transitions(scene), cfg.batch):
                inputs, outputs = zip(*group)
                yield torch.cat([code.expand(len(group), -1), tensor(inputs)], dim=1), tensor(
                    outputs
                )

    def epoch(files, phase, optimizer=None):
        training = optimizer is not None
        encoder.train(training and phase == 0)
        decoder.train(training and phase == 0)
        planner.train(training and phase == 1)
        total = count = 0
        if training:
            rng.shuffle(files)
        data = clouds(files) if phase == 0 else waypoint_batches(files)
        with torch.set_grad_enabled(training):
            for batch in data:
                if training:
                    optimizer.zero_grad(set_to_none=True)
                if phase == 0:
                    x = batch.requires_grad_(training)
                    h = encoder(x)
                    loss = mse(decoder(h), x.detach())
                    objective = loss
                    if training:
                        # Rademacher probes estimate the encoder Jacobian norm.
                        probe = torch.empty_like(h).bernoulli_().mul_(2).sub_(1)
                        grad = torch.autograd.grad(h, x, probe, create_graph=True)[0]
                        objective = loss + 0.001 * grad.square().sum(dim=1).mean()
                else:
                    x, y = batch
                    objective = loss = mse(planner(x), y)
                if not torch.isfinite(objective).item():
                    raise ValueError("Non-finite loss. Check dataset and learning rate.")
                if training:
                    objective.backward()
                    optimizer.step()
                total += loss.detach().item() * len(x)
                count += len(x)
        if not count:
            raise ValueError("Empty training or validation split")
        return total / count

    for phase, keys in enumerate((("encoder", "decoder"), ("planner",))):
        optimizer = torch.optim.Adagrad(
            [p for k in keys for p in nets[k].parameters()], lr=cfg.learning_rate
        )
        best = math.inf
        for step in range(cfg.epochs):
            loss = epoch(train_files, phase, optimizer)
            score = epoch(holdout, phase)
            history.append(dict(phase=keys[0], epoch=step + 1, mse=loss, validation=score))
            if score < best:
                best = score
                for key in keys:
                    torch.save(nets[key].state_dict(), dest / f"{key}.pt")
            report(
                (phase + (step + 1) / cfg.epochs) / 2,
                f"{keys[0]} {step+1}/{cfg.epochs} · {device} · validation {score:.5g}",
                score,
            )
        for key in keys:
            nets[key].load_state_dict(
                torch.load(dest / f"{key}.pt", map_location="cpu", weights_only=True)
            )
            nets[key].eval()
    write_json(dest / "metrics.json", history)
    write_json(
        dest / "manifest.json",
        dict(
            dimension=cfg.dimension,
            device=device,
            source=str(root),
            holdout=[f.name for f in holdout],
            sha256={f.name: digest(f) for f in dest.glob("*.pt")},
        ),
    )
    return dest
