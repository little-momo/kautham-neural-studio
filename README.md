# Kautham Studio

A Python desktop workspace for generating box-world datasets, training MPNet and inspecting motion plans. Start with the included 2D scene or build a 3D world locally. ROS is optional.

[Quick start](#quick-start) · [Desktop](#desktop-workflow) · [Training](#train-and-compare-models) · [Architecture](#architecture) · [Repository layout](#repository-layout) · [Data formats](docs/operator_guide.md) · [Verification](#verification)

| 2D • Seven obstacles | 3D • Ten obstacles |
|:---:|:---:|
| ![A collision-checked 2D detour](docs/images/box_world_2d.svg) | ![An orthographic projection of a 3D plan](docs/images/box_world_3d.svg) |

The figures above come from the [offline planner and SVG renderer](scripts/render_examples.py). Mint marks the route, **S** the start and **G** the goal. The 2D figure uses a new query in the archived world. The 3D figure uses a seeded scene. Neither figure measures neural model performance.

> [!NOTE]
> The Python core runs without installed packages. Qt, PyTorch and ROS are separate integrations. Live robot behavior, model quality and GPU compatibility require independent verification.

## Quick start

Use Python 3.10 or newer. From the repository root, try the sample without an installation or network connection.

```sh
python3 -I -S -B main.py demo --svg outputs/preview.svg --xml outputs/route.xml
python3 -I -S -B main.py generate
python3 -I -S -B main.py --config configs/box_world_3d.json generate
python3 -I -S -B main.py verify
```

Open `outputs/preview.svg` locally. The quick start preserves the 29 historical waypoints as a dashed violet reference. The requested goal differs from the last recorded point. The offline planner finds a clear straight segment for this query, so the exported task contains **two computed endpoints**. Use fresh filenames on repeat runs. The exporter refuses to overwrite earlier results.

Each generation command prints a unique run directory. To inspect a generated scene, use `python3 main.py demo --scene RUN/scene_00000.json --svg another.svg`, replacing `RUN` with the printed directory. For custom XML export supply `--template` and `--xml` together.

### Install the desktop app

These setup commands install packages. Skip them for the dependency-free demo. On Windows, activate the environment with `.venv\Scripts\Activate.ps1`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[desktop]'
kautham-studio
```

Use `python -m pip install -r requirements.txt` for the desktop plus the ML backend. The [requirements file](requirements.txt) selects PySide6, PyTorch and NumPy. The optional extras are declared in [pyproject.toml](pyproject.toml). A source checkout also supports `python main.py`. Launch from the repository root to use the relative paths to the bundled checkpoints.

## Desktop workflow

| Workspace | What to do |
| --- | --- |
| **Scene** | Open a Studio JSON file, browse a generated run or import one legacy environment. Switch reference paths, toggle the cloud, zoom with the wheel and drag a 3D view to rotate. Export a vector snapshot with **Save SVG**. |
| **Generate** | Set the dimension, box count, side length, worlds and queries. Preview the first seeded environment, choose a backend and generate a dataset. |
| **Plan** | Click two free locations in 2D, or enter comma-separated coordinates in 2D or 3D. Select a planner and choose **Compute path**. Editing the query invalidates the result. |
| **Train** | Select a complete dataset or convert a compatible legacy directory. Choose the device, epochs per stage, learning rate and batch size. Watch validation error by epoch. |
| **Models** | Select a trusted model root or a completed training directory. Check SHA-256 values for the active dimension. |
| **Settings** | Set the output directory, seed, expansion budget and optional Kautham paths. Load or save validated JSON. |
| **Overview** | Inspect the active world and see which Python modules are discoverable without initializing them. |

For a nontrivial 2D detour, restore the sample and enter start `0.495435, 0.449491` and goal `0.651593, 0.788723`. Compute with **Offline**. The direct segment intersects a box. Try a different seed or increase the expansion budget if a search stalls.

### Planning modes

| Backend | Behavior |
| --- | --- |
| Offline | Grows alternating randomized trees from the endpoints. Checks every edge, connects visible branches and shortens the result. |
| MPNet | Encodes the ordered cloud and predicts alternating waypoints. Rejects blocked or out-of-bounds proposals. Reports a stall when neither frontier advances. |
| MPNet + repair | Uses the remaining search budget to connect stalled neural frontiers with the offline planner. |
| Kautham | Uses the problem XML and model directory selected in Settings. Requires a dedicated ROS 1 service and explicit confirmation. |

The local planners first check direct visibility. All outputs must satisfy the requested endpoints and the scene's closed-box collision checks. The geometry represents a point robot in a unit square or cube. It cannot certify motion for a physical robot, account for robot volume or replace Kautham replay.

**Export computed task XML** preserves fixed components of a compatible seven-value pose template and writes the computed route. The sample includes a template. Other worlds require a task with matching dimensions, box names, geometry and fixed orientations. **Save computed trajectory** exports one waypoint per line.

## Train and compare models

1. In **Generate**, create at least two distinct worlds. Use seven boxes for 2D or ten for 3D. The small defaults exercise the workflow. Model quality needs a representative dataset and independent evaluation.
2. In **Train**, choose the completed run, set the device and start training. Automatic device selection prefers CUDA, then Apple MPS, then CPU. Choose CPU explicitly if a backend lacks a required operation.
3. Inspect `metrics.json` for reconstruction and next-waypoint MSE. The validation plot resets between stages because the objectives differ. Validation holds out entire worlds.
4. Select the finished bundle in **Models**, choose an obstructed query, and compare MPNet and Offline with the same endpoints. Record failures as well as successful path lengths. A direct line-of-sight solution does not exercise the predictor.

| Model input | 2D | 3D |
| --- | ---: | ---: |
| Ordered cloud scalars | 2,800 | 6,000 |
| Encoder features | 28 | 28 |
| Features + current point + target | 32 | 34 |
| Predicted coordinates | 2 | 3 |

The autoencoder minimizes reconstruction error plus an estimated Jacobian penalty. The planner learns the next waypoint from successive trajectory pairs. The best validation checkpoint from each stage is retained. The six original final weights are stored in [models/pretrained](models/pretrained/) under new filenames. Their training distribution and predictive quality are unverified. Only open trusted bundles. Checksums detect changes against a manifest and cannot establish its origin.

## Architecture

```mermaid
flowchart TD
    UI[Qt 6 workspace] --> Job[Local worker process]
    CLI[Offline CLI] --> Core[Scene and planning workflows]
    Job --> Core
    Core --> Local[Offline trees]
    Core --> ML[Optional PyTorch]
    Core --> ROS[Opt-in Kautham adapter]
    Local --> Check[Endpoint and segment checks]
    ML --> Check
    ROS --> Check
    Check --> Files[Scene JSON and computed routes]
    Files --> Learn[Split by environment and train]
    Learn --> Models[Encoder, decoder and planner weights]
    Models --> ML
    Files --> Export[SVG, task XML and trajectory text]
```

The GUI owns the widgets. Planning, import, generation, model checks and training run in spawned processes. Workers report progress through a local pipe. Cancellation stops the active worker and leaves incomplete run directories identifiable. The app never starts or kills a ROS master.

See the [operator guide](docs/operator_guide.md) for configuration, result files, legacy imports, optional ROS integration and troubleshooting.

## Repository layout

| Directory | Purpose |
| --- | --- |
| [configs/](configs/) | Default settings and a 3D box-world profile |
| [src/kautham_studio/](src/kautham_studio/) | CLI, planning, geometry, training and background workers |
| [ui/](src/kautham_studio/ui/) | Qt main window, interactive scene canvas and theme |
| [integrations/](src/kautham_studio/integrations/) | Optional Kautham and ROS adapter |
| [datasets/box_world_2d/](src/kautham_studio/datasets/box_world_2d/) | One packaged scene with obstacle centers, point cloud, start and goal, waypoints and task XML |
| [models/pretrained/](models/pretrained/) | Separate 2D and 3D weight bundles with checksums |
| [docs/](docs/) · [scripts/](scripts/) | Operator guide, illustrations and their rendering script |
| [tests/](tests/) | Offline core tests and opt-in desktop and training checks |

The sample ships inside the Python package so the demo can find it outside the checkout. Generated runs default to `outputs/`. The [Git ignore rules](.gitignore) exclude local runs, the original archive, virtual environments and extra model checkpoints.

## Verification

Run the offline tests with Python's isolated mode and site packages disabled.

```sh
python3 -I -S -B tests/test_core.py
python3 -I -S -B scripts/render_examples.py
```

[CI](.github/workflows/offline_tests.yml) exercises the core and demo without downloading project dependencies. Optional desktop and CPU training smoke tests are disabled by default. Run them only in an environment prepared for those integrations, after installing the appropriate extras.

```sh
STUDIO_QT_TESTS=1 python tests/test_desktop.py
STUDIO_ML_TESTS=1 python tests/test_training.py
```

The optional training test uses newly generated fixtures. It never loads bundled weights. Neither suite exercises a live ROS service.
