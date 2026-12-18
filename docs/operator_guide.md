# Operator guide

## Settings

[Default settings](../configs/default.json) and [a 3D example](../configs/box_world_3d.json) are ordinary JSON. The application rejects unknown keys, duplicate keys, non-finite sizes and invalid counts. Relative paths use the launch directory. To load a profile at startup, run `python main.py --config configs/box_world_3d.json gui`. The opening scene is always the bundled 2D example. Click **Generate → Preview first world** to apply generation settings.

| Keys | Meaning |
| --- | --- |
| dimension, boxes, size | Workspace dimension, number of non-overlapping box obstacles and side length in normalized units |
| seed | Local sampling and training seed. External planners and GPU kernels can have independent sources of randomness. |
| environments, paths | Number of scenes and successful paths required per scene |
| attempts, expansions | Maximum fresh queries per requested trajectory and search steps per local plan |
| epochs, batch, learning_rate | Epochs per stage, maximum batch size and Adagrad learning rate |
| device | auto, cpu, cuda or mps |
| output, models | Parent folder for new runs and root of the selected model bundle |
| problem, model_dir, ros_timeout | Kautham problem XML, Kautham models folder and GUI timeout in seconds between progress events |

Changing generation controls affects the next preview or run. Planning follows the currently displayed scene. Training derives dimension from the selected dataset.

## Files and recovery

Each run has a unique directory. Files are written locally. Use a filesystem supporting hard links for exclusive publication of finished files.

```text
outputs/
├── dataset-<id>/
│   ├── settings.json
│   ├── scene_00000.json
│   ├── scene_00001.json
│   └── complete.json
└── models-<id>/
    ├── settings.json
    ├── encoder.pt
    ├── decoder.pt
    ├── planner.pt
    ├── metrics.json
    └── manifest.json
```

A version 1 scene contains the following fields.

| Field | Shape or meaning |
| --- | --- |
| schema | Integer 1 |
| dimension, size | Coordinate width and obstacle side length |
| centers | One XY or XYZ row per box |
| cloud | Equal-sized contiguous groups in center order. Studio generates 200 points per box. |
| paths | Variable-length arrays of waypoint rows, including first and last points |
| requested | Optional start and goal for the first reference, or null |

Generated scene queries use the saved endpoints. The historical sample separately records the requested query because the reference stops short. A saved scene retains its reference paths. Export a newly computed result separately from Plan.

A dataset is eligible for training only after its completion marker is written. Training checks for duplicate environments, consistent counts and expected input shapes. The split holds out one fifth of the environments rounded down, with a minimum of one. Imported paths use their first and last recorded waypoints as labels. Inspect incomplete historical trajectories before using them for training.

Cancelling an operation can leave partial outputs. Keep completed scene files for inspection and start a fresh run to retrain. A model directory is complete when its manifest is published. Model bundles are separate from the installed wheel. Run from a checkout or select a trusted bundle in Models.

## Import an older dataset

Set the dimension and side length under Generate before importing. Use Scene for an individual environment or Train for conversion of a whole dataset. Choose a folder with this structure.

```text
dataset/
├── obstacle_controls/obstacle_control0.npy
├── obs_cloud/obs_cloud0.npy
└── e0/path0.txt
```

Indices may be nonconsecutive. Each environment needs matching centers and an ordered obstacle cloud. Coordinates can be flattened whitespace-separated text, including historical text stored with an NPY suffix. True binary NPY arrays require NumPy. Loading object arrays with pickle is disabled. Coordinates must already be normalized. Verify scene scale before importing.

## Optional Kautham adapter

Use a separate, dedicated ROS 1 workspace with a compatible Python 3.10+ interpreter, `rospy` and `kautham_py.kautham_python_interface`. An older ROS Python environment may need a separately built adapter. Studio does not install, start or configure these services.

1. Set the XML problem and Kautham model directory in Settings. Use a dedicated service exposing `/kautham_node/OpenProblem`.
2. Confirm the selected problem supports normalized box positions in the same order and scale as the scene. Objects must be named `plainbox_1` through `plainbox_N`. The Python wrapper must return a dense zero-based mapping from waypoint and component indices to scalar values.
3. Select Kautham under Generate or Plan. Only approve the prompt when you intend to change the active problem. The adapter checks reported centers and requests closure after normal completion.
4. Check the service state after cancellation or timeout. Terminating the local worker cannot guarantee cleanup of a remote problem. Validate the actual robot geometry and replay the task before interpreting the path as feasible.

## Failure modes

- **Neural expansion stalled** — Check coordinate normalization and the bundle dimension. Use the repair mode or Offline for a geometric baseline.
- **No path within budget** — Increase the expansion count or choose new endpoints. Failure within the budget does not establish that the problem is infeasible.
- **Model mismatch** — Verify the selected directory and dimension. Do not bypass restricted checkpoint loading.
- **Cloud does not match centers** — Check sample grouping, units and obstacle side length.
- **No completed dataset** — Select the run containing `complete.json`, not the parent output folder.
