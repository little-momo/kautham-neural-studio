"""Kautham Studio desktop workspace. The main thread owns all Qt widgets."""

from __future__ import annotations
from dataclasses import asdict, replace
from importlib.util import find_spec
from math import dist
from pathlib import Path

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..scene_data import SAMPLE, Scene, export_task, publish, random_scene, sample_scene, write_json
from ..geometry import vector
from ..workers import Job
from ..settings import Settings
from ..scene_renderer import render
from ..workflows import endpoints
from .scene_canvas import Canvas, Chart
from .theme import STYLE


def label(text, style="hint"):
    widget = QLabel(text)
    widget.setObjectName(style)
    widget.setWordWrap(True)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    return widget


def combo(*values):
    widget = QComboBox()
    widget.addItems(values)
    return widget


class Studio(QMainWindow):
    def __init__(self, settings: Settings):
        super().__init__()
        self.setWindowTitle("Kautham Studio")
        self.resize(1230, 810)
        self.setMinimumSize(930, 660)
        self.job = None
        self.route = ()
        self.scene = sample_scene()
        self.fields = {}
        self.training_root = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll_job)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        self.workspace = QWidget()
        layout.addWidget(self.workspace, 1)
        body = QVBoxLayout(self.workspace)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(14)
        header = QHBoxLayout()
        body.addLayout(header)
        header.addWidget(label("Kautham Studio", "brand"))
        header.addStretch()
        self.pages = QStackedWidget()
        self.pages.setFixedWidth(342)
        self.nav = QButtonGroup(self)
        for i, title in enumerate(
            ("Scene", "Generate", "Plan", "Train", "Models", "Settings", "Overview")
        ):
            tab = QPushButton(title)
            tab.setCheckable(True)
            self.nav.addButton(tab, i)
            header.addWidget(tab)
        self.nav.idClicked.connect(self.pages.setCurrentIndex)
        row = QHBoxLayout()
        body.addLayout(row, 1)
        view = QVBoxLayout()
        row.addLayout(view, 1)
        row.addWidget(self.pages)
        self.summary = label("", "heading")
        view.addWidget(self.summary)
        self.canvas = Canvas()
        self.canvas.selected.connect(self.pick_point)
        view.addWidget(self.canvas, 1)
        tools = QHBoxLayout()
        view.addLayout(tools)
        self.cloud = QCheckBox("Obstacle cloud")
        self.reference = QCheckBox("Reference")
        for box in (self.cloud, self.reference):
            box.setChecked(True)
            box.toggled.connect(self.draw)
            tools.addWidget(box)
        tools.addStretch()
        self.button(tools, "Reset view", self.canvas.reset)
        self.button(tools, "Save SVG", self.save_svg)
        self.build_pages()
        self.route_index.valueChanged.connect(self.select_reference)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)
        bottom = QHBoxLayout()
        layout.addLayout(bottom)
        self.status = label("Ready · Local mode")
        bottom.addWidget(self.status, 1)
        self.cancel = self.button(bottom, "Cancel job", self.cancel_job)
        self.cancel.setEnabled(False)
        self.apply(settings)
        self.set_scene(self.scene)
        self.go(0)

    def guard(self, fn):
        try:
            fn()
        except Exception as exc:
            self.status.setText(str(exc))
            QMessageBox.warning(self, "Could not complete operation", str(exc))

    def button(self, box, text, fn, primary=False):
        b = QPushButton(text)
        if primary:
            b.setObjectName("primary")
        b.clicked.connect(lambda checked=False: self.guard(fn))
        box.addWidget(b)
        return b

    def go(self, index):
        self.nav.button(index).setChecked(True)
        self.pages.setCurrentIndex(index)

    def panel(self, title, description):
        area = QScrollArea()
        area.setWidgetResizable(True)
        page = QWidget()
        box = QVBoxLayout(page)
        box.setAlignment(Qt.AlignmentFlag.AlignTop)
        box.setSpacing(12)
        box.addWidget(label(title, "heading"))
        box.addWidget(label(description))
        area.setWidget(page)
        self.pages.addWidget(area)
        return box

    def fields_for(self, box, rows):
        form = QFormLayout()
        box.addLayout(form)
        for key, title, limits in rows:
            if limits is None:
                field = QLineEdit()
            elif isinstance(limits[0], str):
                field = combo(*limits)
            elif isinstance(limits[0], float):
                field = QDoubleSpinBox()
                field.setDecimals(7)
                field.setRange(*limits)
                field.setSingleStep(0.001)
            else:
                field = QSpinBox()
                field.setRange(*limits)
            form.addRow(title, field)
            self.fields[key] = field

    def build_pages(self):
        box = self.panel(
            "Scene inspector",
            "Scroll to zoom. Drag to rotate in 3D. Use Plan to place endpoints.",
        )
        self.details = label("")
        box.addWidget(self.details)
        self.route_index = QSpinBox()
        self.route_index.setPrefix("Reference path  ")
        box.addWidget(self.route_index)
        self.button(box, "Open dataset run", self.open_run)
        self.button(box, "Open scene JSON", self.load_scene, True)
        self.button(box, "Import legacy dataset", self.legacy)
        self.button(box, "Restore bundled 2D scene", lambda: self.set_scene(sample_scene()))
        self.button(box, "Save scene JSON", self.save_scene)
        self.button(box, "Plan a route →", lambda: self.go(2))

        box = self.panel(
            "Dataset generation",
            "Create normalized box worlds. Offline uses a local bidirectional tree planner. Kautham requires a dedicated ROS service.",
        )
        self.generator = combo("Offline", "Kautham")
        box.addWidget(self.generator)
        self.fields_for(
            box,
            [
                ("dimension", "Dimensions", (2, 3)),
                ("boxes", "Boxes", (1, 100)),
                ("size", "Box side", (0.0000001, 0.9999999)),
                ("environments", "Worlds", (1, 10000)),
                ("paths", "Paths / world", (1, 10000)),
                ("attempts", "Attempts / path", (1, 100)),
            ],
        )
        self.fields["dimension"].valueChanged.connect(
            lambda d: self.fields["boxes"].setValue(7 if d == 2 else 10)
        )
        self.button(box, "Preview first world", self.preview)
        self.button(
            box,
            "Generate dataset",
            lambda: self.launch("generate", self.generator.currentText()),
            True,
        )
        box.addWidget(
            label(
                "MPNet expects seven boxes in 2D or ten in 3D. Preview and generation use the seed in Settings."
            )
        )

        box = self.panel(
            "Path planning",
            "Choose an endpoint then click the 2D canvas, or enter coordinates separated by commas. Use XYZ for 3D.",
        )
        self.engine = combo("Offline", "MPNet", "MPNet + repair", "Kautham")
        self.pick = combo("Set start", "Set goal")
        box.addWidget(self.engine)
        box.addWidget(self.pick)
        self.start = QLineEdit()
        self.goal = QLineEdit()
        for title, field in [("Start", self.start), ("Goal", self.goal)]:
            box.addWidget(label(title))
            box.addWidget(field)
            field.textChanged.connect(self.invalidate)
        self.button(box, "New free endpoints", self.random_query)
        self.button(box, "Compute path", self.compute, True)
        self.engine.currentTextChanged.connect(self.invalidate)
        self.result = label("")
        box.addWidget(self.result)
        self.export = self.button(box, "Export computed task XML", self.export_xml)
        self.save_route = self.button(box, "Save computed trajectory", self.export_path)

        box = self.panel(
            "Model training",
            "Train the autoencoder, then the waypoint predictor. Validation holds out whole environments.",
        )
        self.training_label = label("Generate or select a completed Studio dataset.")
        box.addWidget(self.training_label)
        self.button(box, "Choose dataset directory", self.choose_training)
        self.button(box, "Convert legacy dataset", self.convert_training)
        self.fields_for(
            box,
            [
                ("epochs", "Epochs / stage", (1, 10000)),
                ("batch", "Batch size", (1, 4096)),
                ("learning_rate", "Learning rate", (0.0000001, 0.9999999)),
                ("device", "Compute", ("auto", "cpu", "cuda", "mps")),
            ],
        )
        self.button(box, "Start training", self.train, True)
        box.addWidget(label("Validation MSE · current stage"))
        self.chart = Chart()
        box.addWidget(self.chart)

        box = self.panel(
            "Model library",
            "Use a model root with 2d and 3d subfolders or a completed training run. Only select weights you trust.",
        )
        self.fields_for(box, [("models", "Folder", None)])
        self.button(box, "Choose model folder", lambda: self.choose("models"))
        self.button(
            box, "Verify current bundle", lambda: self.launch("verify", "Offline"), True
        )
        box.addWidget(
            label(
                "Integrity checks compare file hashes with the local manifest. They do not establish authorship. Inference uses restricted weight loading."
            )
        )
        self.model_info = label("")
        box.addWidget(self.model_info)

        box = self.panel(
            "Workspace settings", "Settings remain local. Save a new JSON file to reuse them."
        )
        self.fields_for(
            box,
            [
                ("seed", "Seed", (0, 2147483647)),
                ("expansions", "Search budget", (1, 10000)),
                ("output", "Run folder", None),
            ],
        )
        self.button(box, "Choose run folder", lambda: self.choose("output"))
        box.addWidget(label("Optional Kautham integration · external ROS 1"))
        self.fields_for(
            box,
            [
                ("problem", "Problem XML", None),
                ("model_dir", "Model folder", None),
                ("ros_timeout", "Timeout (s)", (1, 3600)),
            ],
        )
        self.button(box, "Choose problem XML", self.problem)
        self.button(box, "Choose Kautham models", lambda: self.choose("model_dir"))
        self.button(box, "Load settings", self.load_settings)
        self.button(box, "Save settings as…", self.save_settings)

        box = self.panel("Overview", "Local workspace · No service connection on startup")
        self.dashboard = label("")
        box.addWidget(self.dashboard)
        box.addWidget(label("Python packages", "heading"))
        for module in ("torch", "numpy", "rospy", "kautham_py"):
            state = "Detected" if find_spec(module) else "Unavailable"
            box.addWidget(label(f"{module}   /   {state}"))
        self.button(box, "Inspect scene", lambda: self.go(0))
        self.button(box, "Open planner", lambda: self.go(2), True)
        self.button(box, "Generate data", lambda: self.go(1))

    def open_run(self):
        folder = QFileDialog.getExistingDirectory(self, "Select a Studio dataset run")
        if not folder:
            return
        root = Path(folder)
        files = sorted(root.glob("scene_*.json"))
        if not files:
            raise ValueError("No scene files in this folder")
        index, ok = QInputDialog.getInt(
            self, "Open world", f"World number (1–{len(files)})", 1, 1, len(files)
        )
        if ok:
            self.launch("load", "Offline", files[index - 1])

    def select_reference(self, index):
        if not self.scene.paths:
            return
        path = self.scene.paths[index - 1]
        self.display_scene = replace(self.scene, paths=(path,))
        self.set_points(
            *(
                self.scene.requested
                if index == 1 and self.scene.requested
                else (path[0], path[-1])
            )
        )
        self.status.setText(f"Reference {index} · {len(path)} recorded waypoints")

    def apply(self, settings):
        for key, value in asdict(settings).items():
            field = self.fields[key]
            if isinstance(field, QLineEdit):
                field.setText(value)
            elif isinstance(field, QComboBox):
                field.setCurrentText(value)
            else:
                field.setValue(value)

    def settings(self):
        return Settings(
            **{
                k: (
                    v.text()
                    if isinstance(v, QLineEdit)
                    else v.currentText() if isinstance(v, QComboBox) else v.value()
                )
                for k, v in self.fields.items()
            }
        )

    def choose(self, key):
        value = QFileDialog.getExistingDirectory(self, "Choose folder")
        if value:
            self.fields[key].setText(value)

    def problem(self):
        value, _ = QFileDialog.getOpenFileName(self, "Kautham problem", "", "XML (*.xml)")
        if value:
            self.fields["problem"].setText(value)

    def load_settings(self):
        file, _ = QFileDialog.getOpenFileName(self, "Open settings", "", "JSON (*.json)")
        if file:
            self.apply(Settings.load(Path(file)))
            self.status.setText("Settings loaded. Use Generate to preview a new world.")

    def destination(self, name):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save to a new file", name, options=QFileDialog.Option.DontConfirmOverwrite
        )
        if not path:
            return None
        if Path(path).exists():
            raise FileExistsError("Choose a new name. Existing files are protected.")
        return Path(path)

    def save_settings(self):
        target = self.destination("settings.json")
        if target:
            write_json(target, asdict(self.settings()))

    def save_scene(self):
        target = self.destination("scene.json")
        if target:
            self.scene.save(target)

    def load_scene(self):
        file, _ = QFileDialog.getOpenFileName(self, "Open Studio scene", "", "JSON (*.json)")
        if file:
            self.launch("load", "Offline", Path(file))

    def legacy(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Dataset with obs_cloud and obstacle_controls"
        )
        if folder:
            idx, ok = QInputDialog.getInt(
                self,
                "Legacy import",
                "Environment index (uses Generate dimension and size)",
                0,
                0,
                1000000,
            )
            if ok:
                self.launch("legacy", "Offline", Path(folder), idx)

    def preview(self):
        from random import Random

        cfg = self.settings()
        scene = random_scene(
            cfg.dimension, Random(f"{cfg.seed}:0").getrandbits(64), cfg.size, cfg.boxes
        )
        self.set_scene(scene)

    def set_scene(self, scene: Scene):
        self.scene = scene
        self.display_scene = scene
        self.route_index.blockSignals(True)
        self.route_index.setRange(1, max(1, len(scene.paths)))
        self.route_index.setValue(1)
        self.route_index.setEnabled(bool(scene.paths))
        self.route_index.blockSignals(False)
        world = scene.world
        self.dashboard.setText(
            f"{world.dimension}D workspace\n{len(world.centers)} obstacles\n{len(scene.cloud):,} cloud samples\n{len(scene.paths)} recorded paths"
        )
        self.summary.setText(
            f"{world.dimension}D world    /    {len(world.centers)} boxes    /    {len(scene.cloud):,} samples"
        )
        self.model_info.setText(
            f"Active world · {world.dimension}D · expected network input {28+2*world.dimension} features"
        )
        description = f"Box side {world.size:g} · {len(scene.paths)} reference paths"
        if scene.paths:
            description += f"\nFirst path · {len(scene.paths[0])} waypoints"
            a, b = scene.requested or (scene.paths[0][0], scene.paths[0][-1])
            gap = dist(scene.paths[0][-1], b)
            if gap > 1e-5:
                description += f"\nReference stops {gap:.5f} units from goal. Compute a new path before export."
        else:
            a, b = scene.requested or endpoints(scene, self.settings().seed)
        self.details.setText(description)
        self.reference.setEnabled(bool(scene.paths))
        self.canvas.angle = 0.65
        self.canvas.zoom = 1.0
        self.query_seed = self.settings().seed
        self.set_points(a, b)
        self.status.setText("Scene ready · Mint = computed · Violet = reference")

    def set_points(self, a, b):
        self.start.setText(", ".join(map(str, a)))
        self.goal.setText(", ".join(map(str, b)))
        self.invalidate()

    def random_query(self):
        self.query_seed += 1
        self.set_points(*endpoints(self.scene, self.query_seed))

    def pick_point(self, x, y):
        if self.pages.currentIndex() != 2:
            self.go(2)
        field = self.start if self.pick.currentIndex() == 0 else self.goal
        field.setText(f"{x:.6f}, {y:.6f}")
        self.pick.setCurrentIndex(1 - self.pick.currentIndex())

    def points(self):
        return tuple(
            vector(field.text().replace(",", " ").split(), self.scene.world.dimension)
            for field in (self.start, self.goal)
        )

    def invalidate(self):
        self.route = ()
        self.export.setEnabled(False)
        self.save_route.setEnabled(False)
        self.result.setText("Ready for a new query")
        try:
            self.scene.world.query(*self.points())
        except ValueError as error:
            self.result.setText(str(error))
        self.draw()

    def draw(self):
        try:
            a, b = self.points()
            if not self.scene.world.inside(a) or not self.scene.world.inside(b):
                return
        except ValueError:
            return
        self.canvas.data = (
            self.display_scene,
            a,
            b,
            self.route,
            self.reference.isChecked(),
            self.cloud.isChecked(),
        )
        self.canvas.refresh()

    def compute(self):
        self.invalidate()
        a, b = self.points()
        self.scene.world.query(a, b)
        self.launch("plan", self.engine.currentText(), self.scene, a, b)

    def export_xml(self):
        template = SAMPLE / "task.xml"
        if self.scene.world != sample_scene().world:
            file, _ = QFileDialog.getOpenFileName(
                self, "Choose matching box task template", "", "XML (*.xml)"
            )
            if not file:
                return
            template = Path(file)
        target = self.destination("computed_task.xml")
        if target:
            export_task(target, self.scene, self.route, *self.points(), template)
            self.status.setText(f"Saved {target}")

    def export_path(self):
        target = self.destination("trajectory.txt")
        if target:
            self.scene.world.validate(self.route, *self.points())
            publish(target, "".join(" ".join(map(str, row)) + "\n" for row in self.route))

    def save_svg(self):
        target = self.destination("scene.svg")
        if target:
            publish(
                target,
                render(
                    self.display_scene,
                    *self.points(),
                    self.route,
                    self.canvas.angle,
                    self.canvas.zoom,
                    self.reference.isChecked(),
                    self.cloud.isChecked(),
                ),
            )

    def convert_training(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Legacy root (uses Generate dimension and box side)"
        )
        if folder:
            self.launch("convert", "Offline", Path(folder))

    def choose_training(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose a complete Studio run")
        if folder:
            self.training_root = Path(folder)
            self.training_label.setText(folder)

    def train(self):
        if not self.training_root:
            raise ValueError("Choose a completed dataset first")
        self.stage = ""
        self.chart.values = []
        self.chart.update()
        self.launch("train", "Offline", self.training_root)

    def launch(self, action, engine, *args):
        cfg = self.settings()
        if action in ("plan", "verify"):
            cfg = replace(cfg, dimension=self.scene.world.dimension)
        if action == "train":
            cfg = replace(cfg, dimension=Settings.load(args[0] / "settings.json").dimension)
        if engine == "Kautham":
            answer = QMessageBox.question(
                self,
                "Use dedicated ROS service?",
                "This will open and change the active problem on your configured Kautham service. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.job = Job(action, cfg, engine, *args)
        self.workspace.setEnabled(False)
        self.cancel.setEnabled(True)
        self.progress.setRange(0, 0)
        self.status.setText(f"Running {action}…")
        self.timer.start(60)

    def poll_job(self):
        for _ in range(32):
            event = self.job.poll()
            if not event:
                return
            if event[0] == "progress":
                _, fraction, message, loss = event
                self.progress.setRange(0, 100)
                self.progress.setValue(int(fraction * 100))
                self.status.setText(message)
                if loss is not None:
                    stage = message.split()[0]
                    if stage != self.stage:
                        self.stage = stage
                        self.chart.values = []
                    self.chart.values.append(loss)
                    self.chart.update()
            else:
                action = self.job.action
                self.cancel_job()
                if event[0] == "error":
                    self.status.setText("Job failed")
                    QMessageBox.warning(self, "Job failed", event[1])
                else:
                    self.progress.setValue(100)
                    self.guard(lambda: self.complete(action, event[1]))
                return

    def complete(self, action, value):
        if action in ("legacy", "load"):
            self.set_scene(value)
        elif action == "plan":
            self.scene.world.validate(value, *self.points())
            self.route = value
            length = sum(dist(a, b) for a, b in zip(value, value[1:]))
            self.result.setText(f"{len(value)} waypoints · length {length:.4f}")
            self.status.setText("Verified every segment against the displayed boxes")
            self.export.setEnabled(True)
            self.save_route.setEnabled(True)
            self.draw()
        elif action in ("generate", "convert"):
            self.training_root = value
            self.training_label.setText(str(value))
            self.set_scene(Scene.load(value / "scene_00000.json"))
            self.status.setText(f"Dataset saved to {value}")
        elif action == "train":
            self.fields["models"].setText(str(value))
            self.status.setText(f"Selected trained bundle · {value}")
        else:
            self.status.setText(f"Bundle checksums match · {value}")

    def cancel_job(self):
        self.timer.stop()
        if self.job:
            self.job.stop()
            self.job = None
        self.workspace.setEnabled(True)
        self.cancel.setEnabled(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status.setText("Job cancelled · Incomplete runs are excluded from training")

    def closeEvent(self, event):
        self.cancel_job()
        event.accept()


def start(settings: Settings) -> int:
    app = QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = Studio(settings)
    window.show()
    return app.exec()
