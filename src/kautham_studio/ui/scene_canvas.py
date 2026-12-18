"""Qt canvas with a shared camera for projection and mouse picking."""

from PySide6.QtCore import QByteArray, QRectF, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QWidget

from ..scene_renderer import pick, render


class Canvas(QWidget):
    selected = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 320)
        self.renderer = QSvgRenderer(self)
        self.angle = 0.65
        self.zoom = 1.0
        self.drag = None
        self.data = None

    def refresh(self):
        if self.data:
            scene, a, b, path, ref, cloud = self.data
            svg = render(scene, a, b, path, self.angle, self.zoom, ref, cloud)
            self.renderer.load(QByteArray(svg.encode()))
            self.update()

    def bounds(self):
        side = min(self.width(), self.height())
        return QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0d1c2b"))
        self.renderer.render(painter, self.bounds())
        painter.end()

    def wheelEvent(self, event):
        self.zoom = max(
            0.5, min(3.0, self.zoom * (1.12 if event.angleDelta().y() > 0 else 1 / 1.12))
        )
        self.refresh()

    def mousePressEvent(self, event):
        if not self.data or not self.isEnabled():
            return
        if self.data[0].world.dimension == 3:
            self.drag = event.position().x()
            return
        rect = self.bounds()
        delta = event.position() - rect.topLeft()
        x, y = pick(delta.x() * 600 / rect.width(), delta.y() * 600 / rect.height(), self.zoom)
        if 0 <= x <= 1 and 0 <= y <= 1:
            self.selected.emit(x, y)

    def mouseReleaseEvent(self, event):
        self.drag = None

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            self.angle += (event.position().x() - self.drag) * 0.012
            self.drag = event.position().x()
            self.refresh()

    def reset(self):
        self.zoom, self.angle = 1.0, 0.65
        self.refresh()


class Chart(QWidget):
    def __init__(self):
        super().__init__()
        self.values = []
        self.setFixedHeight(100)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0d1c2b"))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor("#46dfbd"), 2))
        if len(self.values) > 1:
            lo, hi = min(self.values), max(self.values)
            prev = None
            for i, value in enumerate(self.values):
                xy = (
                    round(8 + (self.width() - 16) * i / (len(self.values) - 1)),
                    round(90 - 80 * (value - lo) / max(1e-12, hi - lo)),
                )
                if prev:
                    p.drawLine(*prev, *xy)
                prev = xy
        p.end()
