import html
import math

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QFrame, QGraphicsEllipseItem, QGraphicsItem, QGraphicsRectItem, QGraphicsScene,
    QGraphicsSimpleTextItem, QGraphicsView, QHBoxLayout, QLabel, QWidget,
)

from ui import fmt

PAPER, LINE, INK, ROUTE, PHEROMONE = map(QColor, ("#F8FAF9", "#C3CBD2", "#1D2833", "#003B6F", "#B5800F"))
LEVELS = 8
MAX_EDGES = 3000
RADIUS = 4.5
MONO = "font-family:'Cascadia Mono','Consolas'"
LEGEND = (
    "<table cellspacing='3'>"
    "<tr><td style='color:#003B6F'><b>━━</b></td><td>Lộ trình tốt nhất</td></tr>"
    "<tr><td style='color:#B5800F'><b>━━</b></td><td>Vết pheromone</td></tr>"
    "<tr><td align='center'>○</td><td>Thành phố</td></tr>"
    "<tr><td align='center' style='color:#003B6F'>■</td><td>Điểm xuất phát</td></tr>"
    "</table>"
)


def nice_step(raw):
    base = 10 ** math.floor(math.log10(raw))
    return next(m * base for m in (1, 2, 5, 10) if m * base >= raw)


def cosmetic_pen(color, width):
    pen = QPen(color, width)
    pen.setCosmetic(True)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen


def overlay(widget):
    widget.setObjectName("overlay")
    widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    return widget


class ScaleBar(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("mono")
        self.units, self.px = 0.0, 0
        self.setFixedHeight(20)

    def set_scale(self, units, px):
        self.units, self.px = units, px
        self.setFixedWidth(px + 12 + self.fontMetrics().horizontalAdvance(self._text()))
        self.update()

    def _text(self):
        return f"{fmt(self.units, 0)} đơn vị"

    def paintEvent(self, event):
        p = QPainter(self)
        p.setPen(QPen(INK, 1))
        y = 13
        p.drawLine(0, y, self.px, y)
        for x in (0, self.px // 2, self.px):
            p.drawLine(x, y - 4, x, y)
        p.drawText(self.px + 8, y + 4, self._text())


class MapCanvas(QGraphicsView):
    citiesChanged = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.scene().setSceneRect(-1e7, -1e7, 2e7, 2e7)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.mode = "add"
        self.editable = True
        self._coords = np.empty((0, 2))
        self._tour, self._closed, self._pher = [], True, None
        self._cities = []
        self._drag = None
        self._pher_items = []
        for k in range(1, LEVELS + 1):
            share = k / LEVELS
            color = QColor(PHEROMONE)
            # quadratic alpha keeps weak trails from flooding the map
            color.setAlpha(int(20 + 220 * share * share))
            item = self.scene().addPath(QPainterPath(), cosmetic_pen(color, 0.5 + 3.0 * share))
            self._pher_items.append(item)
        self._tour_item = self.scene().addPath(QPainterPath(), cosmetic_pen(ROUTE, 2.5))
        self._tour_item.setZValue(1)

        self.hud = overlay(QLabel(self.viewport()))
        self.hud.hide()
        self.legend = overlay(QLabel(LEGEND, self.viewport()))
        self.foot = overlay(QFrame(self.viewport()))
        self.scale_bar = ScaleBar()
        self.cursor_label = QLabel("x –   y –")
        self.cursor_label.setObjectName("mono")
        self.cursor_label.setMinimumWidth(190)
        row = QHBoxLayout(self.foot)
        row.setContentsMargins(6, 2, 6, 2)
        row.addWidget(self.scale_bar)
        row.addWidget(self.cursor_label)
        self.set_mode("add")

    def set_instance(self, instance):
        self._coords = np.asarray(instance.coords, dtype=float).reshape(-1, 2).copy()
        self._tour, self._pher = [], None
        self._rebuild()
        self.fit_view()

    def get_coords(self):
        return self._coords.copy()

    def add_city(self, x, y):
        self._coords = np.vstack([self._coords, [x, y]])
        self._tour, self._pher = [], None
        self._rebuild()
        self.citiesChanged.emit()
        return len(self._coords) - 1

    def remove_city(self, index):
        self._coords = np.delete(self._coords, index, axis=0)
        self._tour, self._pher = [], None
        self._rebuild()
        self.citiesChanged.emit()

    def set_tour(self, tour, closed=True):
        self._tour, self._closed = list(tour), closed
        self._draw_tour()

    def set_pheromone(self, tau, tau_min, tau_max):
        self._pher = (np.asarray(tau), tau_min, tau_max)
        self._draw_pheromone()

    def set_pheromone_visible(self, visible):
        for item in self._pher_items:
            item.setVisible(visible)

    def clear_overlays(self):
        self._tour, self._pher = [], None
        self._draw_tour()
        self._draw_pheromone()

    def set_hud(self, rows):
        cells = "".join(
            f"<tr><td>{html.escape(k)}</td><td align='right' style=\"{MONO}\">&nbsp;&nbsp;{html.escape(v)}</td></tr>"
            for k, v in rows
        )
        self.hud.setText(f"<table cellspacing='2'>{cells}</table>")
        self.hud.setVisible(bool(rows))
        self.hud.adjustSize()

    def set_mode(self, mode):
        self.mode = mode
        hand = QGraphicsView.DragMode.ScrollHandDrag
        self.setDragMode(hand if mode == "drag" else QGraphicsView.DragMode.NoDrag)
        cursors = {"add": Qt.CursorShape.CrossCursor, "drag": Qt.CursorShape.OpenHandCursor}
        self.viewport().setCursor(cursors.get(mode, Qt.CursorShape.PointingHandCursor))

    def fit_view(self):
        if len(self._coords):
            (x0, y0), (x1, y1) = self._coords.min(axis=0), self._coords.max(axis=0)
        else:
            x0, y0, x1, y1 = 0.0, 0.0, 100.0, 100.0
        pad = max(x1 - x0, y1 - y0, 1.0) * 0.08
        self.fitInView(QRectF(x0 - pad, -y1 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad),
                       Qt.AspectRatioMode.KeepAspectRatio)
        self._update_scale()

    def _pt(self, i):
        x, y = self._coords[i]
        return QPointF(x, -y)

    def _rebuild(self):
        for item in self._cities:
            self.scene().removeItem(item)
        self._cities = []
        for i in range(len(self._coords)):
            shape = QRectF(-RADIUS, -RADIUS, 2 * RADIUS, 2 * RADIUS)
            if i == 0:
                item = QGraphicsRectItem(shape)
                item.setBrush(QBrush(ROUTE))
                item.setPen(QPen(ROUTE, 1))
            else:
                item = QGraphicsEllipseItem(shape)
                item.setBrush(QBrush(PAPER))
                item.setPen(QPen(INK, 1.5))
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            item.setZValue(2)
            item.setPos(self._pt(i))
            label = QGraphicsSimpleTextItem(str(i), item)
            label.setBrush(QBrush(INK))
            label.setPos(RADIUS + 1, -RADIUS - 13)
            self.scene().addItem(item)
            self._cities.append(item)
        self._draw_tour()
        self._draw_pheromone()

    def _draw_tour(self):
        points = [self._pt(i) for i in self._tour]
        if self._closed and len(points) > 2:
            points.append(points[0])
        path = QPainterPath()
        path.addPolygon(QPolygonF(points))
        self._tour_item.setPath(path)

    def _draw_pheromone(self):
        paths = [QPainterPath() for _ in range(LEVELS)]
        n = len(self._coords)
        if self._pher is not None and self._pher[0].shape == (n, n) and self._pher[2] > self._pher[1]:
            tau, lo, hi = self._pher
            i, j = np.triu_indices(n, 1)
            norm = np.clip((tau[i, j] - lo) / (hi - lo), 0.0, 1.0)
            keep = np.flatnonzero(norm > 0.05)
            # path rebuild is a Python loop, so large instances draw only the strongest trails
            if len(keep) > MAX_EDGES:
                keep = keep[np.argpartition(norm[keep], -MAX_EDGES)[-MAX_EDGES:]]
            levels = np.minimum((norm[keep] * LEVELS).astype(int), LEVELS - 1)
            for a, b, k in zip(i[keep], j[keep], levels):
                paths[k].moveTo(self._pt(a))
                paths[k].lineTo(self._pt(b))
        for item, path in zip(self._pher_items, paths):
            item.setPath(path)

    def _city_at(self, pos):
        for i in range(len(self._coords)):
            if (self.mapFromScene(self._pt(i)) - pos).manhattanLength() <= RADIUS + 4:
                return i
        return None

    def _update_scale(self):
        per_px = self.transform().m11()
        units = nice_step(120 / per_px)
        self.scale_bar.set_scale(units, int(units * per_px))
        self._place_overlays()

    def drawBackground(self, painter, rect):
        painter.fillRect(rect, PAPER)
        step = nice_step(60 / self.transform().m11())
        painter.setPen(cosmetic_pen(LINE, 1))
        x = math.floor(rect.left() / step) * step
        while x <= rect.right():
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            x += step
        y = math.floor(rect.top() / step) * step
        while y <= rect.bottom():
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            y += step

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_scale()

    def _place_overlays(self):
        w, h, m = self.viewport().width(), self.viewport().height(), 12
        self.hud.move(m, m)
        self.legend.adjustSize()
        self.legend.move(w - self.legend.width() - m, m)
        self.foot.adjustSize()
        self.foot.move(w - self.foot.width() - m, h - self.foot.height() - m)

    def wheelEvent(self, event):
        factor = 1.15 ** (event.angleDelta().y() / 120)
        self.scale(factor, factor)
        self._update_scale()

    def mousePressEvent(self, event):
        pos = event.position().toPoint()
        hit = self._city_at(pos)
        button = event.button()
        if self.editable and hit is not None and (
            button == Qt.MouseButton.RightButton or (button == Qt.MouseButton.LeftButton and self.mode == "delete")
        ):
            self.remove_city(hit)
            return
        if self.editable and button == Qt.MouseButton.LeftButton:
            if self.mode == "drag" and hit is not None:
                self._drag, self._drag_from = hit, self._coords[hit].copy()
                return
            if self.mode == "add" and hit is None:
                p = self.mapToScene(pos)
                self.add_city(p.x(), -p.y())
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        p = self.mapToScene(event.position().toPoint())
        self.cursor_label.setText(f"x {fmt(p.x())}   y {fmt(-p.y())}")
        if self._drag is None:
            super().mouseMoveEvent(event)
            return
        self._coords[self._drag] = (p.x(), -p.y())
        self._cities[self._drag].setPos(p)
        self._draw_tour()
        self._draw_pheromone()

    def mouseReleaseEvent(self, event):
        if self._drag is None:
            super().mouseReleaseEvent(event)
            return
        moved = not np.array_equal(self._coords[self._drag], self._drag_from)
        self._drag = None
        if moved:
            self.citiesChanged.emit()
