"""Side panels: scene tree, property editor, plots."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from physics_sim.scene import (
    LOAD_FRAMES,
    MOTOR_MODES,
    SHAPES,
    TWO_POINT_KINDS,
    Attachment,
    Body,
    Load,
    Scene,
    Settings,
)

# ------------------------------------------------------------------- scene tree


class SceneTree(QTreeWidget):
    itemSelected = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderHidden(True)
        self._items: dict[str, QTreeWidgetItem] = {}
        self._updating = False
        self.itemSelectionChanged.connect(self._changed)

    def set_scene(self, scene: Scene, selected: str = "") -> None:
        self._updating = True
        self.clear()
        self._items = {}
        groups = [("Bodies", scene.bodies), ("Attachments", scene.attachments), ("Loads", scene.loads)]
        for title, items in groups:
            top = QTreeWidgetItem([f"{title} ({len(items)})"])
            top.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.addTopLevelItem(top)
            for it in items:
                if isinstance(it, Body):
                    label = f"{it.name}  ·  {it.shape}{'  (fixed)' if it.fixed else ''}"
                elif isinstance(it, Attachment):
                    label = f"{it.name}  ·  {scene.body_name(it.body_a)} – {scene.body_name(it.body_b)}"
                else:
                    label = f"{it.name}  ·  on {scene.body_name(it.body)}"
                child = QTreeWidgetItem([label])
                child.setData(0, Qt.ItemDataRole.UserRole, it.id)
                top.addChild(child)
                self._items[it.id] = child
            top.setExpanded(True)
        self._updating = False
        self.select(selected)

    def select(self, item_id: str) -> None:
        self._updating = True
        self.clearSelection()
        if item_id in self._items:
            self._items[item_id].setSelected(True)
            self.scrollToItem(self._items[item_id])
        self._updating = False

    def _changed(self) -> None:
        if self._updating:
            return
        items = self.selectedItems()
        self.itemSelected.emit(items[0].data(0, Qt.ItemDataRole.UserRole) or "" if items else "")


# -------------------------------------------------------------- property editor


def _spin(value: float, lo=-1e6, hi=1e6, decimals=4, step=0.01, suffix="") -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setKeyboardTracking(False)
    if suffix:
        w.setSuffix(f" {suffix}")
    w.setValue(value)
    return w


class PropertyEditor(QWidget):
    """Edits one Body, Attachment, Load, or the scene Settings."""

    changed = Signal(str, bool)  # item id ("" for settings), structural change
    fireImpulse = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        self.title = QLabel()
        self.title.setStyleSheet("font-weight: 600; font-size: 13px;")
        outer.addWidget(self.title)
        self.readout = QLabel()
        self.readout.setStyleSheet(
            "font-family: Consolas, monospace; padding: 6px; border-radius: 3px;"
            "background: palette(alternate-base); color: palette(text);"
        )
        self.readout.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.readout.hide()
        outer.addWidget(self.readout)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll = scroll
        self._host = QWidget()
        self.form = QFormLayout(self._host)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        scroll.setWidget(self._host)
        outer.addWidget(scroll)
        self.scene: Scene | None = None
        self.item: Body | Attachment | Load | Settings | None = None
        self._refreshers: list = []
        self._enabled = True

    # ---- building

    def show_item(self, scene: Scene, item) -> None:
        self.scene, self.item = scene, item
        self._refreshers = []
        while self.form.rowCount():
            self.form.removeRow(0)
        if isinstance(item, Body):
            self.title.setText(f"Body · {item.name}")
            self._build_body(item)
        elif isinstance(item, Attachment):
            self.title.setText(f"{item.kind.capitalize()} · {item.name}")
            self._build_attachment(item)
        elif isinstance(item, Load):
            self.title.setText(f"{item.kind.capitalize()} · {item.name}")
            self._build_load(item)
        else:
            self.title.setText("Scene settings")
            self._build_settings(scene.settings)
        self._host.setEnabled(self._enabled)
        self._fit_width()

    def _fit_width(self) -> None:
        """Keep the panel at least as wide as its widest row, so nothing is cut off."""
        bar = self._scroll.verticalScrollBar().sizeHint().width()
        margins = self.layout().contentsMargins()
        need = self._host.minimumSizeHint().width()
        if self.readout.isVisible():
            need = max(need, self.readout.sizeHint().width())
        self.setMinimumWidth(need + bar + margins.left() + margins.right() + 4)

    def set_editable(self, editable: bool) -> None:
        self._enabled = editable
        self._host.setEnabled(editable)

    def refresh_values(self) -> None:
        for fn in self._refreshers:
            fn()

    def set_readout(self, text: str) -> None:
        was_visible = self.readout.isVisible()
        self.readout.setVisible(bool(text))
        self.readout.setText(text)
        if text and (not was_visible or self.readout.sizeHint().width() > self.readout.width()):
            self._fit_width()

    def _id(self) -> str:
        return getattr(self.item, "id", "")

    def _emit(self, structural: bool = False) -> None:
        self.changed.emit(self._id(), structural)

    # ---- field widgets

    def _str(self, obj, attr, label, structural=True):
        w = QLineEdit(getattr(obj, attr))

        def commit():
            if w.text().strip() and w.text() != getattr(obj, attr):
                setattr(obj, attr, w.text().strip())
                self._emit(structural)

        w.editingFinished.connect(commit)
        self.form.addRow(label, w)

    def _float(self, obj, attr, label, structural=False, **kw):
        w = _spin(getattr(obj, attr), **kw)

        def commit(v):
            setattr(obj, attr, float(v))
            self._emit(structural)

        w.valueChanged.connect(commit)
        self.form.addRow(label, w)

        def refresh():
            w.blockSignals(True)
            w.setValue(getattr(obj, attr))
            w.blockSignals(False)

        self._refreshers.append(refresh)

    def _vec(self, obj, attr, label, structural=False, names="xyz", **kw):
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        spins = []
        vec = getattr(obj, attr)
        for i, n in enumerate(names):
            s = _spin(vec[i], **kw)
            s.setPrefix(f"{n} ")
            s.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            s.setAlignment(Qt.AlignmentFlag.AlignRight)
            s.setToolTip(f"{label}: {n}. Scroll or use the arrow keys to nudge.")
            sample = f"{n} -9999.{'9' * kw.get('decimals', 4)}"
            s.setMinimumWidth(s.fontMetrics().horizontalAdvance(sample) + 16)

            def commit(v, i=i):
                getattr(obj, attr)[i] = float(v)
                self._emit(structural)

            s.valueChanged.connect(commit)
            lay.addWidget(s)
            spins.append(s)
        self.form.addRow(label, row)

        def refresh():
            for i, s in enumerate(spins):
                s.blockSignals(True)
                s.setValue(getattr(obj, attr)[i])
                s.blockSignals(False)

        self._refreshers.append(refresh)

    def _bool(self, obj, attr, label, structural=True):
        w = QCheckBox()
        w.setChecked(getattr(obj, attr))

        def commit(state):
            setattr(obj, attr, bool(state))
            self._emit(structural)

        w.toggled.connect(commit)
        self.form.addRow(label, w)

    def _choice(self, obj, attr, label, choices, rebuild=True):
        w = QComboBox()
        w.addItems(list(choices))
        w.setCurrentText(getattr(obj, attr))

        def commit(text):
            setattr(obj, attr, text)
            self._emit(True)
            if rebuild:
                # rebuild after this signal returns: it deletes the combo box emitting it
                QTimer.singleShot(0, lambda: self.show_item(self.scene, self.item))

        w.currentTextChanged.connect(commit)
        self.form.addRow(label, w)

    def _body_ref(self, obj, attr, label, allow_ground=True):
        w = QComboBox()
        if allow_ground:
            w.addItem("Ground", None)
        for b in self.scene.bodies:
            w.addItem(b.name, b.id)
        w.setCurrentIndex(max(0, w.findData(getattr(obj, attr))))

        def commit(_):
            setattr(obj, attr, w.currentData())
            self._emit(True)

        w.currentIndexChanged.connect(commit)
        self.form.addRow(label, w)

    def _color(self, obj, attr, label):
        w = QPushButton()

        def paint():
            w.setText(getattr(obj, attr))
            w.setStyleSheet(f"background: {getattr(obj, attr)}; color: white;")

        def pick():
            c = QColorDialog.getColor(QColor(getattr(obj, attr)), self)
            if c.isValid():
                setattr(obj, attr, c.name())
                paint()
                self._emit(True)

        paint()
        w.clicked.connect(pick)
        self.form.addRow(label, w)

    def _note(self, text):
        lab = QLabel(text)
        lab.setWordWrap(True)
        lab.setStyleSheet("color: palette(placeholder-text);")
        lab.setMinimumWidth(10)
        self.form.addRow(lab)

    # ---- forms

    def _build_body(self, b: Body):
        self._str(b, "name", "Name")
        self._choice(b, "shape", "Shape", SHAPES)
        if b.shape == "box":
            self._vec(b, "size", "Size (m)", True, names=("L", "W", "H"), lo=0.001, decimals=3)
        elif b.shape == "cylinder":
            self._size_index(b, 0, "Radius")
            self._size_index(b, 1, "Length")
        else:
            self._size_index(b, 0, "Radius")
        self._vec(b, "position", "Position (m)", decimals=3)
        self._vec(b, "rotation", "Rotation (°)", lo=-360, hi=360, decimals=1, step=5)
        self._float(b, "mass", "Mass", lo=1e-6, step=0.1, suffix="kg")
        self._bool(b, "fixed", "Fixed in place")
        self._float(b, "friction", "Friction μ", lo=0, hi=10, step=0.05)
        self._color(b, "color", "Colour")
        self._note("Rotation is x, then y, then z, about the body's own axes. "
                   "Drag in the view to move; Shift+drag moves up and down; "
                   "Alt while dragging turns snapping off. R turns it 15° about z.")

    def _size_index(self, b: Body, i: int, label: str):
        w = _spin(b.size[i], lo=0.001, suffix="m")

        def commit(v):
            b.size[i] = float(v)
            self._emit(True)

        w.valueChanged.connect(commit)
        self.form.addRow(label, w)

    def _build_attachment(self, a: Attachment):
        self._str(a, "name", "Name")
        self._body_ref(a, "body_a", "Body A")
        self._vec(a, "point_a", "Point on A (m)", decimals=3)
        self._body_ref(a, "body_b", "Body B")
        if a.kind in TWO_POINT_KINDS:
            self._vec(a, "point_b", "Point on B (m)", decimals=3)
            self._note("Points are in each body's own frame (world frame for the ground).")
        else:
            self._note(f"The {a.kind} acts at the point on A (in A's frame, or the world "
                       "frame if A is the ground).")
        if a.kind == "pin":
            self._vec(a, "axis", "Hinge axis", decimals=3, step=0.1)
            self._note("Axis in world axes at the start of the run.")
            self._choice(a, "motor", "Motor", MOTOR_MODES)
            if a.motor == "speed":
                self._float(a, "motor_speed", "Target speed", step=0.1, suffix="rad/s")
                self._float(a, "motor_torque", "Max torque", lo=0, suffix="N·m")
                self._float(a, "motor_gain", "Gain", lo=0, step=0.5, suffix="N·m·s/rad")
                self._note("Motor torque = gain × (target − speed), capped at max torque. "
                           "Too high a gain on a light body makes it unstable.")
            elif a.motor == "torque":
                self._float(a, "motor_torque", "Torque", suffix="N·m")
        elif a.kind == "spring":
            self._float(a, "stiffness", "Stiffness", lo=0, step=10, suffix="N/m")
            self._float(a, "damping", "Damping", lo=0, step=1, suffix="N·s/m")
            self._float(a, "rest_length", "Rest length", lo=-1, suffix="m")
            self._note("Rest length −1 uses the distance at the start of the run.")
        elif a.kind in ("rope", "rod"):
            self._float(a, "length", "Length", lo=-1, suffix="m")
            if a.kind == "rope":
                self._float(a, "damping", "Damping", lo=0, step=1, suffix="N·s/m")
            self._note("Length −1 uses the distance at the start of the run.")

    def _build_load(self, ld: Load):
        self._str(ld, "name", "Name")
        self._body_ref(ld, "body", "Body", allow_ground=False)
        units = {"force": "N", "torque": "N·m", "impulse": "N·s"}[ld.kind]
        if ld.kind != "torque":
            self._vec(ld, "point", "Point (m)", decimals=3)
        self._vec(ld, "direction", "Direction", decimals=3, step=0.1)
        self._str(ld, "magnitude", f"Magnitude ({units})", structural=False)
        self._choice(ld, "frame", "Direction frame", LOAD_FRAMES, rebuild=False)
        if ld.kind == "impulse":
            self._float(ld, "fire_time", "Fire at", lo=-1, step=0.1, suffix="s")
            btn = QPushButton("Fire now")
            btn.setEnabled(True)
            btn.clicked.connect(lambda: self.fireImpulse.emit(ld.id))
            self.form.addRow("", btn)
            self._note("Fire at −1 means only when you press Fire (while running).")
        self._note("Magnitude can use t (seconds) and math functions, "
                   "e.g. 100*sin(2*pi*t) or 50*(t>1). Point is in the body's frame.")

    def _build_settings(self, s: Settings):
        self._vec(s, "gravity", "Gravity (m/s²)", decimals=3)
        self._float(s, "linear_drag", "Linear drag", lo=0, step=0.1, suffix="N·s/m")
        self._float(s, "angular_drag", "Angular drag", lo=0, step=0.01, suffix="N·m·s/rad")
        self._float(s, "timestep", "Time step", lo=0.0001, hi=0.01, decimals=5, step=0.0005,
                    suffix="s")
        self._bool(s, "ground", "Ground plane")
        self._float(s, "ground_friction", "Ground friction μ", lo=0, hi=10, step=0.05)
        self._float(s, "grid", "Snap grid", lo=0, step=0.05, suffix="m", structural=False)
        self._float(s, "arrow_scale", "Arrow scale", lo=0, decimals=5, step=0.001,
                    suffix="m/N", structural=True)
        self._note("Arrow scale 0 sizes arrows to fit the view; the status bar shows the scale.")
        self._note("Nothing selected: these settings apply to the whole scene.")


# --------------------------------------------------------------------- plotting


class PlotPanel(QWidget):
    PALETTE = ("#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B", "#E377C2",
               "#17BECF")

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        split = QSplitter()
        lay.addWidget(split)

        left = QWidget()
        llay = QVBoxLayout(left)
        llay.setContentsMargins(0, 0, 0, 0)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter quantities…")
        self.filter.textChanged.connect(self._filter)
        self.list = QListWidget()
        self.list.itemChanged.connect(lambda _: self._sync_curves())
        llay.addWidget(self.filter)
        llay.addWidget(self.list)
        split.addWidget(left)

        pal = self.palette()
        pg.setConfigOptions(antialias=True, background=pal.base().color(),
                            foreground=pal.text().color())
        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setLabel("bottom", "t", units="s")
        legend_bg = pal.base().color()
        legend_bg.setAlpha(225)
        self.legend = self.plot.addLegend(offset=(-10, 10), brush=pg.mkBrush(legend_bg),
                                          pen=pg.mkPen(pal.mid().color()))
        split.addWidget(self.plot)
        split.setSizes([240, 800])
        split.setChildrenCollapsible(False)
        left.setMinimumWidth(180)

        self._curves: dict[str, pg.PlotDataItem] = {}
        self._checked: set[str] = set()
        self._recorder = None

    def set_channels(self, names: list[str]) -> None:
        keep = {i.text() for i in self._iter_items() if i.checkState() == Qt.CheckState.Checked}
        keep |= self._checked
        self.list.blockSignals(True)
        self.list.clear()
        for n in names[1:]:  # skip t
            it = QListWidgetItem(n)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if n in keep else Qt.CheckState.Unchecked)
            self.list.addItem(it)
        self.list.blockSignals(False)
        self._filter(self.filter.text())
        self._sync_curves()

    def _iter_items(self):
        return (self.list.item(i) for i in range(self.list.count()))

    def _filter(self, text: str) -> None:
        for it in self._iter_items():
            it.setHidden(text.lower() not in it.text().lower())

    def _sync_curves(self) -> None:
        self._checked = {i.text() for i in self._iter_items()
                         if i.checkState() == Qt.CheckState.Checked}
        for name in list(self._curves):
            if name not in self._checked:
                self.plot.removeItem(self._curves.pop(name))
        for name in sorted(self._checked):
            if name not in self._curves:
                color = self.PALETTE[len(self._curves) % len(self.PALETTE)]
                self._curves[name] = self.plot.plot(name=name, pen=pg.mkPen(color, width=2))
        self.update_data(self._recorder)

    def update_data(self, recorder) -> None:
        self._recorder = recorder
        if recorder is None or not recorder.rows:
            for c in self._curves.values():
                c.setData([], [])
            return
        data = np.asarray(recorder.rows)
        t = data[:, 0]
        for name, curve in self._curves.items():
            if name in recorder.names:
                curve.setData(t, data[:, recorder.names.index(name)])
