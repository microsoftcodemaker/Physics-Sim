"""Side panels: scene tree, property editor, plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSplitter,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from physics_sim.expressions import FormulaError, fixed_value, is_formula
from physics_sim.freedom import analyse
from physics_sim.profiles import INTERPOLATIONS, PRESETS, TableError, check_table
from physics_sim.scene import (
    COUPLING_STYLES,
    LOAD_FRAMES,
    LOAD_SOURCES,
    SHAPES,
    TWO_POINT_KINDS,
    Attachment,
    Body,
    Coupling,
    Load,
    Scene,
    Settings,
    motor_modes,
    shape_drag,
    snap_name,
    snap_point,
    snap_points,
)
from physics_sim.simulation import SceneError, ScenePreview
from physics_sim.table_dialog import CURVE_COLORS, TableDialog, preview_curves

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
        groups = [("Bodies", scene.bodies), ("Attachments", scene.attachments),
                  ("Loads", scene.loads)]
        if scene.couplings:
            groups.append(("Couplings", scene.couplings))
        for title, items in groups:
            top = QTreeWidgetItem([f"{title} ({len(items)})"])
            top.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.addTopLevelItem(top)
            for it in items:
                if isinstance(it, Body):
                    tag = "  (fixed)" if it.fixed else "  (driven)" if it.driven else ""
                    label = f"{it.name}  ·  {it.shape}{tag}"
                elif isinstance(it, Attachment):
                    label = f"{it.name}  ·  {scene.body_name(it.body_a)} – {scene.body_name(it.body_b)}"
                elif isinstance(it, Coupling):
                    names = [getattr(scene.item(j), "name", "?") for j in (it.joint_a, it.joint_b)]
                    label = f"{it.name}  ·  {names[0]} – {names[1]}"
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


ERROR_STYLE = "color: #E45756;"
PATH_PRESETS = (
    ("Shake ±5 cm at 2 Hz", "0.05*sin(2*pi*2*t)"),
    ("Shake, starting gently", "0.05*smoothstep(t, 0, 1)*sin(2*pi*2*t)"),
    ("Sweep 1 → 5 Hz, ±2 cm", "0.02*sin(2*pi*(t + 0.4*t*t))"),
    ("Ground shaking (decaying)", "0.03*smoothstep(t, 0, 0.3)*exp(-0.5*t)*sin(2*pi*3*t)"),
    ("Move 1 m smoothly over 2 s", "smoothstep(t, 0, 2)"),
    ("Constant 0.5 m/s", "0.5*t"),
    ("Back and forth ±0.5 m every 4 s", "0.5*triangle(t, 4)"),
)
TURN_PRESETS = (
    ("Turn 90° smoothly over 2 s", "90*smoothstep(t, 0, 2)"),
    ("Rock ±10° at 0.5 Hz", "10*sin(2*pi*0.5*t)"),
    ("Spin at 30 rpm", "180*t"),
)
FORMULA_TIP = ("A formula, worked out every step: e.g. 20*(target - Arm.angle), "
               "0.5 + 0.2*sin(t) or ramp(t, 1, 3). Use variables by name and readings such "
               "as Box1.vx; Insert reading (in Variables) adds one where the cursor is.")


def formula_edit(text: str = "") -> QLineEdit:
    """A line edit for a formula; Insert reading in the Variables panel types into it."""
    w = QLineEdit(text)
    w.setProperty("formula", True)
    w.setToolTip(FORMULA_TIP)
    return w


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
    ungroupRequested = Signal(str)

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
        self._after_edit = None  # redraws the load preview after any edit
        self._time_line = None  # marks the simulation time on the load preview
        self._spans: dict[str, float] = {}  # preview length per load

    # ---- building

    def show_item(self, scene: Scene, item) -> None:
        self.scene, self.item = scene, item
        self._refreshers = []
        self._after_edit = None
        self._time_line = None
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
        elif isinstance(item, Coupling):
            self.title.setText(f"Coupling · {item.name}")
            self._build_coupling(item)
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
        if text == self.readout.text() and self.readout.isVisible() == bool(text):
            return
        was_visible = self.readout.isVisible()
        self.readout.setVisible(bool(text))
        self.readout.setText(text)
        # measuring the label is slow (it lays out every line), so only when its longest
        # line gets longer than any shown since it appeared; the font is fixed-width
        longest = max((len(line) for line in text.splitlines()), default=0)
        if not was_visible:
            self._readout_chars = 0
        if text and longest > getattr(self, "_readout_chars", 0):
            self._readout_chars = longest
            if not was_visible or self.readout.sizeHint().width() > self.readout.width():
                self._fit_width()

    def _id(self) -> str:
        return getattr(self.item, "id", "")

    def _emit(self, structural: bool = False) -> None:
        self.changed.emit(self._id(), structural)
        if self._after_edit is not None:
            self._after_edit()

    def set_time(self, t: float | None) -> None:
        """Mark the simulation time on the load preview (None hides the mark)."""
        if self._time_line is not None:
            self._time_line.setVisible(t is not None)
            if t is not None:
                self._time_line.setValue(t)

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

    def _number(self, obj, attr, label, structural=False, check=None, formula_attr=None,
                **kw):
        """A number, or (after pressing ƒ) a formula worked out every step.

        The field holds either, unless ``formula_attr`` is given: then the number stays in
        ``attr`` and the formula goes in ``formula_attr`` ("" for none), and ``attr`` is
        set to the formula's value at the start whenever the formula changes."""

        def formula_now() -> str:
            if formula_attr is not None:
                return getattr(obj, formula_attr)
            value = getattr(obj, attr)
            return value if is_formula(value) else ""

        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        text = formula_now()
        fixed = float(getattr(obj, attr)) if formula_attr is not None else fixed_value(
            getattr(obj, attr))
        spin = _spin(fixed if fixed is not None else 0.0, **kw)
        edit = formula_edit(text)
        toggle = QToolButton()
        toggle.setText("ƒ")
        toggle.setCheckable(True)
        toggle.setChecked(bool(text))
        toggle.setToolTip("Follow a formula instead of a fixed number")
        lay.addWidget(spin, 1)
        lay.addWidget(edit, 1)
        lay.addWidget(toggle)
        message = QLabel()
        message.setWordWrap(True)
        message.setMinimumWidth(10)
        message.setStyleSheet(ERROR_STYLE)

        def validate() -> float | None:
            """The formula's value at the start (None: no formula, or it has a fault)."""
            message.hide()
            text = formula_now()
            if not text:
                return None
            try:
                return ScenePreview(self.scene).value(text, label)
            except (FormulaError, SceneError) as exc:
                message.setText(str(exc))
                message.show()
                return None

        def show():
            formula = toggle.isChecked()
            spin.setVisible(not formula)
            edit.setVisible(formula)
            validate()

        def set_number(v: float):
            setattr(obj, attr, float(v))
            if formula_attr is not None:
                setattr(obj, formula_attr, "")

        def commit_number(v):
            set_number(v)
            self._emit(structural)

        def commit_formula():
            text = edit.text().strip()
            if not text or text == formula_now():
                return
            if not is_formula(text):
                set_number(float(text))
            elif formula_attr is not None:
                setattr(obj, formula_attr, text)
            else:
                setattr(obj, attr, text)
            start = validate()
            if formula_attr is not None and start is not None and start > 0:
                setattr(obj, attr, start)  # what the editor shows meanwhile (inertia ...)
            self._emit(structural)
            if check:
                check()

        def switch(on):
            if on:
                edit.setText(edit.text() or f"{spin.value():g}")
                edit.setFocus()
                edit.selectAll()
            else:
                set_number(spin.value())
                self._emit(structural)
            show()
            if check:
                check()

        spin.valueChanged.connect(commit_number)
        edit.editingFinished.connect(commit_formula)
        toggle.toggled.connect(switch)
        self.form.addRow(label, row)
        self.form.addRow(message)
        show()

        def refresh():
            if not formula_now():
                spin.blockSignals(True)
                spin.setValue(float(getattr(obj, attr)))
                spin.blockSignals(False)

        self._refreshers.append(refresh)

    def _freedom(self):
        """The scene's freedom analysis, or None when the scene cannot be built."""
        try:
            return analyse(self.scene)
        except (SceneError, ValueError):
            return None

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
        if b.is_group:
            self._build_group(b)
            return
        if b.is_mesh:
            from physics_sim.mesh import describe

            info = QLabel(describe(np.asarray(b.mesh_vertices), np.asarray(b.mesh_faces))
                          + (f", {len(b.mesh_pieces)} convex pieces" if b.mesh_pieces else "")
                          + f"\nfrom {Path(b.mesh_source).name or 'a file'}")
            info.setWordWrap(True)
            info.setMinimumWidth(10)
            info.setToolTip(b.mesh_source)
            self.form.addRow("Mesh", info)
        else:
            self._choice(b, "shape", "Shape", SHAPES)
        if b.is_mesh:
            pass
        elif b.shape == "box":
            self._vec(b, "size", "Size (m)", True, names=("L", "W", "H"), lo=0.001, decimals=3)
        elif b.shape == "cylinder":
            self._size_index(b, 0, "Radius")
            self._size_index(b, 1, "Length")
        else:
            self._size_index(b, 0, "Radius")
        self._vec(b, "position", "Position (m)", decimals=3)
        self._vec(b, "rotation", "Rotation (°)", lo=-360, hi=360, decimals=1, step=5)
        self._number(b, "mass", "Mass", formula_attr="mass_formula", lo=1e-6, step=0.1,
                     suffix="kg")
        self._bool(b, "fixed", "Fixed in place")
        if not b.fixed:
            self._path(b)
        free = self._freedom()
        if free is not None and b.id in free.bodies:
            can = QLabel(free.bodies[b.id].summary())
            can.setWordWrap(True)
            can.setMinimumWidth(10)
            can.setToolTip("Independent ways this body can move, given what holds it exactly "
                           "(pins, welds, rods). Ropes and springs don't count: they only "
                           "pull or push. Drives (speed or angle motors, rods of changing "
                           "length, paths) may only use ways that are left.")
            self.form.addRow("Can move", can)
            if b.id in free.conflicts:
                warn = QLabel(free.conflicts[b.id])
                warn.setWordWrap(True)
                warn.setMinimumWidth(10)
                warn.setStyleSheet(ERROR_STYLE)
                self.form.addRow(warn)
        self._float(b, "friction", "Friction μ", lo=0, hi=10, step=0.05)
        self._float(b, "restitution", "Bounce e", lo=0, hi=0.99, step=0.05, structural=True)
        self._float(b, "rolling_friction", "Rolling friction", lo=0, hi=1, decimals=4,
                    step=0.001, suffix="m", structural=True)
        if b.restitution > 0 or b.rolling_friction > 0:
            self._note("Bounce e: the speed it leaves a contact with, as a share of the speed "
                       "it hit at (it bounces to e² of its drop height); 0 is the usual dead "
                       "contact. Two bouncy bodies use the average. Rolling friction (m) "
                       "resists rolling with that × the contact force, like a tyre.")
        self._drag(b)
        self._color(b, "color", "Colour")
        self._note("Rotation is x, then y, then z, about the body's own axes. "
                   "In the view: Select (Q) drags a body on the grid (Shift+drag lifts it); "
                   "Move (W), Rotate (E) and Scale (R) show handles on it. Alt while "
                   "dragging turns snapping off. Scaling keeps the mass as it is.")

    def _path(self, b: Body):
        """Driven along a path: move and turn formulas, from the start pose."""
        driven = QCheckBox("Follow a path")
        driven.setChecked(b.driven)
        driven.setToolTip("Move this body along a path you give (a shake table, a moving "
                          "base, a conveyor), whatever pushes on it. It keeps its mass, so "
                          "the force the path needs includes moving the body itself.")

        def toggle(on):
            b.driven = bool(on)
            self._emit(True)
            QTimer.singleShot(0, lambda: self.show_item(self.scene, self.item))

        driven.toggled.connect(toggle)
        self.form.addRow("Driven", driven)
        if not b.driven:
            return
        message = QLabel()
        message.setWordWrap(True)
        message.setMinimumWidth(10)
        message.setStyleSheet(ERROR_STYLE)

        def validate():
            message.hide()
            try:
                preview = ScenePreview(self.scene)
                for i, value in enumerate([*b.path, *b.path_turn]):
                    if is_formula(value):
                        preview.value(value, f"{'Move' if i < 3 else 'Turn'} {'xyz'[i % 3]}")
            except (FormulaError, SceneError) as exc:
                message.setText(str(exc))
                message.show()

        edits = {}
        tips = {"path": "offset from the start position (m)",
                "path_turn": "turn from the start orientation (°), applied about the world "
                             "x, then y, then z axes"}
        # one full-width row per axis, so a formula can be read
        for attr, word, unit in (("path", "Move", "m"), ("path_turn", "Turn", "°")):
            for i, axis in enumerate("xyz"):
                value = getattr(b, attr)[i]
                edit = formula_edit(f"{value:g}" if not is_formula(value) else value)
                edit.setToolTip(f"{word} {axis}: {tips[attr]}. A number or a formula in t, "
                                "e.g. 0.05*sin(2*pi*2*t)")

                def commit(edit=edit, attr=attr, i=i):
                    text = edit.text().strip() or "0"
                    value = float(text) if not is_formula(text) else text
                    if value != getattr(b, attr)[i]:
                        getattr(b, attr)[i] = value
                        validate()
                        self._emit(False)

                edit.editingFinished.connect(commit)
                edits[attr, i] = (edit, commit)
                self.form.addRow(f"{word} {axis} ({unit})", edit)

        shapes = QToolButton()
        shapes.setText("Shapes")
        shapes.setToolTip("Fill in a ready-made path for one axis")
        shapes.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(shapes)
        for attr, word, presets in (("path", "Move", PATH_PRESETS), ("path_turn", "Turn",
                                                                      TURN_PRESETS)):
            for i, axis in enumerate("xyz"):
                sub = menu.addMenu(f"{word} {axis}")
                for text, expr in presets:
                    act = QAction(f"{text}    {expr}", sub)

                    def fill(_=False, key=(attr, i), expr=expr):
                        edit, commit = edits[key]
                        edit.setText(expr)
                        commit()

                    act.triggered.connect(fill)
                    sub.addAction(act)
        shapes.setMenu(menu)
        self.form.addRow("", shapes)
        self.form.addRow(message)
        self._bool(b, "drive_rotation", "Drive rotation", structural=True)
        self._note("Off: only the position follows the path and the body turns freely. "
                   "Start paths at rest (e.g. ramp an amplitude up with smoothstep) to avoid "
                   "a jolt. The readout and the plots give the force the path needs "
                   f"({b.name.replace(' ', '_')}.drive_F in formulas).")
        validate()

    def _size_index(self, b: Body, i: int, label: str):
        w = _spin(b.size[i], lo=0.001, suffix="m")

        def commit(v):
            b.size[i] = float(v)
            self._emit(True)

        w.valueChanged.connect(commit)
        self.form.addRow(label, w)

        def refresh():
            w.blockSignals(True)
            w.setValue(b.size[i])
            w.blockSignals(False)

        self._refreshers.append(refresh)

    def _drag(self, b: Body):
        """Air drag: a checkbox for the automatic coefficient, else a field to type one."""
        auto = QCheckBox("Calculate from shape")
        auto.setChecked(b.auto_drag)
        auto.setToolTip("Work out the drag coefficient from the body's shape and its "
                        "direction of travel at every step.")
        self.form.addRow("Drag coefficient", auto)
        info = QLabel()
        info.setWordWrap(True)
        info.setStyleSheet("color: palette(placeholder-text);")
        info.setMinimumWidth(10)
        cd_spin = _spin(b.drag_coefficient, lo=0, hi=100, decimals=3, step=0.05)
        cd_spin.setToolTip("Your own drag coefficient Cd. The exposed area is still worked "
                           "out from the shape and the direction of travel.")
        self.form.addRow("Cd", cd_spin)
        self.form.addRow(info)

        def describe():
            parts = []
            for name, u in zip("xyz", np.eye(3), strict=True):
                cd, area = b.drag_local(u)
                cd = cd if b.auto_drag else b.drag_coefficient
                parts.append(f"{name}: Cd {cd:.2f}, A {area:.4g} m²")
            if b.shape == "sphere":
                text = "Any direction: " + parts[0][3:]
            else:
                text = "Travelling along its own " + "; ".join(parts)
            info.setText(text + ". Air drag is ½ ρ Cd A v²; air density is in the scene "
                         "settings.")
            cd_spin.setEnabled(not b.auto_drag)

        def toggle(checked):
            if not checked and b.auto_drag:
                # start the override from the shape's own value, averaged over its axes
                cds = [shape_drag(b.shape, b.size, u)[0] for u in np.eye(3)]
                b.drag_coefficient = round(float(np.mean(cds)), 2)
                cd_spin.blockSignals(True)
                cd_spin.setValue(b.drag_coefficient)
                cd_spin.blockSignals(False)
            b.auto_drag = bool(checked)
            describe()
            self._emit(False)

        def set_cd(v):
            b.drag_coefficient = float(v)
            describe()
            self._emit(False)

        auto.toggled.connect(toggle)
        cd_spin.valueChanged.connect(set_cd)
        describe()
        self._refreshers.append(describe)

    def _build_attachment(self, a: Attachment):
        self._str(a, "name", "Name")
        self._body_ref(a, "body_a", "Body A")
        self._vec(a, "point_a", "Point on A (m)", decimals=3)
        self._snap_choice(a, "point_a", a.body_a, "Snap on A")
        self._body_ref(a, "body_b", "Body B")
        if a.kind in TWO_POINT_KINDS or self.scene.body(a.body_b) is not None:
            self._vec(a, "point_b", "Point on B (m)", decimals=3)
            self._snap_choice(a, "point_b", a.body_b, "Snap on B")
        if a.kind in TWO_POINT_KINDS:
            self._note("Points are in each body's own frame (world frame for the ground).")
        else:
            self._note(f"The {a.kind} acts at the point on A (in A's frame, or the world "
                       "frame if A is the ground). The point on B is where B should meet "
                       "it: Snap together moves B there.")
        if a.kind == "ball":
            self._note("A ball joint holds the two points together and lets the bodies turn "
                       "every way about it. It has no shape of its own and the two bodies "
                       "don't collide with each other.")
        if a.kind == "pin":
            self._note("A pin is an exact hinge at its anchor point. It has no shape of its "
                       "own, the two bodies it joins don't collide with each other, and only "
                       "where the anchor is on each body matters.")
        self._snap_together(a)
        free = self._freedom()
        conflict = free.conflicts.get(a.id) if free else None
        if a.kind == "pin":
            self._vec(a, "axis", "Hinge axis", decimals=3, step=0.1)
            self._note("Axis in world axes at the start of the run.")
            self._limits(a, "°", 5.0, 2)
            self._joint_spring(a, "N·m/rad", "°", "N·m·s/rad", "Torsion spring", "angle")
            self._motor_choice(a, free)
            if a.motor != "none":
                self._bool(a, "motor_on", "Motor on at start", structural=False)
            if a.motor == "speed":
                self._number(a, "motor_speed", "Target speed", step=0.1, suffix="rad/s")
                self._number(a, "motor_torque", "Max torque", lo=0, suffix="N·m")
                self._float(a, "motor_gain", "Gain", lo=0, step=0.5, suffix="N·m·s/rad")
                self._note("Motor torque = gain × (target − speed), capped at max torque. "
                           "Too high a gain on a light body makes it unstable.")
            elif a.motor == "angle":
                self._number(a, "motor_angle", "Target angle", lo=-1e5, hi=1e5, decimals=2,
                             step=5, suffix="°")
                self._number(a, "motor_torque", "Max torque", lo=0, suffix="N·m")
                self._float(a, "servo_stiffness", "Stiffness", lo=0, step=5, suffix="N·m/rad")
                self._float(a, "servo_damping", "Damping", lo=0, step=0.5, suffix="N·m·s/rad")
                self._note("A servo: torque = stiffness × (target − angle) − damping × speed, "
                           "capped at max torque. The angle counts from where the run starts, "
                           "positive turning right-handed about the axis.")
            elif a.motor == "torque":
                self._number(a, "motor_torque", "Torque", suffix="N·m")
        elif a.kind == "slider":
            self._vec(a, "axis", "Slide axis", decimals=3, step=0.1)
            self._note("B moves along this axis through the point on A, and nothing else: it "
                       "doesn't turn relative to A. Axis in world axes at the start of the "
                       "run. The two bodies don't collide with each other.")
            self._limits(a, "m", 0.01, 4)
            self._joint_spring(a, "N/m", "m", "N·s/m", "Spring", "position")
            self._motor_choice(a, free)
            if a.motor != "none":
                self._bool(a, "motor_on", "Motor on at start", structural=False)
            if a.motor == "speed":
                self._number(a, "motor_speed", "Target speed", step=0.1, suffix="m/s")
                self._number(a, "motor_torque", "Max force", lo=0, suffix="N")
                self._float(a, "motor_gain", "Gain", lo=0, step=5, suffix="N·s/m")
                self._note("Motor force = gain × (target − speed), capped at max force.")
            elif a.motor == "position":
                self._number(a, "motor_position", "Target position", lo=-1e5, hi=1e5,
                             decimals=4, step=0.01, suffix="m")
                self._number(a, "motor_torque", "Max force", lo=0, suffix="N")
                self._float(a, "servo_stiffness", "Stiffness", lo=0, step=100, suffix="N/m")
                self._float(a, "servo_damping", "Damping", lo=0, step=5, suffix="N·s/m")
                self._note("A servo: force = stiffness × (target − position) − damping × "
                           "speed, capped at max force. The position counts from where the run "
                           "starts, positive along the axis.")
            elif a.motor == "force":
                self._number(a, "motor_torque", "Force", suffix="N")
        elif a.kind == "spring":
            self._float(a, "stiffness", "Stiffness", lo=0, step=10, suffix="N/m")
            self._float(a, "damping", "Damping", lo=0, step=1, suffix="N·s/m")
            self._number(a, "rest_length", "Rest length", lo=-1, suffix="m")
            self._note("Rest length −1 uses the distance at the start of the run. A formula "
                       f"can use {a.name.replace(' ', '_')}.L0, that distance.")
        elif a.kind in ("rope", "rod"):
            recheck = (lambda: QTimer.singleShot(0, lambda: self.show_item(self.scene, self.item))) \
                if a.kind == "rod" else None
            self._number(a, "length", "Length", lo=-1, suffix="m", check=recheck)
            if a.kind == "rope":
                self._float(a, "damping", "Damping", lo=0, step=1, suffix="N·s/m")
            self._note("Length −1 uses the distance at the start of the run. Press ƒ to let "
                       "it follow a formula" + (" (a winch)" if a.kind == "rope" else
                       " (a linear actuator)") + f", e.g. {a.name.replace(' ', '_')}.L0 - "
                       "0.1*t.")
        if conflict:
            warn = QLabel(conflict)
            warn.setWordWrap(True)
            warn.setMinimumWidth(10)
            warn.setStyleSheet(ERROR_STYLE)
            self.form.addRow(warn)

    def _build_coupling(self, cp: Coupling) -> None:
        self._str(cp, "name", "Name")
        joints = [a for a in self.scene.attachments if a.kind in ("pin", "slider")]
        for attr, label in (("joint_a", "Joint A"), ("joint_b", "Joint B")):
            w = QComboBox()
            for j in joints:
                w.addItem(f"{j.name}  ({j.kind})", j.id)
            w.setCurrentIndex(max(0, w.findData(getattr(cp, attr))))

            def commit(_=None, w=w, attr=attr):
                setattr(cp, attr, w.currentData())
                self._emit(True)
                QTimer.singleShot(0, lambda: self.show_item(self.scene, self.item))

            w.currentIndexChanged.connect(commit)
            self.form.addRow(label, w)
        ja, jb = self.scene.item(cp.joint_a), self.scene.item(cp.joint_b)
        self._choice(cp, "style", "Kind", COUPLING_STYLES)
        unit_a = "m" if getattr(ja, "kind", "") == "slider" else "rad"
        unit_b = "m" if getattr(jb, "kind", "") == "slider" else "rad"
        suffix = "" if unit_a == unit_b == "rad" else f"{unit_b}/{unit_a}"
        self._float(cp, "ratio", "Ratio (B per A)", structural=True, lo=-1e4, hi=1e4,
                    decimals=4, step=0.1, suffix=suffix)
        text = {
            "gear": "Gears: B turns ratio × A. Meshing gears turn opposite ways, so the "
                    "ratio is negative: −(teeth on A ÷ teeth on B).",
            "belt": "A belt or chain: B turns ratio × A, the same way, so the ratio is "
                    "positive: pulley A's radius ÷ pulley B's.",
            "rack": "Rack and pinion: the slider moves ratio × the pin's turn in radians, so "
                    "the ratio is the pinion's radius in m/rad (or its inverse, rad/m, from "
                    "slider to pin).",
        }[cp.style]
        self._note(text + " Both count from where the run starts. It is exact: no "
                   "backlash or slip.")
        free = self._freedom()
        conflict = free.conflicts.get(cp.id) if free else None
        if conflict:
            label = QLabel(conflict)
            label.setWordWrap(True)
            label.setMinimumWidth(10)
            label.setStyleSheet(ERROR_STYLE)
            self.form.addRow(label)

    def _joint_spring(self, a: Attachment, k_unit, rest_unit, c_unit, title, what) -> None:
        """A spring and damper in the joint: stiffness, rest (may be a formula), damping."""
        self._float(a, "joint_stiffness", title, structural=True, lo=0, hi=1e9, step=1,
                    suffix=k_unit)
        self._number(a, "joint_rest", f"Rest {what}", lo=-1e5, hi=1e5,
                     decimals=2 if rest_unit == "°" else 4, step=1 if rest_unit == "°" else 0.01,
                     suffix=rest_unit)
        self._float(a, "joint_damping", "Joint damping", structural=True, lo=0, hi=1e9,
                    step=0.1, suffix=c_unit)
        if a.sprung():
            self._note(f"Pushes the joint back to its rest {what} (from the start): "
                       f"−stiffness × ({what} − rest) − damping × speed. It only pushes, so "
                       "the conflict check leaves it out.")

    def _limits(self, a: Attachment, unit: str, step: float, decimals: int) -> None:
        """Optional end stops: a tick box and a value for each side."""
        what = "angle" if unit == "°" else "travel"
        for attr, label, default in (("limit_lo", f"Min {what}", -90.0 if unit == "°" else -0.1),
                                     ("limit_hi", f"Max {what}", 90.0 if unit == "°" else 0.1)):
            row = QWidget()
            lay = QHBoxLayout(row)
            lay.setContentsMargins(0, 0, 0, 0)
            on = QCheckBox()
            value = getattr(a, attr)
            on.setChecked(value is not None)
            spin = QDoubleSpinBox()
            spin.setRange(-1e5, 1e5)
            spin.setDecimals(decimals)
            spin.setSingleStep(step)
            spin.setSuffix(f" {unit}")
            spin.setValue(value if value is not None else default)
            spin.setEnabled(value is not None)
            tip = (f"An end stop: the joint can't go past this {what} (counted from where the "
                   "run starts). It pushes only at the end, like a rope going taut.")
            on.setToolTip(tip)
            spin.setToolTip(tip)
            lay.addWidget(on)
            lay.addWidget(spin, 1)

            def commit(_=None, attr=attr, on=on, spin=spin):
                spin.setEnabled(on.isChecked())
                new = spin.value() if on.isChecked() else None
                if new != getattr(a, attr):
                    setattr(a, attr, new)
                    self._emit(True)

            on.toggled.connect(commit)
            spin.editingFinished.connect(commit)
            self.form.addRow(label, row)
        if a.limit_lo is not None and a.limit_hi is not None and a.limit_lo > a.limit_hi:
            self._note(f"Min {what} is above max {what}: the joint is held at the max.")

    def _snap_choice(self, obj, attr, body_id, label) -> None:
        """Which named point an anchor is at ("custom" otherwise); pick one to move it there."""
        b = self.scene.body(body_id)
        if b is None:
            return
        w = QComboBox()
        w.addItem("custom")
        for name, _ in snap_points(b):
            w.addItem(name)
        w.setCurrentText(snap_name(b, getattr(obj, attr)))
        w.setToolTip(f"The named point on {b.name} this end is at. Pick another to move "
                     "it there exactly.")

        def commit(name):
            point = snap_point(b, name)
            if point is None:
                return  # "custom": nothing to move to
            setattr(obj, attr, [float(v) for v in point])
            self._emit(True)
            QTimer.singleShot(0, lambda: self.show_item(self.scene, self.item))

        w.currentTextChanged.connect(commit)
        self.form.addRow(label, w)

    def _snap_together(self, a: Attachment) -> None:
        """Move body B (keeping its rotation) so its anchor meets body A's exactly."""
        b = self.scene.body(a.body_b)
        if b is None:
            return
        btn = QPushButton("Snap together")
        btn.setToolTip(f"Move {b.name}, keeping its rotation, so its point meets the point "
                       "on A exactly")
        message = QLabel()
        message.setWordWrap(True)
        message.setMinimumWidth(10)
        message.setStyleSheet(ERROR_STYLE)
        message.hide()

        def snap():
            why = self.scene.snap_together(a.id)
            if why:
                message.setText(why)
                message.show()
                return
            self._emit(True)
            self.refresh_values()

        btn.clicked.connect(snap)
        self.form.addRow("", btn)
        self.form.addRow(message)

    def _motor_choice(self, a: Attachment, free) -> None:
        """Motor modes; the ones that insist (speed, and angle or position) are greyed out
        when something else already decides the motion."""
        slider = a.kind == "slider"
        hard = ("speed", "position") if slider else ("speed", "angle")
        push = "force" if slider else "torque"
        w = QComboBox()
        w.addItems(list(motor_modes(a.kind)))
        w.setCurrentText(a.motor)
        why = free.drivable.get(a.id) if free else None
        if why and a.motor not in hard:
            model = w.model()
            for mode in hard:
                item = model.item(w.findText(mode))
                item.setEnabled(False)
                item.setToolTip(why)
            w.setToolTip(f"{hard[0].capitalize()} and {hard[1]} modes are off: {why} "
                         f"{push.capitalize()} mode always works: it pushes, it doesn't insist.")
        elif slider:
            w.setToolTip("none, speed (holds a speed), force (a set force), position (a "
                         "servo that holds a position)")
        else:
            w.setToolTip("none, speed (holds a speed), torque (a set torque), angle (a "
                         "servo that holds an angle)")

        def commit(text):
            a.motor = text
            self._emit(True)
            QTimer.singleShot(0, lambda: self.show_item(self.scene, self.item))

        w.currentTextChanged.connect(commit)
        self.form.addRow("Motor", w)
        if why and a.motor not in hard:
            self._note(f"{hard[0].capitalize()} and {hard[1]} modes are unavailable. {why}")

    def _build_load(self, ld: Load):
        self._str(ld, "name", "Name")
        self._body_ref(ld, "body", "Body", allow_ground=False)
        units = {"force": "N", "torque": "N·m", "impulse": "N·s"}[ld.kind]
        if ld.kind != "torque":
            self._vec(ld, "point", "Point (m)", decimals=3)
            self._snap_choice(ld, "point", ld.body, "Snap point")
        if ld.kind != "impulse":
            self._choice(ld, "source", "Varies by", LOAD_SOURCES)
        if ld.uses_table():
            self._table_rows(ld, units)
        else:
            self._magnitude(ld, units)
        vector_table = ld.uses_table() and bool(ld.table) and len(ld.table[0]) == 4
        if vector_table:
            self._note("The table's x, y, z columns give the direction, so there is no "
                       "Direction to set.")
        else:
            self._vec(ld, "direction", "Direction", decimals=3, step=0.1)
        self._choice(ld, "frame", "Direction frame", LOAD_FRAMES, rebuild=False)
        self._bool(ld, "enabled", "On at start", structural=False)
        if ld.kind == "impulse":
            self._float(ld, "fire_time", "Fire at", lo=-1, step=0.1, suffix="s")
            btn = QPushButton("Fire now")
            btn.clicked.connect(lambda: self.fireImpulse.emit(ld.id))
            self.form.addRow("", btn)
            self._note("Fire at −1 means only when you press Fire (while running).")
        else:
            self._preview(ld, units)
        if not ld.uses_table():
            self._note("Magnitude is a formula in t (seconds) using math functions and "
                       "step(t, t0), ramp(t, t0, t1), smoothstep(t, t0, t1), "
                       "pulse(t, t0, width), square(t, period), triangle(t, period). "
                       "Shapes ▾ fills in common ones. It can also use variables and "
                       "readings such as Box1.vx (see the Variables panel).")
        self._note("Point is in the body's frame. Direction frame 'body' turns the load "
                   "with the body. A rule (Variables › Rules) can switch it on or off while "
                   "running.")

    def _magnitude(self, ld: Load, units: str):
        """The expression field, with a menu of ready-made shapes beside it."""
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        edit = formula_edit(ld.magnitude)
        lay.addWidget(edit, 1)

        def commit(text=None):
            text = (text if text is not None else edit.text()).strip()
            if text and text != ld.magnitude:
                ld.magnitude = text
                edit.setText(text)
                self._emit(False)

        edit.editingFinished.connect(commit)
        if ld.kind != "impulse":
            shapes = QToolButton()
            shapes.setText("Shapes")
            shapes.setToolTip("Fill in a ready-made shape over time")
            shapes.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            menu = QMenu(shapes)
            for label, expr in PRESETS:
                act = QAction(f"{label}    {expr}", menu)
                act.triggered.connect(lambda _=False, e=expr: commit(e))
                menu.addAction(act)
            shapes.setMenu(menu)
            lay.addWidget(shapes)
        self.form.addRow(f"Magnitude ({units})", row)

    def _table_rows(self, ld: Load, units: str):
        summary = QLabel()
        summary.setWordWrap(True)
        summary.setMinimumWidth(10)
        try:
            arr = check_table(ld.table)
            cols = "x, y, z" if arr.shape[1] == 4 else "one value"
            source = f" from {ld.table_name}" if ld.table_name else ""
            summary.setText(f"{len(arr)} points{source}, {arr[0, 0]:g}–{arr[-1, 0]:g} s, "
                            f"{cols} per row.")
        except TableError:
            summary.setText("No table yet. Import a CSV file, paste cells from a spreadsheet "
                            "or type the points.")
        self.form.addRow("Table", summary)
        btn = QPushButton("Edit table / import CSV…")

        def edit():
            dlg = TableDialog(self, ld.table, units, ld.name, ld.interpolation, ld.repeat,
                              ld.table_scale)
            if dlg.exec() != TableDialog.DialogCode.Accepted:
                return
            if dlg.table != ld.table:
                ld.table = dlg.table
                ld.table_name = dlg.source_name or ("typed in" if not ld.table_name
                                                    else f"{ld.table_name}, edited")
                self._emit(True)
                QTimer.singleShot(0, lambda: self.show_item(self.scene, self.item))

        btn.clicked.connect(edit)
        self.form.addRow("", btn)
        self._choice(ld, "interpolation", "Between points", INTERPOLATIONS, rebuild=False)
        self._bool(ld, "repeat", "Repeat when done", structural=False)
        self._float(ld, "table_scale", "Scale ×", lo=-1e6, step=0.1, decimals=4)

    def _preview(self, ld: Load, units: str):
        """A small plot of the load over time; a line follows the simulation clock."""
        plot = pg.PlotWidget(background=self.palette().base().color())
        plot.setFixedHeight(140)
        plot.setMinimumWidth(10)
        plot.setMenuEnabled(False)
        plot.setMouseEnabled(False, False)
        plot.hideButtons()
        plot.showGrid(x=True, y=True, alpha=0.25)
        plot.setLabel("left", units)
        plot.setLabel("bottom", "t", units="s")
        message = QLabel()
        message.setWordWrap(True)
        message.setMinimumWidth(10)
        message.setStyleSheet("color: #E45756;")
        if ld.id not in self._spans:
            span = 5.0
            if ld.uses_table():
                try:
                    end = float(check_table(ld.table)[-1, 0])
                    span = max(1.0, (3 if ld.repeat else 1.25) * end)
                except TableError:
                    pass
            self._spans[ld.id] = span
        span_spin = _spin(self._spans[ld.id], lo=0.1, hi=1e5, decimals=1, step=1, suffix="s")
        span_spin.setToolTip("How much time the preview shows")
        self.form.addRow("Preview", plot)
        self.form.addRow("Preview span", span_spin)
        self.form.addRow(message)
        line = pg.InfiniteLine(angle=90, pen=pg.mkPen("#FFB000", width=1.5))
        line.setVisible(False)

        def update():
            plot.clear()
            plot.addItem(line)
            message.hide()
            message.setStyleSheet(ERROR_STYLE)
            span = self._spans[ld.id]
            try:
                try:
                    preview = ScenePreview(self.scene)
                except FormulaError as exc:
                    raise SceneError(str(exc)) from None
                signal = preview.signal(ld)
                if signal.table is None and preview.ev.uses_readings(ld.magnitude):
                    message.setText("This uses readings of the simulation, which count as 0 "
                                    "in this preview.")
                    message.setStyleSheet("color: palette(placeholder-text);")
                    message.show()
                if signal.table is not None:
                    ts, curves = preview_curves(signal.table, ld.interpolation, ld.repeat,
                                                ld.table_scale, span)
                else:
                    ts = np.linspace(0.0, span, 500)
                    values = []
                    for t in ts:
                        try:
                            values.append(signal(float(t))[1])
                        except (ArithmeticError, ValueError, TypeError) as exc:
                            raise SceneError(f"cannot work it out at t = {t:.3g} s: {exc}")
                    curves = [np.array(values)]
            except SceneError as exc:
                message.setText(str(exc))
                message.show()
                return
            names = ("x", "y", "z") if len(curves) == 3 else ("",)
            colors = CURVE_COLORS[1:] if len(curves) == 3 else CURVE_COLORS
            for name, ys, color in zip(names, curves, colors, strict=False):
                plot.plot(ts, ys, pen=pg.mkPen(color, width=2), name=name or None)
            plot.setXRange(0, span, padding=0.02)

        def set_span(v):
            self._spans[ld.id] = float(v)
            update()

        span_spin.valueChanged.connect(set_span)
        self._after_edit = update
        self._time_line = line
        update()

    def _build_group(self, g: Body) -> None:
        """A compound body: where it is, its parts, what moves it; resize by ungrouping."""
        parts = QLabel(", ".join(f"{p.name} ({p.shape}, {p.mass:g} kg)" for p in g.parts))
        parts.setWordWrap(True)
        parts.setMinimumWidth(10)
        self.form.addRow("Parts", parts)
        self._vec(g, "position", "Position (m)", decimals=3)
        self._vec(g, "rotation", "Rotation (°)", lo=-360, hi=360, decimals=1, step=5)
        inertia = np.linalg.eigvalsh(g.inertia_tensor())
        mass = QLabel(f"{g.mass:.4g} kg   (inertia {', '.join(f'{v:.4g}' for v in inertia)} "
                      "kg·m² about its principal axes)")
        mass.setWordWrap(True)
        mass.setMinimumWidth(10)
        self.form.addRow("Mass", mass)
        self._bool(g, "fixed", "Fixed in place")
        if not g.fixed:
            self._path(g)
        free = self._freedom()
        if free is not None and g.id in free.bodies:
            can = QLabel(free.bodies[g.id].summary())
            can.setWordWrap(True)
            can.setMinimumWidth(10)
            self.form.addRow("Can move", can)
        self._drag(g)
        split = QPushButton("Ungroup")
        split.setToolTip("Split it back into its parts where they are now")
        split.clicked.connect(lambda: self.ungroupRequested.emit(g.id))
        self.form.addRow("", split)
        self._note("A group is one rigid body: its parts can't move relative to each other, "
                   "and its mass and inertia are theirs added up exactly, about their combined "
                   "centre of mass (its position). Each part keeps its own friction, bounce "
                   "and colour; ungroup to change them or to resize a part. Air drag uses the "
                   "box round all its parts.")

    def _pair_friction(self, s: Settings) -> None:
        """Friction for particular pairs of bodies (or a body and the ground)."""
        bodies = [(b.name, b.id) for b in self.scene.bodies]
        for row in list(s.pair_friction):
            line = QWidget()
            lay = QHBoxLayout(line)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(4)
            combos = []
            for k, ground in ((0, False), (1, True)):
                w = QComboBox()
                if ground:
                    w.addItem("Ground", "")
                for name, bid in bodies:
                    w.addItem(name, bid)
                w.setCurrentIndex(max(0, w.findData(row[k])))
                w.setMinimumWidth(60)
                lay.addWidget(w, 1)
                combos.append(w)
            low = QWidget()  # its μ and a remove button, on a row of their own
            low_lay = QHBoxLayout(low)
            low_lay.setContentsMargins(0, 0, 0, 0)
            low_lay.setSpacing(4)
            mu = _spin(float(row[2]), lo=0, hi=10, step=0.05)
            low_lay.addWidget(mu, 1)
            gone = QToolButton()
            gone.setText("✕")
            gone.setToolTip("Remove this pair")
            low_lay.addWidget(gone)

            def commit(_=None, row=row, combos=combos, mu=mu):
                row[0], row[1], row[2] = combos[0].currentData(), combos[1].currentData(), \
                    float(mu.value())
                self._emit(True)

            def drop(_=False, row=row):
                s.pair_friction.remove(row)
                self._emit(True)
                QTimer.singleShot(0, lambda: self.show_item(self.scene, self.item))

            for w in combos:
                w.currentIndexChanged.connect(commit)
            mu.valueChanged.connect(commit)
            gone.clicked.connect(drop)
            self.form.addRow("Pair", line)
            self.form.addRow("  its μ", low)
        add = QPushButton("+ Friction for a pair")
        add.setToolTip("Set the friction between two particular bodies, or a body and the "
                       "ground, instead of the larger of their own two")
        add.setEnabled(bool(bodies))

        def new(_=False):
            s.pair_friction.append([bodies[0][1], "", 0.5])
            self._emit(True)
            QTimer.singleShot(0, lambda: self.show_item(self.scene, self.item))

        add.clicked.connect(new)
        self.form.addRow("", add)
        self._note("Where two things touch, the friction is the larger of their two μ, unless "
                   "a pair above sets it.")

    def _build_settings(self, s: Settings):
        self._vec(s, "gravity", "Gravity (m/s²)", decimals=3)
        self._float(s, "air_density", "Air density", lo=0, hi=2000, decimals=3, step=0.05,
                    suffix="kg/m³")
        self._note("Air drag on each body is ½ ρ Cd A v², with Cd and the exposed area A "
                   "from its shape and direction of travel. 0 is a vacuum.")
        self._float(s, "linear_drag", "Extra damping", lo=0, step=0.1, suffix="N·s/m")
        self._float(s, "angular_drag", "Angular damping", lo=0, step=0.01, suffix="N·m·s/rad")
        self._float(s, "timestep", "Time step", lo=0.0001, hi=0.01, decimals=5, step=0.0005,
                    suffix="s")
        self._bool(s, "ground", "Ground plane")
        self._float(s, "ground_size", "Ground size", lo=0.5, hi=10000, decimals=1, step=5,
                    suffix="m", structural=True)
        self._note("A square this wide, centred on the origin. Bodies that go past its edge "
                   "fall off.")
        self._float(s, "ground_friction", "Ground friction μ", lo=0, hi=10, step=0.05)
        self._pair_friction(s)
        self._float(s, "grid", "Snap grid", lo=0, step=0.05, suffix="m", structural=False)
        self._float(s, "arrow_scale", "Arrow scale", lo=0, decimals=5, step=0.001,
                    suffix="m/N", structural=True)
        self._note("Arrow scale 0 sizes arrows to fit the view; the status bar shows the scale.")
        self._note("Nothing selected: these settings apply to the whole scene.")


# --------------------------------------------------------------------- plotting


# data roles of the Plots panel's tree items
_GROUP_KEY = Qt.ItemDataRole.UserRole + 1  # a drop-down's key ("owner" or "owner\nsection")
_GROUP_LABEL = Qt.ItemDataRole.UserRole + 2  # its name, without the plotted count
_SEARCH = Qt.ItemDataRole.UserRole + 3  # a channel's text the filter searches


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
        # channels sorted into drop-downs: owner (a body, joint, load…), then a section
        # (Position, Rotation, Velocity…), then the ticks themselves
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setUniformRowHeights(True)
        self.tree.itemChanged.connect(self._item_changed)
        self.tree.itemExpanded.connect(lambda it: self._remember(it, True))
        self.tree.itemCollapsed.connect(lambda it: self._remember(it, False))
        llay.addWidget(self.filter)
        llay.addWidget(self.tree)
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
        self._units: dict[str, str] = {}
        self._leaves: dict[str, QTreeWidgetItem] = {}  # channel name -> its tick
        self._groups: list[QTreeWidgetItem] = []  # drop-downs, each before its children
        self._expanded: set[str] = set()  # drop-downs the user opened, kept between runs
        self._recorder = None
        self._event_lines: list[pg.InfiniteLine] = []

    def set_events(self, events) -> None:
        """Mark when rules fired: a dashed line with the rule's name ((t, name, what) each)."""
        for line in self._event_lines:
            self.plot.removeItem(line)
        self._event_lines = []
        text = self.palette().text().color()
        for t, name, what in events:
            line = pg.InfiniteLine(
                pos=t, angle=90, movable=False,
                pen=pg.mkPen("#FFB000", width=1.5, style=Qt.PenStyle.DashLine),
                label=name, labelOpts={"position": 0.92, "color": text, "anchors": [(0, 0), (0, 0)]},
            )
            line.setToolTip(f"t = {t:.3f} s  {name}: {what}")
            self.plot.addItem(line, ignoreBounds=True)
            self._event_lines.append(line)

    def set_channels(self, names: list[str], units: list[str] | None = None,
                     groups: list[tuple[str, str]] | None = None) -> None:
        """List the channels to tick. ``groups`` gives each one's (owner, section), as
        :meth:`Simulation.channel_groups` does; without it the list is flat."""
        units = units or [""] * len(names)
        groups = groups or [("", "")] * len(names)
        self._units = dict(zip(names, units, strict=True))
        keep = self._checked | {n for n, it in self._leaves.items()
                                if it.checkState(0) == Qt.CheckState.Checked}
        self.tree.blockSignals(True)
        self.tree.clear()
        self._leaves, self._groups = {}, []
        nodes: dict[str, QTreeWidgetItem] = {}

        def group(key: str, label: str, parent: QTreeWidgetItem | None) -> QTreeWidgetItem:
            if key not in nodes:
                it = QTreeWidgetItem([label])
                it.setData(0, _GROUP_KEY, key)
                it.setData(0, _GROUP_LABEL, label)
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsSelectable)
                if parent is None:
                    self.tree.addTopLevelItem(it)
                else:
                    parent.addChild(it)
                nodes[key] = it
                self._groups.append(it)
            return nodes[key]

        for n, (owner, section) in zip(names[1:], groups[1:], strict=True):  # skip t
            parent = None
            if owner:
                parent = group(owner, owner, None)
                if section:
                    parent = group(f"{owner}\n{section}", section, parent)
            short = n[len(owner) + 1:] if owner and n.startswith(owner + " ") else n
            it = QTreeWidgetItem([self._label(n, short)])
            it.setData(0, Qt.ItemDataRole.UserRole, n)
            it.setData(0, _SEARCH, f"{self._label(n)} {owner} {section}".lower())
            it.setToolTip(0, self._label(n))
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(0, Qt.CheckState.Checked if n in keep else Qt.CheckState.Unchecked)
            if parent is None:
                self.tree.addTopLevelItem(it)
            else:
                parent.addChild(it)
            self._leaves[n] = it
        self.tree.blockSignals(False)
        self._filter(self.filter.text())
        self._sync_curves()

    def channel_items(self) -> dict[str, QTreeWidgetItem]:
        """Each channel's tick, by its full label such as "Box1 x [m]"."""
        return {self._label(n): it for n, it in self._leaves.items()}

    def _label(self, name: str, shown: str | None = None) -> str:
        unit = self._units.get(name, "")
        shown = name if shown is None else shown
        return f"{shown} [{unit}]" if unit else shown

    def _item_changed(self, item: QTreeWidgetItem, _column: int) -> None:
        if item.data(0, Qt.ItemDataRole.UserRole) is not None:
            self._sync_curves()

    def _remember(self, item: QTreeWidgetItem, expanded: bool) -> None:
        key = item.data(0, _GROUP_KEY)
        if key is not None:
            (self._expanded.add if expanded else self._expanded.discard)(key)

    @staticmethod
    def _ticked_under(group: QTreeWidgetItem) -> int:
        count = 0
        for i in range(group.childCount()):
            child = group.child(i)
            if child.data(0, _GROUP_KEY) is not None:
                count += PlotPanel._ticked_under(child)
            elif child.checkState(0) == Qt.CheckState.Checked:
                count += 1
        return count

    def _filter(self, text: str) -> None:
        """Show the channels whose name, owner or section contains ``text``, opening
        every drop-down that holds one; an empty filter restores the user's drop-downs."""
        text = text.lower().strip()
        self.tree.blockSignals(True)  # opening drop-downs here isn't the user's choice
        for it in self._leaves.values():
            it.setHidden(bool(text) and text not in it.data(0, _SEARCH))
        for g in reversed(self._groups):  # sections before their owner
            shown = any(not g.child(i).isHidden() for i in range(g.childCount()))
            g.setHidden(not shown)
            g.setExpanded(shown if text else (g.data(0, _GROUP_KEY) in self._expanded
                                               or self._ticked_under(g) > 0))
        self.tree.blockSignals(False)

    def _show_counts(self) -> None:
        """Say on each drop-down how many of its channels are plotted, so a closed one
        still shows what it holds."""
        self.tree.blockSignals(True)
        for g in self._groups:
            ticked = self._ticked_under(g)
            label = g.data(0, _GROUP_LABEL)
            g.setText(0, f"{label}  ({ticked} plotted)" if ticked else label)
        self.tree.blockSignals(False)

    def _sync_curves(self) -> None:
        self._checked = {n for n, it in self._leaves.items()
                         if it.checkState(0) == Qt.CheckState.Checked}
        self._show_counts()
        for name in list(self._curves):
            if name not in self._checked:
                self.plot.removeItem(self._curves.pop(name))
        for name in sorted(self._checked):
            if name not in self._curves:
                color = self.PALETTE[len(self._curves) % len(self.PALETTE)]
                self._curves[name] = curve = self.plot.plot(name=self._label(name),
                                                            pen=pg.mkPen(color, width=2))
                # draw about one point per pixel, keeping each pixel's highs and lows, so a
                # long run plots as fast as a short one and no peak is lost
                curve.setDownsampling(auto=True, method="peak")
                curve.setClipToView(True)
        self._label_axis()
        self.update_data(self._recorder)

    def _label_axis(self) -> None:
        """Name the y unit when every curve shares it; otherwise point at the legend."""
        units = {self._units.get(n, "") for n in self._curves}
        if not units:
            self.plot.setLabel("left", "")
        elif len(units) == 1:
            self.plot.setLabel("left", units.pop() or "value")
        else:
            self.plot.setLabel("left", "mixed units (see legend)")

    def update_data(self, recorder) -> None:
        self._recorder = recorder
        if recorder is None or not recorder.rows:
            for c in self._curves.values():
                c.setData([], [])
            return
        if not self._curves:
            return  # nothing ticked: nothing to draw
        data = recorder.array()
        t = data[:, 0]
        for name, curve in self._curves.items():
            if name in recorder.names:
                curve.setData(t, data[:, recorder.names.index(name)])
