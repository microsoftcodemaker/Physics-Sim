"""The Variables panel: parameters with live sliders, formula variables, readings."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from physics_sim.expressions import READING_HELP, READINGS, FormulaError, ident
from physics_sim.panels import ERROR_STYLE, _spin, formula_edit
from physics_sim.scene import Scene, Variable
from physics_sim.simulation import SceneError, ScenePreview

SLIDER_STEPS = 1000


def readings_menu(scene: Scene, pick, parent=None) -> QMenu:
    """A menu of every reading and variable formulas can use; pick(text) on choice."""
    menu = QMenu("Insert reading", parent)
    groups = (("Bodies", [(b.name, "body") for b in scene.bodies]),
              ("Attachments", [(a.name, a.kind) for a in scene.attachments]),
              ("Loads", [(ld.name, "load") for ld in scene.loads]),
              ("Couplings", [(cp.name, "coupling") for cp in scene.couplings]),
              ("Rules", [(r.name, "rule") for r in scene.rules]))
    for title, items in groups:
        if not items:
            continue
        sub = menu.addMenu(title)
        for name, kind in items:
            item_menu = sub.addMenu(f"{name}  ({kind})")
            for q, unit in READINGS[kind].items():
                text = f"{ident(name)}.{q}"
                label = f"{text}    {READING_HELP.get(q, '')}" + (f" [{unit}]" if unit else "")
                act = item_menu.addAction(label)
                act.triggered.connect(lambda _=False, t=text: pick(t))
    others = menu.addMenu("Time and variables")
    for text, label in (("t", "t    time [s]"), ("dt", "dt    time step [s]")):
        act = others.addAction(label)
        act.triggered.connect(lambda _=False, t=text: pick(t))
    for v in scene.variables:
        act = others.addAction(f"{v.name}    {v.kind}" + (f" [{v.unit}]" if v.unit else ""))
        act.triggered.connect(lambda _=False, t=v.name: pick(t))
    helpers = menu.addMenu("Helpers with memory")
    for text, label in (
        ("integral(x)", "integral(x)    running total of x over time"),
        ("derivative(x)", "derivative(x)    rate of change of x"),
        ("prev(x)", "prev(x)    x one step ago (breaks loops)"),
        ("delay(x, 0.1)", "delay(x, seconds)    x as it was that long ago"),
        ("smooth(x, 0.1)", "smooth(x, seconds)    x filtered over that time"),
        ("latch(on, off)", "latch(on, off)    1 once on is true, until off is"),
        ("clamp(x, lo, hi)", "clamp(x, lo, hi)    keep x in a range"),
    ):
        act = helpers.addAction(label)
        act.triggered.connect(lambda _=False, t=text: pick(t))
    return menu


class VariablesPanel(QWidget):
    """Edits the scene's variables; parameters stay adjustable while running."""

    changed = Signal(bool)  # structural
    parameterChanged = Signal(str, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene: Scene | None = None
        self._editable = True
        self._last_formula: QLineEdit | None = None
        self._now: dict[str, QLabel] = {}
        self._param_widgets: dict[str, tuple[QDoubleSpinBox, QSlider]] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        bar = QHBoxLayout()
        self.add_param = QPushButton("+ Parameter")
        self.add_param.setToolTip("A number you set, with a slider you can drag while running")
        self.add_formula = QPushButton("+ Formula")
        self.add_formula.setToolTip("A value worked out every step, after the variables it "
                                    "uses, from other variables and readings, e.g. "
                                    "error = target - Arm_pivot.angle")
        self.insert = QToolButton()
        self.insert.setText("Insert reading")
        self.insert.setToolTip("Insert a reading, variable or helper where the cursor is in "
                               "the formula you were last typing in (here or in Properties)")
        self.insert.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.add_param.clicked.connect(lambda: self._add("parameter"))
        self.add_formula.clicked.connect(lambda: self._add("formula"))
        bar.addWidget(self.add_param)
        bar.addWidget(self.add_formula)
        bar.addStretch(1)
        bar.addWidget(self.insert)
        outer.addLayout(bar)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._host = QWidget()
        self.grid = QGridLayout(self._host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(6)
        self.grid.setVerticalSpacing(4)
        scroll.setWidget(self._host)
        outer.addWidget(scroll, 1)
        self.status = QLabel()
        self.status.setStyleSheet(ERROR_STYLE)
        self.status.setWordWrap(True)
        self.status.setMinimumWidth(10)
        outer.addWidget(self.status)
        QApplication.instance().focusChanged.connect(self._focus_changed)

    # ---- building

    def set_scene(self, scene: Scene) -> None:
        self.scene = scene
        self.rebuild()

    def set_editable(self, editable: bool) -> None:
        """While running only parameter values change; everything else waits for Reset."""
        self._editable = editable
        self.rebuild()

    def rebuild(self) -> None:
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.hide()  # deleteLater waits for the event loop; don't draw it meanwhile
                w.deleteLater()
        for i in range(self.grid.rowCount()):
            self.grid.setRowStretch(i, 0)
        self._now = {}
        self._param_widgets = {}
        self.add_param.setEnabled(self._editable)
        self.add_formula.setEnabled(self._editable)
        if self.scene is None:
            return
        self.refresh_menu()
        heads = ("Name", "", "Value or formula", "", "Slider range", "Now", "Unit", "")
        for col, text in enumerate(heads):
            lab = QLabel(text)
            lab.setStyleSheet("color: palette(placeholder-text);")
            self.grid.addWidget(lab, 0, col)
        for row, v in enumerate(self.scene.variables, start=1):
            self._row(row, v)
        self.grid.setColumnStretch(2, 2)
        self.grid.setColumnStretch(3, 3)
        self.grid.setRowStretch(len(self.scene.variables) + 1, 1)
        if not self.scene.variables:
            hint = QLabel("No variables yet. Add a parameter (a number with a slider) or a "
                          "formula. Any number field with ƒ in Properties, and any load's "
                          "magnitude, can use them by name, along with readings such as "
                          "Box1.vx.")
            hint.setWordWrap(True)
            hint.setStyleSheet("color: palette(placeholder-text);")
            self.grid.addWidget(hint, 1, 0, 1, 8)
        self.validate()

    def refresh_menu(self) -> None:
        """Rebuild Insert reading (names change as the scene is edited)."""
        if self.scene is not None:
            self.insert.setMenu(readings_menu(self.scene, self._insert, self.insert))

    def _row(self, row: int, v: Variable) -> None:
        g = self.grid
        name = QLineEdit(v.name)
        name.setMinimumWidth(name.fontMetrics().horizontalAdvance("slew_error") + 16)
        name.setMaximumWidth(160)
        name.setEnabled(self._editable)

        def rename():
            new = name.text().strip()
            if new and new != v.name:
                v.name = new
                self._changed(True)

        name.editingFinished.connect(rename)
        g.addWidget(name, row, 0)

        # ƒ on: a formula; off: a parameter (the same switch as number fields in Properties)
        kind = QToolButton()
        kind.setText("ƒ")
        kind.setCheckable(True)
        kind.setChecked(v.kind == "formula")
        kind.setEnabled(self._editable)
        kind.setToolTip("Formula (on) or parameter with a slider (off)")

        def set_kind(on):
            text = "formula" if on else "parameter"
            if text != v.kind:
                if text == "formula" and v.formula in ("", "0"):
                    v.formula = f"{v.value:g}"
                v.kind = text
                self._changed(True)
                self.rebuild()

        kind.toggled.connect(set_kind)
        g.addWidget(kind, row, 1)

        if v.kind == "parameter":
            spin = _spin(v.value, lo=-1e9, hi=1e9, decimals=4, step=0.1)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, SLIDER_STEPS)
            slider.setMinimumWidth(80)
            slider.setToolTip("Drag while running to change it live")
            rng = QWidget()
            rl = QHBoxLayout(rng)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(2)
            lo = _spin(v.lo, lo=-1e9, hi=1e9, decimals=3, step=1)
            hi = _spin(v.hi, lo=-1e9, hi=1e9, decimals=3, step=1)
            for w, tip in ((lo, "Slider minimum"), (hi, "Slider maximum")):
                w.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
                w.setToolTip(tip)
                w.setMaximumWidth(64)
            rl.addWidget(lo)
            rl.addWidget(QLabel("–"))
            rl.addWidget(hi)

            def place_slider():
                span = v.hi - v.lo
                pos = 0 if span <= 0 else round((v.value - v.lo) / span * SLIDER_STEPS)
                slider.blockSignals(True)
                slider.setValue(max(0, min(SLIDER_STEPS, pos)))
                slider.blockSignals(False)

            def set_value(x):
                v.value = float(x)
                place_slider()
                self.parameterChanged.emit(v.name, v.value)
                self._changed(False)

            def slide(pos):
                value = v.lo + (v.hi - v.lo) * pos / SLIDER_STEPS
                spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(False)
                v.value = float(spin.value())
                self.parameterChanged.emit(v.name, v.value)
                self._changed(False)

            def set_range(_=None):
                v.lo, v.hi = float(lo.value()), float(hi.value())
                place_slider()
                self._changed(False)

            spin.valueChanged.connect(set_value)
            slider.valueChanged.connect(slide)
            lo.valueChanged.connect(set_range)
            hi.valueChanged.connect(set_range)
            lo.setEnabled(self._editable)
            hi.setEnabled(self._editable)
            place_slider()
            g.addWidget(spin, row, 2)
            g.addWidget(slider, row, 3)
            g.addWidget(rng, row, 4)
            self._param_widgets[v.name] = (spin, slider)
        else:
            edit = formula_edit(v.formula)
            edit.setEnabled(self._editable)

            def set_formula():
                text = edit.text().strip() or "0"
                if text != v.formula:
                    v.formula = text
                    self._changed(True)

            edit.editingFinished.connect(set_formula)
            g.addWidget(edit, row, 2, 1, 3)
            now = QLabel("–")
            now.setToolTip("Its value now (while a simulation is running)")
            # a fixed size wide enough for any value: changing its text every frame then
            # doesn't make Qt lay the whole panel out again
            now.setFixedSize(max(56, now.fontMetrics().horizontalAdvance("-8.888e+88") + 8),
                             now.sizeHint().height())
            g.addWidget(now, row, 5)
            self._now[v.name] = now

        unit = QLineEdit(v.unit)
        unit.setMaximumWidth(60)
        unit.setPlaceholderText("unit")
        unit.setToolTip("Shown in plots and the CSV header")
        unit.setEnabled(self._editable)

        def set_unit():
            if unit.text().strip() != v.unit:
                v.unit = unit.text().strip()
                self._changed(False)

        unit.editingFinished.connect(set_unit)
        g.addWidget(unit, row, 6)

        remove = QToolButton()
        remove.setText("✕")
        remove.setToolTip(f"Remove {v.name}")
        remove.setEnabled(self._editable)

        def drop():
            self.scene.remove(v.id)
            self._changed(True)
            self.rebuild()

        remove.clicked.connect(drop)
        g.addWidget(remove, row, 7)

    # ---- actions

    def _add(self, kind: str) -> None:
        if self.scene is None:
            return
        if kind == "parameter":
            self.scene.add_variable("parameter", name=self.scene.unique_name("p"), value=1.0,
                                    lo=0.0, hi=10.0)
        else:
            self.scene.add_variable("formula", name=self.scene.unique_name("f"), formula="0")
        self._changed(True)
        self.rebuild()

    def _changed(self, structural: bool) -> None:
        self.validate()
        self.changed.emit(structural)

    def validate(self) -> None:
        """Check names and formulas; say what is wrong under the table."""
        if self.scene is None:
            return
        try:
            preview = ScenePreview(self.scene)
            preview.ev.set_time(0.0)
            preview.update()
        except (FormulaError, SceneError) as exc:
            self.status.setText(str(exc))
            return
        self.status.setText("")  # only problems show here, so the rows keep the room

    def show_values(self, values: dict[str, float] | None) -> None:
        """Show each formula's value now, and parameters a rule has set (None: not running)."""
        for name, lab in self._now.items():
            text = "–" if values is None or name not in values else f"{values[name]:.4g}"
            if text != lab.text():
                lab.setText(text)
        for name, (spin, slider) in self._param_widgets.items():
            if values is not None and name in values and spin.value() != values[name]:
                v = next(v for v in self.scene.variables if v.name == name)
                for w in (spin, slider):
                    w.blockSignals(True)
                spin.setValue(values[name])
                span = v.hi - v.lo
                slider.setValue(0 if span <= 0 else round((values[name] - v.lo) / span
                                                          * SLIDER_STEPS))
                for w in (spin, slider):
                    w.blockSignals(False)

    # ---- inserting readings into the last formula typed in

    def _focus_changed(self, _old, new) -> None:
        if isinstance(new, QLineEdit) and new.property("formula"):
            self._last_formula = new

    def _insert(self, text: str) -> None:
        edit = self._last_formula
        try:
            alive = edit is not None and edit.isVisible() and edit.isEnabled()
        except RuntimeError:  # deleted with its form
            alive = False
        if not alive:
            QApplication.clipboard().setText(text)
            self.status.setText(f"Copied {text}. Click in a formula first to insert it there.")
            return
        edit.setFocus()
        edit.insert(text)
        edit.editingFinished.emit()
