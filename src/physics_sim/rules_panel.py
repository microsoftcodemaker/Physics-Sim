"""The Rules tab: "when this becomes true, do that", and a log of what fired."""

from __future__ import annotations

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from physics_sim.expressions import FormulaError
from physics_sim.panels import ERROR_STYLE, formula_edit
from physics_sim.scene import ACTION_KINDS, ACTION_LABELS, Action, Rule, Scene
from physics_sim.simulation import SceneError, ScenePreview

MUTED = "color: palette(placeholder-text);"


def action_targets(scene: Scene, kind: str) -> list[tuple[str, str]]:
    """(label, id) of everything an action of this kind can act on."""
    if kind == "set":
        return [(v.name, v.id) for v in scene.variables if v.kind == "parameter"]
    if kind in ("on", "off"):
        return ([(ld.name, ld.id) for ld in scene.loads if ld.kind != "impulse"]
                + [(f"{a.name} motor", a.id) for a in scene.attachments
                   if a.kind in ("pin", "slider") and a.motor != "none"])
    if kind == "break":
        return ([(a.name, a.id) for a in scene.attachments]
                + [(cp.name, cp.id) for cp in scene.couplings])
    if kind == "fire":
        return [(ld.name, ld.id) for ld in scene.loads if ld.kind == "impulse"]
    return []


def rule_problem(scene: Scene, rule: Rule, preview: ScenePreview | None) -> str:
    """What is wrong with a rule, or ""."""
    if preview is not None:
        try:
            preview.ev.compile(rule.condition, f"{rule.name} condition")
            for act in rule.actions:
                if act.kind == "set":
                    preview.ev.compile(act.value, f"{rule.name} set value")
        except FormulaError as exc:
            return str(exc)
    for act in rule.actions:
        if act.kind != "pause" and act.target not in {i for _, i in action_targets(scene, act.kind)}:
            return f"{ACTION_LABELS[act.kind]}: choose what it acts on"
    if not rule.actions:
        return "Add an action: what should happen when the condition becomes true?"
    return ""


class RulesPanel(QWidget):
    changed = Signal(bool)  # structural

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene: Scene | None = None
        self._editable = True
        self._status: dict[str, QLabel] = {}
        self._shown_events = 0

        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        bar = QHBoxLayout()
        self.add_rule = QPushButton("+ Rule")
        self.add_rule.setToolTip("When a condition becomes true, do something: set a parameter, "
                                 "switch a load or motor, break an attachment, fire an impulse "
                                 "or pause")
        self.add_rule.clicked.connect(self._add)
        bar.addWidget(self.add_rule)
        hint = QLabel("Rules fire when their condition turns true; actions happen in that step.")
        hint.setStyleSheet(MUTED)
        bar.addWidget(hint, 1)
        outer.addLayout(bar)

        split = QSplitter()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._host = QWidget()
        self.cards = QVBoxLayout(self._host)
        self.cards.setContentsMargins(0, 0, 0, 0)
        self.cards.setSpacing(6)
        scroll.setWidget(self._host)
        split.addWidget(scroll)
        log = QWidget()
        ll = QVBoxLayout(log)
        ll.setContentsMargins(0, 0, 0, 0)
        title = QLabel("Events")
        title.setStyleSheet(MUTED)
        ll.addWidget(title)
        self.log = QListWidget()
        self.log.setToolTip("What the rules did in this run; also marked on the plots")
        ll.addWidget(self.log)
        split.addWidget(log)
        scroll.setMinimumWidth(380)
        log.setMinimumWidth(140)
        split.setChildrenCollapsible(False)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([3000, 1000])  # scaled to fit: rules get three quarters
        outer.addWidget(split, 1)

    # ---- building

    def set_scene(self, scene: Scene) -> None:
        self.scene = scene
        self.rebuild()

    def set_editable(self, editable: bool) -> None:
        self._editable = editable
        self.rebuild()

    def rebuild(self) -> None:
        while self.cards.count():
            w = self.cards.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        self._status = {}
        self.add_rule.setEnabled(self._editable)
        if self.scene is None:
            return
        try:
            preview = ScenePreview(self.scene)
        except (FormulaError, SceneError):
            preview = None  # the Variables tab says what is wrong
        for r in self.scene.rules:
            self.cards.addWidget(self._card(r, preview))
        if not self.scene.rules:
            hint = QLabel("No rules yet. A rule waits for a condition, e.g. "
                          "Hoist_rope.tension > 30 or Box1.x > 2, then acts once (or every "
                          "time) it becomes true.")
            hint.setWordWrap(True)
            hint.setStyleSheet(MUTED)
            self.cards.addWidget(hint)
        self.cards.addStretch(1)

    def _card(self, r: Rule, preview) -> QFrame:
        card = QFrame()
        card.setObjectName("RuleCard")
        card.setStyleSheet("#RuleCard { border: 1px solid palette(mid); border-radius: 4px; }")
        g = QGridLayout(card)
        g.setContentsMargins(6, 4, 6, 4)
        g.setHorizontalSpacing(6)
        g.setVerticalSpacing(3)
        ed = self._editable

        on = QCheckBox()
        on.setChecked(r.enabled)
        on.setToolTip("Rule is active")
        on.setEnabled(ed)
        on.toggled.connect(lambda v: self._set(r, "enabled", bool(v)))
        name = QLineEdit(r.name)
        name.setEnabled(ed)
        name.setMaximumWidth(160)
        name.editingFinished.connect(
            lambda: name.text().strip() and self._set(r, "name", name.text().strip(), True))
        status = QLabel("")
        status.setStyleSheet(MUTED)
        self._status[r.id] = status
        remove = QToolButton()
        remove.setText("✕")
        remove.setToolTip(f"Remove {r.name}")
        remove.setEnabled(ed)
        remove.clicked.connect(lambda: self._remove(r))
        head = QHBoxLayout()
        head.addWidget(on)
        head.addWidget(name)
        head.addWidget(status, 1)
        head.addWidget(remove)
        g.addLayout(head, 0, 0, 1, 4)

        g.addWidget(QLabel("When"), 1, 0)
        cond = formula_edit(r.condition)
        cond.setEnabled(ed)
        cond.setToolTip("True (non-zero) when the rule should fire, e.g. Rope1.tension > 30, "
                        "t > 2 and Box1.x < 0, or Box1.speed > target")
        cond.editingFinished.connect(
            lambda: self._set(r, "condition", cond.text().strip() or "0", True))
        g.addWidget(cond, 1, 1, 1, 2)
        repeat = QComboBox()
        repeat.addItems(["once", "every time"])
        repeat.setCurrentIndex(int(r.repeat))
        repeat.setEnabled(ed)
        repeat.setToolTip("Fire only the first time it becomes true, or every time it turns "
                          "from false to true")
        repeat.currentIndexChanged.connect(lambda i: self._set(r, "repeat", bool(i)))
        g.addWidget(repeat, 1, 3)

        row = 2
        for act in r.actions:
            g.addWidget(QLabel("then" if row == 2 else "and"), row, 0)
            g.addWidget(self._action(r, act), row, 1, 1, 3)
            row += 1
        add = QToolButton()
        add.setText("+ Action")
        add.setEnabled(ed)
        add.setToolTip("Add something this rule does")
        add.clicked.connect(lambda: self._add_action(r))
        g.addWidget(add, row, 1)
        problem = rule_problem(self.scene, r, preview)
        if problem:
            err = QLabel(problem)
            err.setWordWrap(True)
            err.setMinimumWidth(10)
            err.setStyleSheet(ERROR_STYLE)
            g.addWidget(err, row + 1, 0, 1, 4)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(2, 1)
        return card

    def _action(self, r: Rule, act: Action) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        ed = self._editable
        kind = QComboBox()
        for k in ACTION_KINDS:
            kind.addItem(ACTION_LABELS[k], k)
        kind.setCurrentIndex(max(0, kind.findData(act.kind)))
        kind.setEnabled(ed)

        def set_kind(_):
            act.kind = kind.currentData()
            choices = action_targets(self.scene, act.kind)
            act.target = choices[0][1] if choices else ""
            self._changed(True)

        kind.currentIndexChanged.connect(set_kind)
        lay.addWidget(kind)
        if act.kind != "pause":
            target = QComboBox()
            choices = action_targets(self.scene, act.kind)
            for label, item_id in choices:
                target.addItem(label, item_id)
            if not choices:
                target.addItem("(nothing to choose)", "")
            target.setCurrentIndex(max(0, target.findData(act.target)))
            if act.target != target.currentData():
                act.target = target.currentData() or ""
            target.setEnabled(ed)

            def set_target(_):
                act.target = target.currentData() or ""
                self._changed(False)

            target.currentIndexChanged.connect(set_target)
            lay.addWidget(target, 1)
        if act.kind == "set":
            lay.addWidget(QLabel("to"))
            value = formula_edit(act.value)
            value.setEnabled(ed)
            value.setToolTip("A number or formula, worked out when the rule fires, e.g. 0, "
                             "target + 10 or Arm.x")

            def set_value():
                text = value.text().strip() or "0"
                if text != act.value:
                    act.value = text
                    self._changed(True)

            value.editingFinished.connect(set_value)
            lay.addWidget(value, 1)
        if act.kind == "pause":
            lay.addStretch(1)
        drop = QToolButton()
        drop.setText("✕")
        drop.setToolTip("Remove this action")
        drop.setEnabled(ed)

        def remove():
            r.actions.remove(act)
            self._changed(True)

        drop.clicked.connect(remove)
        lay.addWidget(drop)
        return w

    # ---- edits

    def _set(self, r: Rule, attr: str, value, structural: bool = False) -> None:
        if getattr(r, attr) != value:
            setattr(r, attr, value)
            self._changed(structural)

    def _changed(self, structural: bool) -> None:
        self.changed.emit(structural)
        # rebuild after the signal returns: the edit may come from a widget it deletes
        QTimer.singleShot(0, self.rebuild)

    def _add(self) -> None:
        if self.scene is None:
            return
        self.scene.add_rule(condition="t > 1", actions=[Action("pause")])
        self._changed(True)

    def _add_action(self, r: Rule) -> None:
        choices = action_targets(self.scene, "break")
        r.actions.append(Action("break", choices[0][1]) if choices else Action("pause"))
        self._changed(True)

    def _remove(self, r: Rule) -> None:
        self.scene.remove(r.id)
        self._changed(True)

    # ---- while running

    def clear_events(self) -> None:
        self.log.clear()
        self._shown_events = 0

    def show_state(self, sim) -> None:
        """Each rule's count and last firing, and any new events (None: not running)."""
        for r in self.scene.rules if self.scene else []:
            lab = self._status.get(r.id)
            if lab is None:
                continue
            if sim is None:
                lab.setText("")
                continue
            state = sim._rule_state.get(r.id)
            if not r.enabled:
                lab.setText("off")
            elif not state or not state["count"]:
                lab.setText("waiting")
            else:
                lab.setText(f"fired {int(state['count'])}× · last at {state['last']:.3f} s")
        if sim is not None:
            for t, name, what in sim.events[self._shown_events:]:
                self.log.addItem(f"t = {t:.3f} s   {name}: {what}")
                self.log.scrollToBottom()
            self._shown_events = len(sim.events)


class ControlPanel(QTabWidget):
    """Variables and Rules, side by side as tabs, with Insert reading in the corner."""

    def __init__(self, variables, rules: RulesPanel, parent=None):
        super().__init__(parent)
        self.variables, self.rules = variables, rules
        self.addTab(variables, "Variables")
        self.addTab(rules, "Rules")
        self.setCornerWidget(variables.insert)
        self.setDocumentMode(True)

