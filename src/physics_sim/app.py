"""Main window."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from physics_sim.icons import tool_icon
from physics_sim.panels import PlotPanel, PropertyEditor, SceneTree
from physics_sim.rules_panel import ControlPanel, RulesPanel
from physics_sim.scene import (
    ATTACHMENT_KINDS,
    LOAD_KINDS,
    SHAPES,
    Body,
    Load,
    Scene,
    euler_xyz_to_matrix,
    matrix_to_euler_xyz,
)
from physics_sim.simulation import Recorder, SceneError, Simulation
from physics_sim.transport import TransportBar
from physics_sim.variables_panel import VariablesPanel
from physics_sim.viewport import Viewport

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
LOGO = Path(__file__).resolve().parent / "assets" / "logo.svg"
FPS = 60


class MainWindow(QMainWindow):
    def __init__(self, path: str | None = None):
        super().__init__()
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1500, int(screen.width() * 0.92)), min(950, int(screen.height() * 0.9)))
        self.scene = Scene()
        self.path: Path | None = None
        self.dirty = False
        self.selected = ""
        self.sim: Simulation | None = None
        self.recorder: Recorder | None = None
        self.running = False
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._snapshot = self.scene.to_dict()
        self._tick_count = 0
        self._events_shown = 0

        self.viewport = Viewport(self)
        # the select / move / rotate / scale tools sit in a strip down the view's left edge
        self.tool_bar = QToolBar("Tools")
        self.tool_bar.setObjectName("Tools")
        self.tool_bar.setOrientation(Qt.Orientation.Vertical)
        self.tool_bar.setIconSize(QSize(22, 22))
        self.tool_bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        central = QWidget()
        self._central = QVBoxLayout(central)
        self._central.setContentsMargins(0, 0, 0, 0)
        self._central.setSpacing(0)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self.tool_bar)
        row.addWidget(self.viewport, 1)
        self._central.addLayout(row, 1)
        self.setCentralWidget(central)  # the simulation bar joins below in _build_actions
        self.tree = SceneTree()
        self.props = PropertyEditor()
        self.plots = PlotPanel()
        self.variables = VariablesPanel()
        self.rules = RulesPanel()
        self.control = ControlPanel(self.variables, self.rules)
        self._dock("Scene", self.tree, Qt.DockWidgetArea.LeftDockWidgetArea)
        self._dock("Properties", self.props, Qt.DockWidgetArea.RightDockWidgetArea)
        self._dock("Plots", self.plots, Qt.DockWidgetArea.BottomDockWidgetArea)
        # variables sit beside the plots: both are used while the simulation runs
        self._dock("Variables", self.control, Qt.DockWidgetArea.BottomDockWidgetArea)
        self.splitDockWidget(self.findChild(QDockWidget, "Plots"),
                             self.findChild(QDockWidget, "Variables"), Qt.Orientation.Horizontal)
        QTimer.singleShot(0, self.size_bottom_docks)  # once the window has its size
        # plots take about a quarter of the height, so short screens keep a usable 3D view
        self.resizeDocks([self.findChild(QDockWidget, "Plots")],
                         [max(150, min(300, self.height() // 4))], Qt.Orientation.Vertical)

        self.arrow_label = QLabel()
        self.arrow_label.setStyleSheet("padding: 0 10px;")
        self.statusBar().addPermanentWidget(self.arrow_label)

        self._build_actions()
        self._connect()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(1000 // FPS)

        if path:
            self.open_path(Path(path))
        else:
            self._refresh_all()
        self._update_title()

    # ------------------------------------------------------------------ setup

    def size_bottom_docks(self) -> None:
        """Plots get most of the bottom; Variables the rest."""
        self.resizeDocks(
            [self.findChild(QDockWidget, "Plots"), self.findChild(QDockWidget, "Variables")],
            [self.width() * 3 // 5, self.width() * 2 // 5], Qt.Orientation.Horizontal)

    def _dock(self, title: str, widget, area) -> None:
        dock = QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(widget)
        self.addDockWidget(area, dock)

    def _act(self, text, slot=None, shortcut=None, checkable=False, tip=None) -> QAction:
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        a.setCheckable(checkable)
        if tip:
            a.setToolTip(tip)
            a.setStatusTip(tip)
        if slot:
            a.triggered.connect(slot)
        return a

    def _build_actions(self) -> None:
        mb = self.menuBar()
        file_menu = mb.addMenu("&File")
        file_menu.addAction(self._act("&New", self.new_scene, "Ctrl+N"))
        file_menu.addAction(self._act("&Open…", self.open_dialog, "Ctrl+O"))
        file_menu.addAction(self._act("&Save", self.save, "Ctrl+S"))
        file_menu.addAction(self._act("Save &As…", self.save_as, "Ctrl+Shift+S"))
        examples = file_menu.addMenu("Examples")
        for p in sorted(EXAMPLES.glob("*.json")):
            examples.addAction(self._act(p.stem.replace("_", " ").capitalize(),
                                         lambda _=False, p=p: self.open_path(p)))
        file_menu.addSeparator()
        self.export_action = self._act("Export &CSV…", self.export_csv, "Ctrl+E")
        file_menu.addAction(self.export_action)
        file_menu.addSeparator()
        file_menu.addAction(self._act("&Quit", self.close, "Ctrl+Q"))

        edit = mb.addMenu("&Edit")
        self.undo_action = self._act("&Undo", self.undo, "Ctrl+Z")
        self.redo_action = self._act("&Redo", self.redo, "Ctrl+Y")
        self.delete_action = self._act("&Delete", self.delete_selected, "Delete")
        self.rotate_action = self._act("&Rotate 15° about z", self.rotate_selected, "Shift+R")
        self.ground_action = self._act("Place on &ground", self.place_on_ground, "G")
        self.duplicate_action = self._act("D&uplicate", self.duplicate_selected, "Ctrl+D")
        for a in (self.undo_action, self.redo_action, None, self.delete_action,
                  self.duplicate_action, self.rotate_action, self.ground_action):
            edit.addSeparator() if a is None else edit.addAction(a)

        view = mb.addMenu("&View")
        view.addAction(self._act("Reset camera", self.viewport.reset_camera, "Home"))
        for dock in self.findChildren(QDockWidget):
            view.addAction(dock.toggleViewAction())

        help_menu = mb.addMenu("&Help")
        help_menu.addAction(self._act("&About Physics Sim", self.show_about))

        tb = QToolBar("Build")
        tb.setObjectName("Build")
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.addToolBar(tb)
        self.build_bar = tb
        self.edit_actions: list[QAction] = []
        for shape in SHAPES:
            a = self._act(f"+ {shape.capitalize()}", lambda _=False, s=shape: self.add_body(s),
                          tip=f"Add a {shape}")
            tb.addAction(a)
            self.edit_actions.append(a)
        tb.addSeparator()

        self.mode_group = QActionGroup(self)
        self.mode_actions: dict[str, QAction] = {}
        tools = (
            ("select", "Q", ("Select (Q): click to select, drag a body to slide it on the grid, "
                            "Shift+drag to lift it")),
            ("move", "W", "Move (W): drag an arrow or square on the selected body"),
            ("rotate", "E", "Rotate (E): drag a ring on the selected body"),
            ("scale", "R", ("Scale (R): drag a cube on the selected body, or the centre to "
                           "scale evenly")),
        )
        for mode, key, tip in tools:
            a = self._act(mode.capitalize(), lambda _=False, m=mode: self.set_mode(m), key,
                          checkable=True, tip=tip)
            a.setIcon(tool_icon(mode))
            self.mode_group.addAction(a)
            self.mode_actions[mode] = a
            self.tool_bar.addAction(a)
            if mode != "select":
                self.edit_actions.append(a)
        tips = {
            "pin": "Hinge: click the pivot on one body, then the other body or the ground",
            "weld": "Rigid joint: click the joint point, then the other body",
            "spring": "Spring: click one end, then the other",
            "rope": "Rope (pulls only): click one end, then the other",
            "rod": "Rigid rod (fixed length): click one end, then the other",
            "force": "Point force: click a point on a body",
            "torque": "Torque: click a body",
            "impulse": "Impulse: click a point on a body",
        }
        for mode in (*ATTACHMENT_KINDS, *LOAD_KINDS):
            if mode in ("pin", "force"):
                tb.addSeparator()
            a = self._act(mode.capitalize(), lambda _=False, m=mode: self.set_mode(m),
                          checkable=True, tip=tips[mode])
            self.mode_group.addAction(a)
            self.mode_actions[mode] = a
            tb.addAction(a)
            self.edit_actions.append(a)
        self.mode_actions["select"].setChecked(True)

        # Simulation controls: their own menu, and a bar between the view and the plots
        self.run_action = self._act("Run", self.toggle_run, "Space", tip="Run or pause (Space)")
        self.step_action = self._act("Step", self.step_once, "S",
                                     tip="Advance one frame and pause (S)")
        self.reset_action = self._act("Reset", self.reset_sim, "Ctrl+R",
                                      tip="Stop and go back to editing (Ctrl+R)")
        self.run_action.setIcon(tool_icon("play"))
        self.step_action.setIcon(tool_icon("step"))
        self.reset_action.setIcon(tool_icon("stop"))
        self.export_action.setIcon(tool_icon("export"))
        self.export_action.setToolTip("Save every recorded quantity to a CSV file (Ctrl+E)")
        sim_menu = QMenu("&Simulate", self)
        for a in (self.run_action, self.step_action, self.reset_action, None,
                  self.export_action):
            sim_menu.addSeparator() if a is None else sim_menu.addAction(a)
        mb.insertMenu(help_menu.menuAction(), sim_menu)
        self.transport = TransportBar(self.run_action, self.step_action, self.reset_action,
                                      self.export_action)
        self._central.addWidget(self.transport)
        # a plain button (not a toggle), so it doesn't read as a state like Running
        vars_dock = self.findChild(QDockWidget, "Variables")
        vars_action = self._act("Variables", lambda: self._show_dock(vars_dock),
                                tip="Show the Variables panel: parameters with sliders you "
                                    "can drag while running, formulas, and rules")
        vars_action.setIcon(tool_icon("sliders"))
        self.transport.add_panel_button(vars_action)
        self.edit_actions += [self.undo_action, self.redo_action, self.delete_action,
                              self.rotate_action, self.ground_action, self.duplicate_action]

        QShortcut(QKeySequence("Esc"), self, self._escape)

    def _connect(self) -> None:
        vp = self.viewport
        vp.itemClicked.connect(self.select)
        vp.bodyDragged.connect(lambda _: self.props.refresh_values())
        vp.dragFinished.connect(lambda _: self._commit(structural=False))
        vp.attachmentRequested.connect(self._create_attachment)
        vp.loadRequested.connect(self._create_load)
        vp.status.connect(lambda msg: self.statusBar().showMessage(msg))
        vp.arrowScale.connect(self.arrow_label.setText)
        self.tree.itemSelected.connect(self.select)
        self.props.changed.connect(self._property_changed)
        self.variables.changed.connect(self._variables_changed)
        self.variables.parameterChanged.connect(self._parameter_changed)
        self.rules.changed.connect(self._variables_changed)
        self.props.fireImpulse.connect(self.fire_impulse)

    # --------------------------------------------------------------- editing

    def _commit(self, structural: bool = True) -> None:
        """Record an edit for undo and refresh what depends on it."""
        snap = self.scene.to_dict()
        if snap != self._snapshot:
            self._undo.append(self._snapshot)
            self._redo.clear()
            self._snapshot = snap
            self.dirty = True
            self._update_title()
        if structural:
            self.viewport.rebuild()
            self.tree.set_scene(self.scene, self.selected)
        else:
            self.viewport.update_poses(render=True)

    def _property_changed(self, item_id: str, structural: bool) -> None:
        self._commit(structural=True)
        if structural:
            self.tree.set_scene(self.scene, self.selected)

    def _show_dock(self, dock: QDockWidget) -> None:
        dock.show()
        dock.raise_()

    def _variables_changed(self, structural: bool) -> None:
        self.variables.refresh_menu()
        if self.sim is None:
            self._commit(structural=False)
            if structural:  # previews and formula checks in Properties use variables
                self._show_properties()
        else:  # a parameter moved while running: keep it, without an undo step
            self.dirty = True
            self._update_title()

    def _parameter_changed(self, name: str, value: float) -> None:
        if self.sim is not None:
            self.sim.set_parameter(name, value)

    def _refresh_all(self) -> None:
        self.viewport.set_scene(self.scene)
        self.tree.set_scene(self.scene, self.selected)
        self.variables.set_scene(self.scene)
        self.rules.set_scene(self.scene)
        self._show_properties()

    def _show_properties(self) -> None:
        item = self.scene.item(self.selected) if self.selected else None
        self.props.show_item(self.scene, item if item else self.scene.settings)
        self._update_readout()

    def select(self, item_id: str) -> None:
        if item_id and self.scene.item(item_id) is None:
            item_id = ""
        self.selected = item_id
        self.tree.select(item_id)
        self.viewport.set_selection(item_id)
        self._show_properties()

    def set_mode(self, mode: str) -> None:
        if self.sim is not None and mode != "select":
            return
        self.mode_actions[mode].setChecked(True)
        self.viewport.set_mode(mode)

    def _escape(self) -> None:
        if self.viewport._pending is not None:
            self.viewport.cancel_pending()
        elif self.viewport.mode != "select":
            self.set_mode("select")
        else:
            self.select("")

    def _free_spot(self, b: Body) -> None:
        cam = self.viewport.plotter.camera
        focal, eye = np.asarray(cam.focal_point), np.asarray(cam.position)
        look = focal - eye
        right = np.array([look[1], -look[0], 0.0])
        right = right / (np.linalg.norm(right) or 1.0)
        spot = np.round(focal[:2], 1)
        others = [np.asarray(o.position[:2]) for o in self.scene.bodies if o is not b]
        while any(np.linalg.norm(spot - o) < 0.35 for o in others):
            spot = np.round(spot + 0.4 * right[:2], 1)
        b.position = [float(spot[0]), float(spot[1]), b.half_height()]

    def add_body(self, shape: str) -> None:
        if self.sim is not None:
            return
        b = self.scene.add_body(shape)
        self._free_spot(b)
        self.selected = b.id
        self._commit()
        self.select(b.id)

    def _create_attachment(self, kind, a, pa, b, pb) -> None:
        if a is None and b is None:
            self.statusBar().showMessage("At least one end must be on a body.")
            return
        body_a, body_b = self.scene.body(a), self.scene.body(b)
        local_a = list(body_a.to_local(pa) if body_a else pa)
        local_b = list(body_b.to_local(pb) if body_b else pb)
        kw = {"body_a": a, "body_b": b, "point_a": local_a, "point_b": local_b}
        if kind == "pin":
            kw["axis"] = self.viewport.view_axis()
        att = self.scene.add_attachment(kind, **kw)
        self.set_mode("select")
        self._commit()
        self.select(att.id)
        self.statusBar().showMessage(
            f"Added {att.name}: {self.scene.body_name(a)} – {self.scene.body_name(b)}."
        )

    def _create_load(self, kind, body_id, point) -> None:
        b = self.scene.body(body_id)
        kw = {"point": list(b.to_local(point))}
        if kind == "torque":
            kw = {"direction": self.viewport.view_axis()}
        ld = self.scene.add_load(kind, body_id, **kw)
        self.set_mode("select")
        self._commit()
        self.select(ld.id)

    def delete_selected(self) -> None:
        if self.sim is None and self.selected:
            self.scene.remove(self.selected)
            self.selected = ""
            self._commit()
            self.select("")

    def duplicate_selected(self) -> None:
        b = self.scene.item(self.selected)
        if self.sim is not None or not isinstance(b, Body):
            return
        data = json.loads(json.dumps(b.__dict__))
        data.pop("id")
        data["name"] = self.scene.unique_name(b.shape.capitalize())
        copy = Body(**data)
        copy.position = [b.position[0] + 0.4, b.position[1], b.position[2]]
        self.scene.bodies.append(copy)
        self._commit()
        self.select(copy.id)

    def rotate_selected(self) -> None:
        b = self.scene.item(self.selected)
        if self.sim is None and isinstance(b, Body):
            rz = euler_xyz_to_matrix([0, 0, 15])
            b.rotation = [round(v, 6) for v in matrix_to_euler_xyz(rz @ b.matrix())]
            self._commit()
            self.props.refresh_values()

    def place_on_ground(self) -> None:
        b = self.scene.item(self.selected)
        if self.sim is None and isinstance(b, Body):
            b.position[2] = b.half_height()
            self._commit(structural=False)
            self.props.refresh_values()

    def _restore(self, snap: dict) -> None:
        self.scene = Scene.from_dict(snap)
        self._snapshot = snap
        self.dirty = True
        if not self.scene.item(self.selected):
            self.selected = ""
        self._refresh_all()
        self.viewport.set_selection(self.selected)
        self._update_title()

    def undo(self) -> None:
        if self.sim is None and self._undo:
            self._redo.append(self._snapshot)
            self._restore(self._undo.pop())

    def redo(self) -> None:
        if self.sim is None and self._redo:
            self._undo.append(self._snapshot)
            self._restore(self._redo.pop())

    # ------------------------------------------------------------- simulation

    def _start(self) -> bool:
        if self.sim is not None:
            return True
        try:
            self.sim = Simulation(self.scene)
        except SceneError as exc:
            QMessageBox.warning(self, "Cannot run this scene", str(exc))
            return False
        self.recorder = Recorder(self.sim.channel_names(), self.sim.channel_units())
        self.recorder.add(self.sim.sample())
        self.plots.set_channels(self.recorder.names, self.recorder.units)
        self.plots.update_data(self.recorder)
        self.set_mode("select")
        self.viewport.set_simulation(self.sim)
        self.viewport.set_selection(self.selected)
        for a in self.edit_actions:
            a.setEnabled(False)
        self.props.set_editable(False)
        self.variables.set_editable(False)
        self.variables.show_values(self.sim.variables())
        self.rules.set_editable(False)
        self.rules.clear_events()
        self.rules.show_state(self.sim)
        self.plots.set_events([])
        self._events_shown = 0
        return True

    def _set_running(self, running: bool, slow: bool = False) -> None:
        """Keep the Run/Pause button, the state chip and the clock in step."""
        self.running = running
        self.run_action.setText("Pause" if running else "Run")
        self.run_action.setIcon(tool_icon("pause" if running else "play"))
        self.transport.set_running(running)
        if self.sim is None:
            self.transport.show_state("editing", 0.0)
        else:
            self.transport.show_state("running" if running else "paused", self.sim.time,
                                      slow and running)

    def toggle_run(self) -> None:
        if self.running:
            self._set_running(False)
        elif self._start():
            self._set_running(True)

    def step_once(self) -> None:
        if self._start():
            self._set_running(False)
            self._advance()

    def reset_sim(self) -> None:
        self.running = False
        self.sim = None
        self.viewport.set_simulation(None)
        self.viewport.set_selection(self.selected)
        for a in self.edit_actions:
            a.setEnabled(True)
        self.props.set_editable(True)
        self.variables.set_editable(True)
        self.variables.show_values(None)
        self.rules.set_editable(True)
        self.rules.show_state(None)
        self.props.set_time(None)
        self._update_readout()
        self._set_running(False)

    def fire_impulse(self, load_id: str) -> None:
        if self.sim is None:
            self.statusBar().showMessage("Start the simulation first, then fire the impulse.")
            return
        self.sim.fire_impulse(load_id)

    def _tick(self) -> None:
        if self.running:
            self._advance()

    def _advance(self) -> None:
        sim = self.sim
        steps = max(1, round(self.transport.speed_value() / FPS / sim.model.opt.timestep))
        start = time.perf_counter()
        try:
            sim.step(steps)
        except Exception as exc:  # noqa: BLE001 - e.g. a load expression failing at some t
            self._set_running(False)
            QMessageBox.warning(self, "Simulation stopped", str(exc))
            return
        if not np.all(np.isfinite(sim.data.qpos)):
            self._set_running(False)
            QMessageBox.warning(self, "Simulation became unstable",
                                "Positions are no longer finite. Try a smaller time step, "
                                "a lower motor gain or softer springs.")
            return
        self.recorder.add(sim.sample())
        self.viewport.update_poses(render=True)
        self._tick_count += 1
        if self._tick_count % 6 == 0 or not self.running:
            self.plots.update_data(self.recorder)
        self._update_readout()
        slow = (time.perf_counter() - start) * FPS > 1
        self.transport.show_state("running" if self.running else "paused", sim.time,
                                  slow and self.running)
        self.props.set_time(sim.time)
        self.variables.show_values(sim.variables())
        self.rules.show_state(sim)
        if len(sim.events) != self._events_shown:
            self._events_shown = len(sim.events)
            self.plots.set_events(sim.events)
            self.plots.update_data(self.recorder)
        if sim.pause_requested:  # a rule's Pause action
            sim.pause_requested = False
            self._set_running(False)
            t, name, _ = next(e for e in reversed(sim.events) if "paused" in e[2])
            self.statusBar().showMessage(f"Paused by {name} at t = {t:.3f} s")

    def _update_readout(self) -> None:
        sim, item = self.sim, self.scene.item(self.selected) if self.selected else None
        if sim is None or item is None:
            self.props.set_readout("")
            return
        lines = []
        if isinstance(item, Body):
            pos, rot = sim.body_pose(item.id)
            vel = sim._velocity(item.id)
            lines += [
                f"position  {fmt(pos)} m",
                f"rotation  {fmt(matrix_to_euler_xyz(rot), 1)} °",
                f"velocity  {fmt(vel[3:])} m/s   |v| {np.linalg.norm(vel[3:]):.3f}",
                f"ang. vel  {fmt(vel[:3])} rad/s",
            ]
            if item.driven and not item.fixed:
                df, dm = sim.drive_force(item.id)
                lines += [f"path F  {fmt(df)} N   |F| {np.linalg.norm(df):.3f}",
                          f"path M  {fmt(dm)} N·m   |M| {np.linalg.norm(dm):.3f}"]
            force, cd, area = sim.air_drag(item.id)
            if self.scene.settings.air_density > 0:
                lines.append(f"air drag  {force:.3f} N   (Cd {cd:.2f}, A {area:.4g} m²)")
        elif isinstance(item, Load):
            arrows = {lid: vec for lid, _, vec in sim.load_arrows()}
            vec = arrows.get(item.id, np.zeros(3))
            lines.append(f"value     {fmt(vec)}   |{np.linalg.norm(vec):.3f}|")
        else:
            r = sim.readouts().get(item.id)
            if r is None:
                lines.append("Not simulated (both ends fixed).")
            elif item.kind in ("pin", "weld"):
                lines += [
                    f"force on {self.scene.body_name(r.on_body)}:",
                    f"  F  {fmt(r.force)} N   |F| {np.linalg.norm(r.force):.3f}",
                    f"  M  {fmt(r.torque)} N·m   |M| {np.linalg.norm(r.torque):.3f}",
                ]
                if item.kind == "pin":
                    lines.append(f"angle  {r.angle:.2f} °  (turn since the start)")
                if item.kind == "pin" and item.motor != "none":
                    lines.append(f"motor  {r.motor_torque:.3f} N·m at {r.motor_speed:.3f} rad/s")
                    if r.target is not None:
                        unit = "°" if item.motor == "angle" else "rad/s"
                        lines.append(f"target {r.target:.3f} {unit}"
                                     + ("   STALLED at max torque" if r.stalled else ""))
            else:
                lines += [f"tension  {r.tension:.3f} N", f"length   {r.length:.4f} m"]
            if r is not None and r.broken:
                lines = ["BROKEN by a rule: it no longer holds anything."]
        self.props.set_readout("\n".join(lines))

    # ------------------------------------------------------------------ files

    def _confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        answer = QMessageBox.question(
            self, "Unsaved changes", "Discard unsaved changes to this scene?",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Discard

    def _load_scene(self, scene: Scene, path: Path | None) -> None:
        self.reset_sim()
        self.scene, self.path, self.dirty, self.selected = scene, path, False, ""
        self._undo.clear()
        self._redo.clear()
        self._snapshot = scene.to_dict()
        self.recorder = None
        self.plots.update_data(None)
        self._refresh_all()
        self.viewport.reset_camera()
        self._update_title()

    def new_scene(self) -> None:
        if self._confirm_discard():
            self._load_scene(Scene(), None)

    def open_dialog(self) -> None:
        if not self._confirm_discard():
            return
        start = str(self.path.parent if self.path else EXAMPLES)
        name, _ = QFileDialog.getOpenFileName(self, "Open scene", start, "Scenes (*.json)")
        if name:
            self.dirty = False
            self.open_path(Path(name))

    def open_path(self, path: Path) -> None:
        if not self._confirm_discard():
            return
        try:
            scene = Scene.load(path)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Cannot open scene", f"{path}:\n{exc}")
            return
        # examples open as untitled copies so they are not overwritten by accident
        self._load_scene(scene, None if path.parent == EXAMPLES else path)
        self.statusBar().showMessage(f"Opened {path.name}")

    def save(self) -> bool:
        if self.path is None:
            return self.save_as()
        self.scene.save(self.path)
        self.dirty = False
        self._update_title()
        self.statusBar().showMessage(f"Saved {self.path}")
        return True

    def save_as(self) -> bool:
        name, _ = QFileDialog.getSaveFileName(self, "Save scene", "scene.json", "Scenes (*.json)")
        if not name:
            return False
        self.path = Path(name)
        return self.save()

    def export_csv(self) -> None:
        if not self.recorder or not self.recorder.rows:
            QMessageBox.information(self, "Nothing recorded", "Run the simulation first.")
            return
        name, _ = QFileDialog.getSaveFileName(self, "Export CSV", "results.csv", "CSV (*.csv)")
        if name:
            self.recorder.save_csv(name)
            self.statusBar().showMessage(f"Wrote {len(self.recorder.rows)} rows to {name}")

    def _update_title(self) -> None:
        name = self.path.name if self.path else "Untitled"
        self.setWindowTitle(f"{name}{' *' if self.dirty else ''} — Physics Sim")

    def closeEvent(self, event) -> None:
        if self._confirm_discard():
            self.viewport.plotter.close()
            event.accept()
        else:
            event.ignore()


    def show_about(self) -> None:
        from physics_sim import __version__

        box = QMessageBox(self)
        box.setWindowTitle("About Physics Sim")
        box.setIconPixmap(QIcon(str(LOGO)).pixmap(96, 96))
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(
            f"<h3>Physics Sim {__version__}</h3>"
            "<p>A 3D rigid-body sandbox for engineering-style analysis: build with boxes, "
            "cylinders and spheres, connect them with pins, welds, springs, ropes and rods, "
            "apply loads, and read the forces.</p>"
            "<p>Physics by MuJoCo · 3D view by PyVista/VTK · interface by Qt.</p>"
        )
        box.exec()


def fmt(values, digits: int = 3) -> str:
    return "(" + ", ".join(f"{v:+.{digits}f}" for v in values) + ")"


def run(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    if sys.platform == "win32":
        # its own taskbar entry and icon, instead of Python's
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PhysicsSim.App")
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("Physics Sim")
    app.setWindowIcon(QIcon(str(LOGO)))
    win = MainWindow(argv[1] if len(argv) > 1 else None)
    win.show()
    return app.exec()
