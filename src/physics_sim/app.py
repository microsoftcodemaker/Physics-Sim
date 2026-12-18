"""Main window."""

from __future__ import annotations

import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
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
    Coupling,
    Load,
    Scene,
    euler_xyz_to_matrix,
    matrix_to_euler_xyz,
)
from physics_sim.simulation import Recorder, SceneError, Simulation, has_mass_formula
from physics_sim.transport import TransportBar
from physics_sim.variables_panel import VariablesPanel
from physics_sim.viewport import Viewport

# A packaged build (PyInstaller) keeps examples/ inside its bundle folder.
EXAMPLES = (Path(getattr(sys, "_MEIPASS", "")) if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parents[2]) / "examples"
LOGO = Path(__file__).resolve().parent / "assets" / "logo.svg"
FPS = 60
# While running, each tick simulates the wall time since the last one (in the same small
# physics steps), so a heavy scene draws fewer frames but keeps to real time. One tick
# makes up at most this much: past it the computer can't keep up, and it shows "slow".
MAX_CATCH_UP = 0.1  # s
# While running, the text panels (readout, clock, variables, rules) refresh this often:
# each change makes Qt recompose the window around the 3D view, and nobody reads numbers
# changing 60 times a second. The 3D view still draws every frame.
PANEL_INTERVAL = 0.1  # s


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
        self._clock, self._owed, self._slow_until = 0.0, 0.0, 0.0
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

    def _show_arrow_scale(self, text: str) -> None:
        """What 1 m of arrow means, in the status bar. It changes while running: it keeps
        the room it has had (no jitter as digits change), taking more at once when needed,
        and gives it back when there is nothing to say."""
        label = self.arrow_label
        label.setText(text)
        need = label.sizeHint().width() if text else 0
        if need > label.minimumWidth() or not text:
            label.setMinimumWidth(need)
            self.statusBar().layout().activate()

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
        # Qt passes the action's checked flag to the slot: call these without it.
        self.import_mesh_action = self._act("Import &mesh (STL, OBJ)…",
                                            lambda: self.import_mesh(), "Ctrl+I", tip="Add a body shaped like a mesh file")
        file_menu.addAction(self.import_mesh_action)
        file_menu.addSeparator()
        file_menu.addAction(self._act("&Quit", self.close, "Ctrl+Q"))

        edit = mb.addMenu("&Edit")
        self.undo_action = self._act("&Undo", self.undo, "Ctrl+Z")
        self.redo_action = self._act("&Redo", self.redo, "Ctrl+Y")
        self.delete_action = self._act("&Delete", self.delete_selected, "Delete")
        self.rotate_action = self._act("&Rotate 15° about z", self.rotate_selected, "Shift+R")
        self.ground_action = self._act("Place on &ground", self.place_on_ground, "G")
        self.duplicate_action = self._act("D&uplicate", self.duplicate_selected, "Ctrl+D")
        self.group_action = self._act("&Group bodies…", lambda: self.group_bodies(), "Ctrl+G",
                                      tip="Join bodies into one rigid body")
        self.ungroup_action = self._act("U&ngroup", lambda: self.ungroup(self.selected),
                                        "Ctrl+Shift+G", tip="Split a group back into its parts")
        for a in (self.undo_action, self.redo_action, None, self.delete_action,
                  self.duplicate_action, self.rotate_action, self.ground_action, None,
                  self.group_action, self.ungroup_action):
            edit.addSeparator() if a is None else edit.addAction(a)

        view = mb.addMenu("&View")
        view.addAction(self._act("Reset camera", self.viewport.reset_camera, "Home"))
        self.frame_action = self._act(
            "&Centre on selection", self.viewport.frame_selected, "F",
            tip="Centre and fit the view on the selected item, or on every body (F)")
        view.addAction(self.frame_action)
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
            "slider": ("Slider: click a point on the rail body (or the ground), then the body "
                       "that slides; it slides along the axis pointing at you"),
            "ball": ("Ball joint: click the centre of the joint on one body (or the ground), "
                     "then the other body; they keep every turn"),
            "coupling": ("Coupling (gears, belt, rack and pinion): click a pin or slider, "
                         "then the joint it drives"),
            "spring": "Spring: click one end, then the other",
            "rope": "Rope (pulls only): click one end, then the other",
            "rod": "Rigid rod (fixed length): click one end, then the other",
            "force": "Point force: click a point on a body",
            "torque": "Torque: click a body",
            "impulse": "Impulse: click a point on a body",
        }
        for mode in (*ATTACHMENT_KINDS, "coupling", *LOAD_KINDS):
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
                              self.rotate_action, self.ground_action, self.duplicate_action,
                              self.group_action, self.ungroup_action,
                              self.import_mesh_action]

        QShortcut(QKeySequence("Esc"), self, self._escape)

    def _connect(self) -> None:
        vp = self.viewport
        vp.itemClicked.connect(self.select)
        vp.bodyDragged.connect(lambda _: self.props.refresh_values())
        vp.dragFinished.connect(lambda _: self._commit(structural=False))
        vp.attachmentRequested.connect(self._create_attachment)
        vp.couplingRequested.connect(self._create_coupling)
        vp.loadRequested.connect(self._create_load)
        vp.status.connect(lambda msg: self.statusBar().showMessage(msg))
        vp.arrowScale.connect(self._show_arrow_scale)
        self.tree.itemSelected.connect(self.select)
        self.props.changed.connect(self._property_changed)
        self.variables.changed.connect(self._variables_changed)
        self.variables.parameterChanged.connect(self._parameter_changed)
        self.rules.changed.connect(self._variables_changed)
        self.props.fireImpulse.connect(self.fire_impulse)
        self.props.ungroupRequested.connect(self.ungroup)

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
        # exactly the named point when the click snapped to one
        local_a = [float(v) for v in (self.viewport.local_point(a, pa) if body_a else pa)]
        local_b = [float(v) for v in (self.viewport.local_point(b, pb) if body_b else pb)]
        kw = {"body_a": a, "body_b": b, "point_a": local_a, "point_b": local_b}
        if kind in ("pin", "slider"):
            kw["axis"] = self.viewport.view_axis()
        att = self.scene.add_attachment(kind, **kw)
        self.set_mode("select")
        self._commit()
        self.select(att.id)
        self.statusBar().showMessage(
            f"Added {att.name}: {self.scene.body_name(a)} – {self.scene.body_name(b)}."
        )

    def _create_coupling(self, joint_a: str, joint_b: str) -> None:
        if joint_a == joint_b:
            self.statusBar().showMessage("Pick two different joints to couple.")
            return
        cp = self.scene.add_coupling(joint_a, joint_b)
        self.set_mode("select")
        self._commit()
        self.select(cp.id)
        a, b = self.scene.item(joint_a), self.scene.item(joint_b)
        self.statusBar().showMessage(f"Added {cp.name}: {b.name} moves {cp.ratio:g} × "
                                     f"{a.name}. Set the ratio in Properties.")

    def _create_load(self, kind, body_id, point) -> None:
        kw = {"point": [float(v) for v in self.viewport.local_point(body_id, point)]}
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
        data = asdict(b)
        data.pop("id")
        data["name"] = self.scene.unique_name(b.shape.capitalize())
        data["parts"] = [Body(**part) for part in data["parts"]]
        copy = Body(**data)
        copy.position = [b.position[0] + 0.4, b.position[1], b.position[2]]
        self.scene.bodies.append(copy)
        self._commit()
        self.select(copy.id)

    def import_mesh(self, path: str | None = None, **options) -> None:
        """Add a body from an STL or OBJ file: pick the file, then units, scale, density
        and whether to split a concave shape into convex pieces."""
        from physics_sim import mesh as meshes

        if self.sim is not None:
            return
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Import mesh", "",
                                                  "Meshes (*.stl *.obj);;All files (*)")
            if not path:
                return
        try:
            raw, faces = meshes.read_mesh(path)
        except meshes.MeshError as exc:
            QMessageBox.warning(self, "Import mesh", str(exc))
            return
        if not options:
            options = self._mesh_options(raw, faces)
            if options is None:
                return
        try:
            body = meshes.mesh_body(path, **options)
        except (meshes.MeshError, ValueError) as exc:
            QMessageBox.warning(self, "Import mesh", str(exc))
            return
        body.name = self.scene.unique_name(body.name.replace(" ", "_") or "Mesh")
        self.scene.bodies.append(body)
        self._commit()
        self.select(body.id)
        closed = meshes.is_closed(np.asarray(body.mesh_faces))
        what = meshes.describe(np.asarray(body.mesh_vertices), np.asarray(body.mesh_faces))
        self.statusBar().showMessage(
            f"Imported {body.name}: {what}, "
            f"{body.mass:.4g} kg."
            + ("" if closed else " The surface isn't closed, so its mass and inertia are "
                                 "those of its convex hull."))

    def _mesh_options(self, raw, faces) -> dict | None:
        from physics_sim import mesh as meshes

        dialog = QDialog(self)
        dialog.setWindowTitle("Import mesh")
        form = QFormLayout(dialog)
        size = float(np.ptp(raw, axis=0).max())
        units = QComboBox()
        units.addItems(list(meshes.UNITS))
        units.setCurrentText(meshes.nearest_unit(size))
        units.setToolTip("The file's length unit (it has none of its own): CAD files are "
                         "often in mm")
        scale = QDoubleSpinBox()
        scale.setRange(1e-4, 1e4)
        scale.setDecimals(4)
        scale.setValue(1.0)
        density = QDoubleSpinBox()
        density.setRange(1.0, 30000.0)
        density.setDecimals(0)
        density.setSingleStep(100)
        density.setValue(1000.0)
        density.setSuffix(" kg/m³")
        density.setToolTip("Water 1000, ABS plastic 1050, aluminium 2700, steel 7850")
        split = QCheckBox("Split into convex pieces (CoACD)")
        split.setEnabled(meshes.can_decompose())
        split.setToolTip("Collisions use each piece's convex hull: split a concave shape (a cup, "
                         "a U-channel) so things can sit inside it."
                         + ("" if meshes.can_decompose() else
                            " Not installed: pip install coacd"))
        preview = QLabel()
        preview.setWordWrap(True)
        try:
            unit_volume = meshes.solid_properties(raw, faces)[0]
        except meshes.MeshError:
            unit_volume = float(np.prod(np.ptp(raw, axis=0)))

        def update():
            k = meshes.UNITS[units.currentText()] * scale.value()
            volume = unit_volume * k**3
            dims = " × ".join(f"{x:.3g}" for x in np.ptp(raw * k, axis=0))
            preview.setText(f"{dims} m, {volume * density.value():.4g} kg")

        form.addRow("Units", units)
        form.addRow("Scale", scale)
        form.addRow("Density", density)
        form.addRow(split)
        form.addRow("Becomes", preview)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        for w in (units,):
            w.currentTextChanged.connect(update)
        for w in (scale, density):
            w.valueChanged.connect(update)
        update()
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return {"units": units.currentText(), "scale": scale.value(),
                "density": density.value(), "split": split.isChecked()}

    def group_bodies(self, ids: list[str] | None = None) -> None:
        """Join bodies into one rigid body: those given, or those picked in a dialog."""
        if self.sim is not None:
            return
        if ids is None:
            ids = self._pick_bodies()
            if ids is None:
                return
        group, note = self.scene.group(ids)
        if group is None:
            self.statusBar().showMessage(note)
            return
        self._commit()
        self.select(group.id)
        self.statusBar().showMessage(
            f"Grouped {', '.join(p.name for p in group.parts)} into {group.name}.{note} "
            "Formulas that read a part by name now need the group's name.")

    def _pick_bodies(self) -> list[str] | None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Group bodies")
        lay = QVBoxLayout(dialog)
        lay.addWidget(QLabel("Tick the bodies to join into one rigid body:"))
        listing = QListWidget()
        for b in self.scene.bodies:
            if b.driven or b.is_group:
                continue
            item = QListWidgetItem(f"{b.name}  ({b.shape}{', fixed' if b.fixed else ''})")
            item.setData(Qt.ItemDataRole.UserRole, b.id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if b.id == self.selected
                               else Qt.CheckState.Unchecked)
            listing.addItem(item)
        lay.addWidget(listing)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        lay.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return [listing.item(i).data(Qt.ItemDataRole.UserRole) for i in range(listing.count())
                if listing.item(i).checkState() == Qt.CheckState.Checked]

    def ungroup(self, group_id: str) -> None:
        g = self.scene.item(group_id)
        if self.sim is not None or not isinstance(g, Body) or not g.is_group:
            self.statusBar().showMessage("Select a group to ungroup it.")
            return
        parts = self.scene.ungroup(group_id)
        self._commit()
        self.select(parts[0].id)
        self.statusBar().showMessage(f"Split {g.name} into {', '.join(p.name for p in parts)}.")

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
        self.plots.set_channels(self.recorder.names, self.recorder.units,
                                self.sim.channel_groups())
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
        self._clock, self._owed, self._slow_until = time.perf_counter(), 0.0, 0.0
        self._panels_at = 0.0
        self.run_action.setText("Pause" if running else "Run")
        self.run_action.setIcon(tool_icon("pause" if running else "play"))
        self.transport.set_running(running)
        self.viewport.set_running(running)
        if self.sim is None:
            self.transport.show_state("editing", 0.0)
        else:
            self.transport.show_state("running" if running else "paused", self.sim.time,
                                      slow and running)

    def toggle_run(self) -> None:
        if self.running:
            self._set_running(False)
            self._refresh_panels()  # they may be up to PANEL_INTERVAL behind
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
            self._advance(realtime=True)

    def _advance(self, realtime: bool = False) -> None:
        """Simulate one frame and show it. Running (realtime): as much simulated time as
        wall time has passed since the last frame, at the chosen speed. Otherwise (Step,
        scripts): exactly one 60th of a second."""
        sim = self.sim
        dt = sim.model.opt.timestep
        speed = self.transport.speed_value()
        slow = False
        if realtime:
            now = time.perf_counter()
            wall = now - self._clock
            self._clock = now
            if wall > MAX_CATCH_UP:
                self._slow_until = now + 0.5  # keep the note up long enough to read
            slow = now < self._slow_until
            self._owed += min(wall, MAX_CATCH_UP) * speed
            steps = int(self._owed / dt + 1e-9)
            if steps == 0:
                return  # ticked early: nothing to simulate yet
            self._owed -= steps * dt
        else:
            steps = max(1, round(speed / FPS / dt))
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
        now = time.perf_counter()
        if (not realtime or not self.running or sim.pause_requested
                or now - self._panels_at >= PANEL_INTERVAL):
            self._panels_at = now
            self._refresh_panels(slow)
        if len(sim.events) != self._events_shown:
            self._events_shown = len(sim.events)
            self.plots.set_events(sim.events)
            self.plots.update_data(self.recorder)
        if sim.pause_requested:  # a rule's Pause action
            sim.pause_requested = False
            self._set_running(False)
            t, name, _ = next(e for e in reversed(sim.events) if "paused" in e[2])
            self.statusBar().showMessage(f"Paused by {name} at t = {t:.3f} s")

    def _refresh_panels(self, slow: bool = False) -> None:
        """Bring the plots, readout, clock, variables and rules up to the simulation."""
        sim = self.sim
        self.plots.update_data(self.recorder)
        self._update_readout()
        self.transport.show_state("running" if self.running else "paused", sim.time,
                                  slow and self.running)
        self.props.set_time(sim.time)
        self.variables.show_values(sim.variables())
        self.rules.show_state(sim)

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
            if has_mass_formula(item):
                lines.append(f"mass  {sim.mass(item.id):.4g} kg   (follows its formula)")
            if item.driven and not item.fixed:
                df, dm = sim.drive_force(item.id)
                lines += [f"path F  {fmt(df)} N   |F| {np.linalg.norm(df):.3f}",
                          f"path M  {fmt(dm)} N·m   |M| {np.linalg.norm(dm):.3f}"]
            force, cd, area = sim.air_drag(item.id)
            if self.scene.settings.air_density > 0:
                lines.append(f"air drag  {force:.3f} N   (Cd {cd:.2f}, A {area:.4g} m²)")
        elif isinstance(item, Coupling):
            load_a, load_b = sim.coupling_loads(item.id)
            for side, jid, load in (("A", item.joint_a, load_a), ("B", item.joint_b, load_b)):
                j = self.scene.item(jid)
                unit = "N" if j.kind == "slider" else "N·m"
                lines.append(f"on {side} ({j.name})  {load:+.3f} {unit}")
            if item.id in sim.broken:
                lines = ["BROKEN by a rule: the joints move on their own."]
        elif isinstance(item, Load):
            arrows = {lid: vec for lid, _, vec in sim.load_arrows()}
            vec = arrows.get(item.id, np.zeros(3))
            lines.append(f"value     {fmt(vec)}   |{np.linalg.norm(vec):.3f}|")
        else:
            r = sim.readouts().get(item.id)
            if r is None:
                lines.append("Not simulated (both ends fixed).")
            elif item.kind == "ball":
                lines += [
                    f"force on {self.scene.body_name(r.on_body)}:",
                    f"  F  {fmt(r.force)} N   |F| {np.linalg.norm(r.force):.3f}",
                    "  (a ball joint carries no moment)",
                ]
            elif item.kind in ("pin", "weld", "slider"):
                lines += [
                    f"force on {self.scene.body_name(r.on_body)}:",
                    f"  F  {fmt(r.force)} N   |F| {np.linalg.norm(r.force):.3f}",
                    f"  M  {fmt(r.torque)} N·m   |M| {np.linalg.norm(r.torque):.3f}",
                ]
                if item.kind == "pin":
                    lines.append(f"angle  {r.angle:.2f} °  (turn since the start)")
                if item.sprung():
                    unit = "N" if item.kind == "slider" else "N·m"
                    lines.append(f"spring {sim.joint_spring(item.id):+.3f} {unit}"
                                 "  (joint spring and damper)")
                if item.limited():
                    unit = "N" if item.kind == "slider" else "N·m"
                    lines.append(f"stop   {r.limit_force:+.3f} {unit}"
                                 + ("   AT AN END STOP" if r.at_limit else "   (clear)"))
                if item.kind == "slider":
                    lines.append(f"position {r.position:.4f} m  (travel since the start)")
                    if item.motor != "none":
                        lines.append(f"motor  {r.motor_torque:.3f} N at {r.motor_speed:.3f} m/s")
                        if r.target is not None:
                            unit = "m" if item.motor == "position" else "m/s"
                            lines.append(f"target {r.target:.4f} {unit}"
                                         + ("   STALLED at max force" if r.stalled else ""))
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
    _log_mujoco_warnings()
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("Physics Sim")
    app.setWindowIcon(QIcon(str(LOGO)))
    win = MainWindow(argv[1] if len(argv) > 1 else None)
    win.show()
    smoke = os.environ.get("PHYSICS_SIM_SMOKE_TEST")
    if smoke:
        QTimer.singleShot(1500, lambda: _smoke_test(win, Path(smoke)))
    return app.exec()


def user_data_dir() -> Path:
    """Where the app keeps its own files: the user's local app data (an installed copy
    can't write next to its exe)."""
    return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "Physics Sim"


def _log_mujoco_warnings() -> None:
    """MuJoCo writes warnings to MUJOCO_LOG.TXT in the current folder, which for an
    installed copy is its read-only program folder: append them to a log in the user's
    app data instead. (An unstable run is also reported in the window.)"""
    path = user_data_dir() / "mujoco_log.txt"

    def warn(message: str) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}\n")
        except OSError:
            pass

    mujoco.set_mju_user_warning(warn)


def _smoke_test(win: MainWindow, report: Path) -> None:
    """Packaging check (scripts/build_exe.py): run the scene for a moment, save a
    screenshot next to ``report``, write one line saying how it went, and quit."""

    def finish(line: str) -> None:
        report.write_text(line, encoding="utf-8")
        win.dirty = False
        QApplication.instance().quit()

    def shoot() -> None:
        try:
            win.grab().save(str(report.with_suffix(".png")))
            t = win.sim.time if win.sim is not None else 0.0
            examples = len(list(EXAMPLES.glob("*.json")))
            finish(f"ok t={t:.3f} bodies={len(win.scene.bodies)} "
                   f"variables={len(win.scene.variables)} examples={examples}")
        except Exception as exc:  # noqa: BLE001 - reported to the build script
            finish(f"error {exc!r}")

    try:
        win.toggle_run()
        for _ in range(30):
            win._advance()
        if win.running:
            win.toggle_run()
    except Exception as exc:  # noqa: BLE001 - reported to the build script
        finish(f"error {exc!r}")
        return
    QTimer.singleShot(800, shoot)  # let the panels lay themselves out before the picture
