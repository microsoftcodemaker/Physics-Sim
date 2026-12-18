"""Drive the real window with mouse events and check what each tool does.

Covers: clicks still work after a double-click; time-varying loads (shapes menu,
CSV import into a table, the preview and its time marker); the simulation bar; every attachment and load kind can be
placed one after another (after a force too) and the result simulates; the flashing
targets match what each tool can go on; the move, rotate and scale handles change the
selected body as expected.

Run: python scripts/check_interaction.py [screenshot-folder]
Exits 1 on any failure.
"""

import math
import sys
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QDockWidget, QLabel, QMessageBox

from physics_sim.app import MainWindow
from physics_sim.gizmo import SIZE_PX

ROOT = Path(__file__).resolve().parents[1]

failures: list[str] = []
QMessageBox.warning = staticmethod(lambda *a, **k: failures.append(f"dialog: {a[1:]}"))
app = QApplication([])
win = MainWindow()
win.show()
vp = win.viewport
shots = Path(sys.argv[1]) if len(sys.argv) > 1 else None


def check(ok: bool, what: str) -> None:
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


def qt_point(display_xy) -> QPoint:
    """VTK display pixels (y up, device pixels) to the widget's Qt coordinates."""
    w = vp.plotter.interactor
    dpr = w.devicePixelRatioF()
    h = vp.plotter.ren_win.GetSize()[1]
    return QPoint(round(display_xy[0] / dpr), round((h - display_xy[1]) / dpr))


def display(world) -> np.ndarray:
    return vp.to_display([world])[0]


def click(display_xy, wait=True) -> None:
    w = vp.plotter.interactor
    if wait:  # far enough apart not to count as a double-click
        QTest.qWait(QApplication.doubleClickInterval() + 50)
    pt = qt_point(display_xy)
    QTest.mouseMove(w, pt)
    QTest.mousePress(w, Qt.MouseButton.LeftButton, pos=pt)
    QTest.mouseRelease(w, Qt.MouseButton.LeftButton, pos=pt)
    app.processEvents()


def drag(start, end, steps=12, button=Qt.MouseButton.LeftButton) -> None:
    w = vp.plotter.interactor
    QTest.qWait(QApplication.doubleClickInterval() + 50)
    a, b = qt_point(start), qt_point(end)
    QTest.mouseMove(w, a)
    app.processEvents()
    QTest.mousePress(w, button, pos=a)
    for i in range(1, steps + 1):
        p = a + (b - a) * (i / steps)
        QTest.mouseMove(w, p)
        app.processEvents()
    QTest.mouseRelease(w, button, pos=b)
    app.processEvents()


def hover(display_xy) -> None:
    """Move the mouse with no button held (QTest only delivers moves while a button is down)."""
    w = vp.plotter.interactor
    pt = QPointF(qt_point(display_xy))
    event = QMouseEvent(QEvent.Type.MouseMove, pt, w.mapToGlobal(pt), Qt.MouseButton.NoButton,
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(w, event)
    app.processEvents()


def side(body) -> list[float]:
    """A point on the face of body that looks at the default camera (-y side)."""
    r = body.size[1] / 2 if body.shape == "box" else body.size[0]
    return [body.position[0], body.position[1] - r, body.position[2]]


def kinds() -> tuple[list, list]:
    s = win.scene
    return ([(a.kind, s.body_name(a.body_a), s.body_name(a.body_b)) for a in s.attachments],
            [(ld.kind, s.body_name(ld.body)) for ld in s.loads])


def shot(name: str) -> None:
    if shots:
        QTest.qWait(150)  # let panels finish laying out after the last change
        win.grab().save(str(shots / f"interaction_{name}.png"))


def placement() -> None:
    win.add_body("box")
    win.add_body("sphere")
    wall = win.scene.add_body("box", position=[-0.6, 0, 0.5], fixed=True)
    a, b = win.scene.bodies[:2]
    a.position, b.position = [0, 0, 1.0], [0.6, 0, 1.0]
    win._commit()
    vp.reset_camera()
    app.processEvents()

    # a double-click on the view once dropped the app's mouse handling for good
    p = display(side(a))
    click(p)
    click(p, wait=False)
    check(vp.plotter.iren.interactor.GetInteractorStyle() is vp._style,
          "a double-click keeps the app's own mouse handling")

    win.set_mode("force")
    check(set(vp._targets) == {a.id, b.id},
          "force: the two moving bodies flash, not the fixed wall or the ground")
    check(vp._pulse.isActive(), "force: the targets pulse")
    hover(display([2.0, 2.0, 0.0]))  # move away first: the mouse is already over Box1
    hover(display(side(a)))
    check(vp._hover_marker.visibility and vp._hover_target[0] == a.id,
          "force: hovering a body marks the point and lights it up")
    hover(display([2.0, 2.0, 0.0]))
    check(not vp._hover_marker.visibility, "force: hovering the ground shows no marker")
    shot("force_targets")
    click(display(side(wall)))
    check(not win.scene.loads, "a load on a fixed body is refused with a message")
    click(display(side(a)))
    check(kinds()[1] == [("force", "Box1")], "force placed on Box1")
    check(not vp._targets and not vp._pulse.isActive(), "targets clear after placing")

    win.set_mode("pin")
    check(set(vp._targets) == {a.id, b.id, wall.id, None},
          "pin: every body and the ground flash")
    click(display(side(a)))
    check(set(vp._targets) == {b.id, wall.id, None}, "pin: after the first click, the first "
          "body stops flashing")
    shot("pin_second_click")
    click(display([0.0, 0.0, 0.0]))
    for kind in ("spring", "rope", "rod"):
        win.set_mode(kind)
        click(display(side(a)))
        click(display(side(b)))
    win.set_mode("weld")
    click(display([0.6, 0.0, 0.0]))
    check(set(vp._targets) == {a.id, b.id, wall.id}, "weld from the ground: the ground stops "
          "flashing (one end must be on a body)")
    click(display(side(b)))
    win.set_mode("torque")
    click(display(side(b)))
    win.set_mode("impulse")
    click(display(side(b)))
    want = ([("pin", "Box1", "Ground"), ("spring", "Box1", "Sphere1"),
             ("rope", "Box1", "Sphere1"), ("rod", "Box1", "Sphere1"),
             ("weld", "Ground", "Sphere1")],
            [("force", "Box1"), ("torque", "Sphere1"), ("impulse", "Sphere1")])
    check(kinds() == want, f"every kind placed after the force: {kinds()}")

    win.toggle_run()
    for _ in range(120):
        win._advance()
    check(win.sim is not None and bool(np.all(np.isfinite(win.sim.data.qpos))),
          "the mixed scene runs for 2 s")
    win.reset_sim()


def gizmos() -> None:
    win.dirty = False
    win.new_scene()
    win.add_body("box")
    b = win.scene.bodies[0]
    b.position = [0.0, 0.0, 0.5]
    win._commit()
    vp.reset_camera()
    app.processEvents()
    win.select(b.id)
    px = SIZE_PX * vp.plotter.interactor.devicePixelRatioF()

    win.set_mode("move")
    check(vp.gizmo.tool == "move" and len(vp.gizmo.handles) == 6,
          "move: three arrows and three squares on the selected box")
    vp.plotter.render()
    shot("move")
    c = np.asarray(b.position)
    hover(display(c + [0.95 * vp.gizmo.scale, 0, 0]))
    check(vp.gizmo.hover is not None and vp.gizmo.hover.i == 0,
          "move: hovering the x arrow lights it up")
    tip, along = display(c + [0.95 * vp.gizmo.scale, 0, 0]), display(c + [0.95 * vp.gizmo.scale + 0.3, 0, 0])
    drag(tip, along)
    check(np.allclose(b.position, [0.3, 0.0, 0.5], atol=1e-9), f"move along x by 0.3 m: {b.position}")
    tip = display(c + [0.3, 0, 0.95 * vp.gizmo.scale])
    drag(tip, display(c + [0.3, 0, 0.95 * vp.gizmo.scale + 0.2]))
    check(np.allclose(b.position, [0.3, 0.0, 0.7], atol=1e-9), f"move up z by 0.2 m: {b.position}")
    win.undo()
    b = win.scene.bodies[0]
    check(np.allclose(b.position, [0.3, 0.0, 0.5]), "undo takes back the last move")
    win.select(b.id)

    win.set_mode("rotate")
    vp.plotter.render()
    check(vp.gizmo.tool == "rotate" and len(vp.gizmo.handles) == 4,
          "rotate: three rings and the view ring")
    shot("rotate")
    # grab the z ring halfway between +x and -y (clear of the other rings), pull it
    # along the ring by 30°
    c = np.asarray(b.position)
    g = c + vp.gizmo.scale * np.array([math.cos(-math.pi / 4), math.sin(-math.pi / 4), 0])
    tangent = np.cross([0, 0, 1.0], g - c)
    step = display(g + 0.01 * tangent) - display(g)
    step /= np.linalg.norm(step)
    drag(display(g), display(g) + step * px * math.radians(30) * 1.05)
    check(np.allclose(b.rotation, [0, 0, 30], atol=1e-6),
          f"rotate about z snaps to 30°: {b.rotation}")

    win.set_mode("scale")
    vp.plotter.render()
    check(vp.gizmo.tool == "scale" and len(vp.gizmo.handles) == 4,
          "scale: three cubes and the centre")
    shot("scale")
    c, frame, s = np.asarray(b.position), b.matrix(), vp.gizmo.scale
    tip = display(c + 0.9 * s * frame[:, 0])
    drag(tip, display(c + 1.8 * s * frame[:, 0]))
    check(np.allclose(b.size, [0.4, 0.2, 0.2], atol=1e-9),
          f"scale x doubles the length: {b.size}")
    check(abs(b.position[2] - b.half_height()) < 1e-9 or b.position[2] == 0.5,
          "scaling keeps the body where it was")
    centre = display(c)
    drag(centre, centre + [px * 0.5, 0])
    check(np.allclose(b.size, [0.6, 0.3, 0.3], atol=1e-9), f"uniform scale ×1.5: {b.size}")

    win.set_mode("select")
    check(not vp.gizmo.handles, "select tool hides the handles")


def time_loads() -> None:
    from PySide6.QtWidgets import QComboBox, QDockWidget, QPushButton, QToolButton

    from physics_sim import panels
    from physics_sim.app import EXAMPLES

    win.dirty = False
    win.new_scene()
    win.add_body("box")
    b = win.scene.bodies[0]
    b.position = [0.0, 0.0, 0.5]
    win._commit()
    vp.reset_camera()
    app.processEvents()
    win.set_mode("force")
    click(display(side(b)))
    ld = win.scene.loads[0]
    check(win.selected == ld.id and win.props._after_edit is not None,
          "a new force shows its preview plot")

    shapes = next(w for w in win.props.findChildren(QToolButton) if w.text() == "Shapes")
    ramp = next(a for a in shapes.menu().actions() if a.text().startswith("Ramp"))
    ramp.trigger()
    app.processEvents()
    check(ld.magnitude == "10*ramp(t, 0, 2)", f"Shapes menu fills in a ramp: {ld.magnitude}")

    source = next(w for w in win.props.findChildren(QComboBox)
                  if [w.itemText(i) for i in range(w.count())] == ["expression", "table"])
    source.setCurrentText("table")
    QTest.qWait(50)
    check(ld.source == "table", "switching the load to a table")

    csv_path = EXAMPLES / "data" / "push_profile.csv"

    def fake_exec(dlg):
        # what a user does in the dialog: import the CSV, pick ms time and force columns
        dlg.import_file(str(csv_path), choose=lambda names: (
            names.index("time_ms"), [names.index("force_N")], 1e-3))
        return panels.TableDialog.DialogCode.Accepted

    real_exec = panels.TableDialog.exec
    panels.TableDialog.exec = fake_exec
    try:
        button = next(w for w in win.props.findChildren(QPushButton)
                      if w.text().startswith("Edit table"))
        button.click()
        QTest.qWait(50)
    finally:
        panels.TableDialog.exec = real_exec
    check(len(ld.table) == 201 and ld.table[10] == [0.2, 44.0]
          and ld.table_name == "push_profile.csv",
          f"CSV import: {len(ld.table)} rows, row 11 = {ld.table[10] if ld.table else None}")
    shot("table_load")

    bar = win.transport
    check(bar.state.text() == "Editing" and bar.isVisible(), "simulation bar shows Editing")
    view_bottom = vp.mapTo(win, vp.rect().bottomLeft()).y()
    bar_top = bar.mapTo(win, bar.rect().topLeft()).y()
    plots = win.findChild(QDockWidget, "Plots")
    plots_top = plots.mapTo(win, plots.rect().topLeft()).y()
    check(view_bottom < bar_top < plots_top, "the bar sits between the 3D view and the plots")
    win.toggle_run()
    for _ in range(60):
        win._advance()
    # the app's own frame timer may add frames too, so compare with the simulation's clock
    t = win.sim.time
    check(bar.state.text() == "Running" and bar.clock.text() == f"t = {t:.3f} s" and t >= 1.0,
          f"while running: {bar.state.text()}, {bar.clock.text()}")
    check(win.props._time_line is not None and win.props._time_line.isVisible()
          and abs(win.props._time_line.value() - t) < 1e-9,
          "the preview marks the simulation time")
    plots = win.plots
    items = plots.channel_items()
    for label in ("Box1 x [m]", "Box1 vx [m/s]", "Box1 rz [°]"):
        check(label in items, f"plot list shows units: {label}")
    plot_tree(plots, items)
    items = plots.channel_items()  # plot_tree rebuilt the list
    items["Box1 x [m]"].setCheckState(0, Qt.CheckState.Checked)
    check(plots.plot.getAxis("left").labelText == "m", "one unit: the y axis says m")
    items["Box1 vx [m/s]"].setCheckState(0, Qt.CheckState.Checked)
    check("mixed" in plots.plot.getAxis("left").labelText, "two units: the y axis points "
          "to the legend")
    top = items["Box1 x [m]"].parent().parent()
    check(top.text(0) == "Box1  (2 plotted)", f"a closed drop-down counts its plots: {top.text(0)}")
    items["Box1 x [m]"].setCheckState(0, Qt.CheckState.Unchecked)
    win._advance()
    check(plots.plot.getAxis("left").labelText == "m/s", "back to one unit: m/s")
    check(bar.run_button.text() == "Pause" and not bar.run_button.icon().isNull(),
          "the run button reads Pause with a drawn icon")
    pos, _ = win.sim.body_pose(b.id)
    check(pos[0] > 0.01, f"the table force pushed the box along x: {pos[0]:.3f} m")
    shot("running")
    win.toggle_run()
    check(bar.state.text() == "Paused", "pause shows Paused")
    plots.close()
    app.processEvents()
    check(bar.isVisible(), "the bar stays when the Plots panel is closed")
    plots.show()
    app.processEvents()
    win.size_bottom_docks()
    win.reset_sim()
    check(bar.state.text() == "Editing" and bar.clock.text() == "t = 0.000 s",
          "reset goes back to Editing at t = 0")


def plot_tree(plots, items) -> None:
    """The plot channels sit in drop-downs: body, then Position, Rotation, Velocity…"""
    tree = plots.tree
    tops = [tree.topLevelItem(i) for i in range(tree.topLevelItemCount())]
    box = next((t for t in tops if t.text(0) == "Box1"), None)
    check(box is not None and not box.isExpanded(), "each body is a closed drop-down")
    sections = [box.child(i).text(0) for i in range(box.childCount())] if box else []
    check(sections[:5] == ["Position", "Rotation", "Velocity", "Angular velocity", "Forces"],
          f"a body's channels are split into sections: {sections}")
    x = items["Box1 x [m]"]
    check(x.text(0) == "x [m]" and x.parent().text(0) == "Position",
          "a channel shows its short name under its section")
    plots.filter.setText("rotation")
    shown = [label for label, it in items.items() if not it.isHidden()]
    check(shown == ["Box1 rx [°]", "Box1 ry [°]", "Box1 rz [°]"] and box.isExpanded()
          and x.parent().isHidden(), f"filtering by a section opens it: {shown}")
    shot("plot_tree")
    plots.filter.setText("")
    check(not box.isExpanded() and not x.isHidden(), "clearing the filter closes it again")
    box.setExpanded(True)
    plots.set_channels(win.recorder.names, win.recorder.units, win.sim.channel_groups())
    box = plots.channel_items()["Box1 x [m]"].parent().parent()
    check(box.isExpanded(), "an opened drop-down stays open when the list is rebuilt")
    box.setExpanded(False)


def variables() -> None:
    """The Variables panel drives a servo and a winch live; conflicting modes are greyed."""
    win.dirty = False
    win.open_path(ROOT / "examples" / "four_bar.json")
    rocker = next(a for a in win.scene.attachments if a.name == "Rocker pivot")
    win.select(rocker.id)
    app.processEvents()
    combo = next(w for w in win.props.findChildren(QComboBox) if w.findText("angle") >= 0)
    model = combo.model()
    check(not model.item(combo.findText("angle")).isEnabled()
          and not model.item(combo.findText("speed")).isEnabled()
          and model.item(combo.findText("torque")).isEnabled(),
          "four-bar: speed and angle are greyed on a second pivot, torque is not")
    check("driven by Drive motor" in combo.toolTip(), "the greyed modes say why")

    win.dirty = False
    win.open_path(ROOT / "examples" / "controlled_crane.json")
    panel = win.variables
    dock = win.findChild(QDockWidget, "Variables")
    check(dock.isVisible(), "the Variables panel is open")
    check(set(panel._param_widgets) == {"slew", "hoist"}, "both parameters have sliders")
    arm = next(b for b in win.scene.bodies if b.name == "Arm")
    win.select(arm.id)
    app.processEvents()
    check(any("driven by slew motor" in w.text().lower()
              for w in win.props.findChildren(QLabel)),
          "the arm's Can move line names the motor driving it")
    win.toggle_run()
    for _ in range(180):
        win._advance()
    slew = next(a for a in win.scene.attachments if a.name == "Slew motor")
    check(abs(win.sim.readouts()[slew.id].angle - 90) < 6, "the servo goes to slew = 90°")
    spin, slider = panel._param_widgets["slew"]
    check(spin.isEnabled() and slider.isEnabled(), "sliders work while running")
    check(not panel.add_param.isEnabled(), "adding variables waits for Reset")
    slider.setValue(round((0 - (-180)) / 360 * 1000))  # drag to 0°
    for _ in range(240):
        win._advance()
    # the hanging load swings and tugs the arm a few degrees either way: real crane sway
    check(abs(win.sim.readouts()[slew.id].angle) < 6, "dragging the slider turns it back to 0°")
    check(panel._now["slew_error"].text() not in ("", "–"), "formula values show live")
    names = win.plots.channel_items()
    check("slew_error [°]" in names and "Slew motor angle [°]" in names,
          "variables and pin angles can be plotted")
    shot("variables_running")
    win.reset_sim()
    check(panel.add_param.isEnabled(), "Reset makes variables editable again")
    check(win.scene.variables[0].value == 0.0, "the slider's last value is kept")


def rules() -> None:
    """A rule breaks a rope at its rated load, pauses, logs it and marks the plot."""
    win.dirty = False
    win.open_path(ROOT / "examples" / "rope_load_test.json")
    win.control.setCurrentIndex(1)
    app.processEvents()
    check(len(win.rules._status) == 1, "the Rules tab shows the example's rule")
    cards = win.rules.findChildren(QLabel)
    check(not any(c.text().startswith("Add an action") for c in cards),
          "the example's rule has no problems")
    win.toggle_run()
    for _ in range(400):
        if not win.running:
            break
        win._advance()
    rope = next(a for a in win.scene.attachments if a.name == "Test rope")
    check(not win.running and abs(win.sim.time - 2.525) < 0.02,
          f"the rule paused the run when the rope failed: t = {win.sim.time:.3f} s")
    check(win.sim.readouts()[rope.id].broken
          and not win.viewport._att_actors[rope.id][0].visibility,
          "the broken rope is gone from the view")
    check(win.rules.log.count() == 1 and "broke Test rope" in win.rules.log.item(0).text(),
          "the event is logged")
    check(len(win.plots._event_lines) == 1, "the event is marked on the plots")
    check(win.rules._status[win.scene.rules[0].id].text().startswith("fired 1×"),
          "the rule shows it fired")
    check("Paused by Rope fails" in win.statusBar().currentMessage(), "the status bar says why")
    shot("rule_fired")
    win.reset_sim()
    check(win.viewport._att_actors[rope.id][0].visibility and win.rules.add_rule.isEnabled(),
          "Reset brings the rope back and makes rules editable")


def paths() -> None:
    """A driven table shakes; the tower topples and a rule pauses; the path force is plotted."""
    from PySide6.QtWidgets import QCheckBox

    win.dirty = False
    win.open_path(ROOT / "examples" / "shake_table.json")
    table = next(b for b in win.scene.bodies if b.name == "Table")
    win.select(table.id)
    app.processEvents()
    follow = next(c for c in win.props.findChildren(QCheckBox) if c.text() == "Follow a path")
    check(follow.isChecked(), "the table is set to follow a path")
    check(any(w.text().startswith("Driven by Table's path")
              for w in win.props.findChildren(QLabel)), "Can move says the path drives it")
    win.toggle_run()
    for _ in range(400):
        if not win.running:
            break
        win._advance()
    check(not win.running and 1.5 < win.sim.time < 4, f"the tower toppled and the rule paused "
          f"the run at t = {win.sim.time:.2f} s")
    check("path F" in win.props.readout.text(), "the readout gives the force the path needs")
    names = list(win.plots.channel_items())
    check("Table drive |F| [N]" in names, "the path force can be plotted")
    shot("shake_table")
    win.reset_sim()


def view_controls() -> None:
    """Right-drag pans (the scene follows the cursor), even after a double-click; a right
    click alone does nothing; the wheel still zooms."""
    from PySide6.QtGui import QWheelEvent

    win.dirty = False
    win.new_scene()
    win.add_body("box")
    win._commit()
    vp.reset_camera()
    app.processEvents()
    cam = vp.plotter.camera
    w = vp.plotter.interactor
    # a double-click on empty space makes PyVista re-apply its stored style
    QTest.qWait(QApplication.doubleClickInterval() + 50)
    size = vp.plotter.ren_win.GetSize()
    empty = qt_point((size[0] - 40, size[1] - 40))  # top right: clear of the corner axes
    # what Qt sends for a real double-click (QTest.mouseDClick adds an extra press)
    for kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
                 QEvent.Type.MouseButtonDblClick, QEvent.Type.MouseButtonRelease):
        held = (Qt.MouseButton.NoButton if kind == QEvent.Type.MouseButtonRelease
                else Qt.MouseButton.LeftButton)
        QApplication.sendEvent(w, QMouseEvent(kind, QPointF(empty), w.mapToGlobal(QPointF(empty)),
                                              Qt.MouseButton.LeftButton, held,
                                              Qt.KeyboardModifier.NoModifier))
        app.processEvents()
    check(vp.plotter.iren.interactor.GetInteractorStyle() is vp._style
          and vp._style.GetState() == 0,
          "after a double-click the view still uses our mouse mapping")

    focal0, pos0 = np.array(cam.focal_point), np.array(cam.position)
    dist0 = np.linalg.norm(pos0 - focal0)
    vp.plotter.render()
    probe = focal0.copy()  # the scene point at the centre of the view
    start = display(probe)
    end = start + np.array([120.0, -60.0])
    drag(start, end, button=Qt.MouseButton.RightButton)
    focal1, pos1 = np.array(cam.focal_point), np.array(cam.position)
    moved = focal1 - focal0
    view_dir = (focal0 - pos0) / dist0
    check(np.linalg.norm(moved) > 1e-3 and abs(moved @ view_dir) < 1e-6 * max(1, dist0),
          f"right-drag moves the focal point sideways ({np.linalg.norm(moved):.3f} m)")
    check(abs(np.linalg.norm(pos1 - focal1) - dist0) < 1e-9 * max(1, dist0)
          and np.allclose(pos1 - pos0, moved, atol=1e-9),
          "right-drag keeps the camera's distance and direction: a pan, not a zoom")
    follow = display(probe) - end
    check(np.linalg.norm(follow) < 3, f"the scene follows the cursor (off by {follow} px)")

    focal1, pos1 = np.array(cam.focal_point), np.array(cam.position)
    pt = qt_point(start)
    selected = win.selected
    QTest.qWait(QApplication.doubleClickInterval() + 50)
    QTest.mouseClick(w, Qt.MouseButton.RightButton, pos=pt)
    app.processEvents()
    check(np.allclose(cam.focal_point, focal1) and np.allclose(cam.position, pos1)
          and win.selected == selected and vp._style.GetState() == 0,
          "a right click without movement changes nothing")

    before = np.linalg.norm(np.array(cam.position) - np.array(cam.focal_point))
    ptf = QPointF(pt)
    wheel = QWheelEvent(ptf, w.mapToGlobal(ptf), QPoint(0, 0), QPoint(0, 120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(w, wheel)
    app.processEvents()
    after = np.linalg.norm(np.array(cam.position) - np.array(cam.focal_point))
    check(after < before * 0.99, f"the wheel still zooms ({before:.2f} m -> {after:.2f} m)")
    shot("right_pan")

    # F centres the view on the selection and fits it, keeping the view direction
    win.add_body("sphere")
    far = win.scene.bodies[-1]
    far.position = [4.0, 3.0, 0.5]
    win._commit()
    win.select(far.id)
    view_dir = np.array(cam.GetDirectionOfProjection())
    QTest.keyClick(win, Qt.Key.Key_F)
    QTest.qWait(600)  # the camera eases there
    check(np.allclose(cam.focal_point, far.position, atol=1e-6)
          and np.allclose(cam.GetDirectionOfProjection(), view_dir, atol=1e-6),
          f"F centres the view on the selected sphere: focal {np.round(cam.focal_point, 3)}")
    shown = display(far.position)
    size = vp.plotter.ren_win.GetSize()
    check(abs(shown[0] - size[0] / 2) < 2 and abs(shown[1] - size[1] / 2) < 2,
          "the sphere sits in the middle of the view")
    win.select("")
    QTest.keyClick(win, Qt.Key.Key_F)
    QTest.qWait(600)
    lo = np.array([display(p) for p in ([0, 0, 0.25], far.position)])
    check(np.all((lo > 0) & (lo < size)), "with nothing selected F fits every body")


def welds() -> None:
    """Welds read as rigid joints: a seam between bodies, a fixed-support symbol on the
    ground, and the welded pair picked out when selected."""
    from physics_sim.scene import Scene
    from physics_sim.viewport import SELECT_COLOR

    s = Scene()
    col = s.add_body("box", position=[0, 0, 0.5], size=[0.3, 0.3, 1.0])
    arm = s.add_body("box", position=[0.45, 0, 0.85], size=[0.6, 0.15, 0.15])
    seam = s.add_attachment("weld", body_a=col.id, point_a=[0.15, 0, 0.35], body_b=arm.id,
                            point_b=[-0.3, 0, 0])
    base = s.add_attachment("weld", body_a=None, point_a=[0, 0, 0], body_b=col.id,
                            point_b=[0, 0, -0.5])
    win.dirty = False
    win._load_scene(s, None)
    app.processEvents()
    check(len(vp._att_actors[seam.id]) == 1 and vp._att_actors[seam.id][0].visibility,
          "a body-to-body weld draws a seam")
    ring = vp._att_actors[seam.id][0].user_matrix
    check(abs(np.linalg.norm(ring[:3, 2]) - np.linalg.norm(ring[:3, 0])) < 1e-9
          and abs(ring[:3, 2] @ [1, 0, 0]) > 0.99 * np.linalg.norm(ring[:3, 2]),
          "the seam lies flat in the plane where the arm meets the column")
    parts = vp._att_actors[base.id]
    check(len(parts) == 3 and parts[0].visibility and parts[1].visibility
          and not parts[2].visibility,
          "a weld to the ground draws a hatched support (no leader: it is on the ground)")
    check(not vp._links[seam.id].visibility, "no centre line until the weld is selected")
    win.select(seam.id)
    app.processEvents()
    tinted = [vp._body_actors[i].prop.show_edges
              and vp._body_actors[i].prop.edge_color == pv_color(SELECT_COLOR)
              for i in (col.id, arm.id)]
    check(all(tinted) and vp._links[seam.id].visibility,
          "selecting a weld tints both bodies and draws the line between their centres")
    shot("weld_selected")
    win.select(base.id)
    app.processEvents()
    check(vp._links[base.id].visibility and not vp._links[seam.id].visibility,
          "selecting the ground weld moves the line to it")
    win.toggle_run()
    win._advance()
    win.sim.break_attachment(seam.id)
    win._advance()
    win.toggle_run()
    check(not vp._att_actors[seam.id][0].visibility, "a broken weld disappears")
    win.reset_sim()
    check(vp._att_actors[seam.id][0].visibility, "Reset brings it back")


def snaps() -> None:
    """Tools show snap dots; a click near a named point stores exactly that point."""
    win.dirty = False
    win.new_scene()
    win.add_body("box")
    b = win.scene.bodies[0]
    b.position, b.size = [0.0, 0.0, 0.25], [0.4, 0.3, 0.5]
    win._commit()
    vp.reset_camera()
    app.processEvents()
    check(not vp._snap_actors, "no snap dots without a tool")
    win.set_mode("force")
    app.processEvents()
    check(len(vp._snap_actors) == 2, "the force tool shows the box's snap dots")
    top = display(b.to_world([0, 0, 0.25])) + np.array([4.0, 3.0])
    hover(top)
    check(vp._snap_label.GetVisibility() and vp._snap_label.GetInput().strip()
          == "Top face centre", "near the top face centre, the label names it")
    shot("snap_label")
    click(top)
    ld = win.scene.loads[0]
    check(ld.point == [0.0, 0.0, 0.25], f"the force is placed at exactly (0, 0, h/2): {ld.point}")
    win.set_mode("pin")
    app.processEvents()
    click(display(b.to_world([0.2, 0, 0])) + np.array([3.0, -2.0]))
    click(display([0.6, -0.3, 0.0]))
    pin = win.scene.attachments[0]
    check(pin.point_a == [0.2, 0.0, 0.0], f"the pin snaps to the right face centre: {pin.point_a}")
    check(not vp._snap_actors, "snap dots go once the tool is done")
    win.select(pin.id)
    app.processEvents()
    guides = vp._guides[pin.id]
    check(guides[0][0].GetVisibility() and guides[2][0].GetVisibility()
          and guides[3][0].GetVisibility(),
          "a selected pin shows its anchor dot, turn arrow and distance to the centre")
    shot("pin_selected")


def sliders() -> None:
    """The slider tool: two clicks at snap points, a rail and carriage, and it slides."""
    win.dirty = False
    win.new_scene()
    win.add_body("box")
    win.add_body("box")
    bed, cart = win.scene.bodies
    bed.position, bed.size, bed.fixed = [0.0, 0.0, 0.1], [1.2, 0.3, 0.2], True
    cart.position = [0.0, -0.5, 0.1]
    win._commit()
    vp.reset_camera()
    app.processEvents()
    win.set_mode("slider")
    app.processEvents()
    click(display(bed.to_world([0, 0, 0.1])) + np.array([3.0, 2.0]))  # top face centre
    click(display(cart.to_world([0, 0, 0.1])) + np.array([-2.0, 3.0]))
    sl = next((a for a in win.scene.attachments if a.kind == "slider"), None)
    check(sl is not None and sl.point_a == [0.0, 0.0, 0.1] and sl.point_b == [0.0, 0.0, 0.1],
          f"a slider placed at two snap points: {sl and (sl.point_a, sl.point_b)}")
    win.select(sl.id)
    app.processEvents()
    check(all(a.visibility for a in vp._att_actors[sl.id]), "a slider draws a rail and carriage")
    # 20 N beats the ground friction on the 1 kg cart (0.8 × 9.81 ≈ 7.8 N)
    sl.axis, sl.motor, sl.motor_torque = [1.0, 0.0, 0.0], "force", 20.0
    win._commit()
    win.toggle_run()
    for _ in range(30):
        win._advance()
    win.toggle_run()
    r = win.sim.readouts()[sl.id]
    check(r.position > 0.05 and abs(win.sim.body_pose(cart.id)[0][1] + 0.5) < 1e-3,
          f"the cart slides along x only: {r.position:.3f} m")
    check("position" in win.props.readout.text(), "the readout gives the slider's position")
    shot("slider")
    win.reset_sim()


def balls() -> None:
    """The ball tool: snap to a corner, draw a ball in a socket, and swing freely."""
    win.dirty = False
    win.new_scene()
    win.add_body("box")
    win.add_body("box")
    post, arm = win.scene.bodies
    post.position, post.size, post.fixed = [0.0, 0.0, 0.5], [0.1, 0.1, 1.0], True
    arm.position, arm.size = [0.35, 0.0, 1.0], [0.5, 0.1, 0.1]
    win._commit()
    vp.reset_camera()
    app.processEvents()
    win.set_mode("ball")
    app.processEvents()
    click(display(post.to_world([0, 0, 0.5])) + np.array([2.0, 3.0]))  # top face centre
    click(display(arm.to_world([0, 0, 0])))
    ball = next((a for a in win.scene.attachments if a.kind == "ball"), None)
    check(ball is not None and ball.point_a == [0.0, 0.0, 0.5],
          f"a ball joint placed at the post's top: {ball and ball.point_a}")
    win.select(ball.id)
    app.processEvents()
    check(all(a.visibility for a in vp._att_actors[ball.id]), "a ball joint draws a ball and socket")
    win.toggle_run()
    for _ in range(25):
        win._advance()
    win.toggle_run()
    tip = win.sim.body_pose(arm.id)[0]
    check(tip[2] < 0.95 and abs(np.linalg.norm(tip - [0, 0, 1.0]) - 0.35) < 5e-3,
          f"the arm swings down about the joint, keeping its distance: z = {tip[2]:.3f}")
    check("no moment" in win.props.readout.text(), "the readout says it carries no moment")
    shot("ball")
    win.reset_sim()


def limits() -> None:
    """End stops: ticked in Properties, drawn when selected, and they stop the joint."""
    from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox

    from physics_sim.scene import Scene

    s = Scene()
    arm = s.add_body("box", position=[0.25, 0, 1], size=[0.5, 0.05, 0.05])
    pin = s.add_attachment("pin", body_a=None, point_a=[0, 0, 1], body_b=arm.id,
                           axis=[0, 1, 0])
    win.dirty = False
    win._load_scene(s, None)
    win.select(pin.id)
    app.processEvents()
    rows = {win.props.form.labelForField(w).text(): w for w in
            (win.props.form.itemAt(i, win.props.form.ItemRole.FieldRole).widget()
             for i in range(win.props.form.rowCount()))
            if w is not None and win.props.form.labelForField(w) is not None}
    check("Max angle" in rows, "a pin offers min and max angle stops")
    row = rows["Max angle"]
    row.findChild(QDoubleSpinBox).setValue(40.0)
    row.findChild(QCheckBox).setChecked(True)
    app.processEvents()
    pin = win.scene.attachments[0]
    check(pin.limit_hi == 40.0 and pin.limit_lo is None, f"ticking Max angle sets it: {pin.limit_hi}")
    win.select(pin.id)
    app.processEvents()
    check(pin.id in vp._stops and vp._stops[pin.id].GetVisibility(),
          "the selected pin shows its allowed range")
    win.toggle_run()
    for _ in range(60):
        win._advance()
    win.toggle_run()
    r = win.sim.readouts()[pin.id]
    check(abs(r.angle - 40.0) < 0.3 and "AT AN END STOP" in win.props.readout.text(),
          f"the arm stops at 40°: {r.angle:.2f}°")
    shot("limits")
    win.reset_sim()


def couplings() -> None:
    """The coupling tool: click two pins' dots; the gears then turn at the ratio."""
    from physics_sim.scene import Scene

    s = Scene()
    s.settings.ground = False
    g1 = s.add_body("cylinder", position=[0, 0, 1])
    g1.size = [0.1, 0.03, 0.0]
    g2 = s.add_body("cylinder", position=[0.31, 0, 1])
    g2.size = [0.2, 0.03, 0.0]
    p1 = s.add_attachment("pin", body_a=None, point_a=[0, 0, 1], body_b=g1.id, axis=[0, 0, 1],
                          motor="speed", motor_speed=3.0, motor_torque=20.0)
    p2 = s.add_attachment("pin", body_a=None, point_a=[0.31, 0, 1], body_b=g2.id,
                          axis=[0, 0, 1])
    win.dirty = False
    win._load_scene(s, None)
    vp.reset_camera()
    app.processEvents()
    win.set_mode("coupling")
    app.processEvents()
    check(set(vp._joint_targets) == {p1.id, p2.id}, "the coupling tool flashes both pins")
    click(display([0, 0, 1]) + np.array([4.0, 3.0]))
    check(set(vp._joint_targets) == {p2.id}, "after the first click only the other pin flashes")
    click(display([0.31, 0, 1]) + np.array([-3.0, 2.0]))
    cp = win.scene.couplings[0] if win.scene.couplings else None
    check(cp is not None and (cp.joint_a, cp.joint_b, cp.ratio) == (p1.id, p2.id, -1.0)
          and win.selected == cp.id, "two clicks make a gear pair, selected")
    check(not vp._joint_targets, "the dots go once it is made")
    win.toggle_run()
    for _ in range(40):
        win._advance()
    win.toggle_run()
    r = win.sim.readouts()
    check(abs(r[p2.id].angle / r[p1.id].angle + 1.0) < 2e-3,
          f"the gears turn at -1: {r[p2.id].angle:.1f}° vs {r[p1.id].angle:.1f}°")
    check("on B (Pin2)" in win.props.readout.text(), "the readout gives what each joint gets")
    shot("coupling")
    win.reset_sim()


def form_rows() -> dict:
    """Properties rows by label."""
    form = win.props.form
    out = {}
    for i in range(form.rowCount()):
        item = form.itemAt(i, form.ItemRole.FieldRole)
        w = item.widget() if item is not None else None
        label = form.labelForField(w) if w is not None else None
        if label is not None:
            out[label.text()] = w
    return out


def joint_springs() -> None:
    """A torsion spring set in Properties swings the arm back towards its rest angle."""
    from PySide6.QtWidgets import QDoubleSpinBox

    from physics_sim.scene import Scene

    s = Scene()
    s.settings.gravity = [0.0, 0.0, 0.0]
    s.settings.ground = False
    disc = s.add_body("cylinder", position=[0, 0, 1])
    pin = s.add_attachment("pin", body_a=None, point_a=[0, 0, 1], body_b=disc.id,
                           axis=[0, 0, 1], joint_rest=20.0)
    win.dirty = False
    win._load_scene(s, None)
    win.select(pin.id)
    app.processEvents()
    rows = form_rows()
    check({"Torsion spring", "Rest angle", "Joint damping"} <= set(rows),
          "a pin offers a torsion spring, rest angle and damping")
    spin = rows["Torsion spring"]
    spin = spin if isinstance(spin, QDoubleSpinBox) else spin.findChild(QDoubleSpinBox)
    spin.setValue(0.4)
    app.processEvents()
    pin = win.scene.attachments[0]
    check(pin.joint_stiffness == 0.4 and pin.sprung(), "setting it in Properties stores it")
    win.select(pin.id)
    win.toggle_run()
    for _ in range(15):
        win._advance()
    win.toggle_run()
    angle = win.sim.readouts()[pin.id].angle
    check(angle > 1.0 and "spring" in win.props.readout.text(),
          f"the spring turns the disc towards 20°: {angle:.1f}°")
    shot("joint_spring")
    win.reset_sim()


def masses() -> None:
    """ƒ on Mass in Properties: the mass follows a parameter, live, and shows in the
    readout, the plots and the reading menu."""
    from PySide6.QtWidgets import QLineEdit, QToolButton

    from physics_sim.scene import Scene

    s = Scene()
    s.settings.ground = False
    s.add_variable(name="m_load", value=3.0)
    box = s.add_body("box", position=[0, 0, 1])
    s.add_attachment("spring", body_a=None, point_a=[0, 0, 2], body_b=box.id,
                     point_b=[0, 0, 0], stiffness=500.0, damping=120.0, rest_length=1.0)
    win.dirty = False
    win._load_scene(s, None)
    win.select(box.id)
    app.processEvents()
    row = form_rows()["Mass"]
    toggle = next(w for w in row.findChildren(QToolButton) if w.text() == "ƒ")
    toggle.click()
    app.processEvents()
    edit = next(w for w in row.findChildren(QLineEdit) if w.property("formula"))
    check(edit.isVisible(), "ƒ on Mass swaps the number for a formula")
    edit.setText("m_load + 1")
    edit.editingFinished.emit()
    app.processEvents()
    box = win.scene.bodies[0]
    check(box.mass_formula == "m_load + 1" and box.mass == 4.0,
          f"the formula is stored, with its start value: {box.mass_formula!r}, {box.mass}")
    win.undo_action.trigger()
    app.processEvents()
    check(win.scene.bodies[0].mass_formula == "", "undo takes the formula off")
    win.redo_action.trigger()
    app.processEvents()
    box = win.scene.bodies[0]
    check(box.mass_formula == "m_load + 1", "redo puts it back")
    win.select(box.id)
    win.toggle_run()
    for _ in range(90):
        win._advance()
    check(abs(win.sim.mass(box.id) - 4.0) < 1e-9 and "mass  4 kg" in win.props.readout.text(),
          "while running the readout shows the mass")
    spin, _ = win.variables._param_widgets["m_load"]
    spin.setValue(7.0)
    for _ in range(120):
        win._advance()
    win.toggle_run()
    sag = 1 - win.sim.body_pose(box.id)[0][2]
    check(abs(win.sim.mass(box.id) - 8.0) < 1e-9 and abs(sag - 8 * 9.81 / 500) < 0.01,
          f"moving the slider makes it heavier: it sags {sag * 1000:.0f} mm (157 expected)")
    check("Box1 mass [kg]" in win.plots.channel_items(), "its mass can be plotted")
    shot("mass_formula")
    win.reset_sim()


def materials() -> None:
    """Bounce set in Properties makes a dropped ball bounce; pairs are added in settings."""
    from PySide6.QtWidgets import QDoubleSpinBox, QPushButton

    from physics_sim.scene import Scene

    s = Scene()
    s.settings.air_density = 0.0
    ball = s.add_body("sphere", position=[0, 0, 0.6])
    win.dirty = False
    win._load_scene(s, None)
    win.select(ball.id)
    app.processEvents()
    rows = form_rows()
    check({"Bounce e", "Rolling friction"} <= set(rows), "a body offers bounce and rolling friction")
    spin = rows["Bounce e"]
    spin = spin if isinstance(spin, QDoubleSpinBox) else spin.findChild(QDoubleSpinBox)
    spin.setValue(0.8)
    app.processEvents()
    check(win.scene.bodies[0].restitution == 0.8, "setting Bounce e stores it")
    win.toggle_run()
    best, hit = 0.0, False
    for _ in range(80):
        win._advance()
        z = win.sim.body_pose(ball.id)[0][2] - 0.1
        hit = hit or z < 2e-3
        if hit:
            best = max(best, z)
    win.toggle_run()
    check(0.25 < best < 0.40, f"the ball bounces back to about e² × 0.5 m = 0.32 m: {best:.3f} m")
    win.reset_sim()
    win.select("")
    app.processEvents()
    add = next(b for b in win.props.findChildren(QPushButton)
               if b.text() == "+ Friction for a pair")
    add.click()
    app.processEvents()
    check(win.scene.settings.pair_friction == [[ball.id, "", 0.5]],
          "settings add a friction for a pair (ball and ground)")
    shot("materials")


def groups() -> None:
    """Group bodies; the group takes loads at its parts' snap points; no scale handles;
    Ungroup in Properties splits it again."""
    from PySide6.QtWidgets import QPushButton

    from physics_sim.scene import Scene

    s = Scene()
    a = s.add_body("box", position=[0, 0, 0.3], size=[0.2, 0.2, 0.6], mass=1.0)
    b = s.add_body("box", position=[0, 0, 0.7], size=[0.5, 0.3, 0.2], mass=1.0)
    win.dirty = False
    win._load_scene(s, None)
    win.group_bodies([a.id, b.id])
    app.processEvents()
    g = win.scene.bodies[0]
    check(len(win.scene.bodies) == 1 and g.is_group and win.selected == g.id,
          "two bodies become one group, selected")
    vp.reset_camera()
    win.set_mode("force")
    app.processEvents()
    top = g.to_world([0, 0, 0.8 - g.position[2]])  # Box2's top face centre
    click(display(top) + np.array([3.0, 2.0]))
    ld = win.scene.loads[0] if win.scene.loads else None
    check(ld is not None and ld.body == g.id
          and np.allclose(g.to_world(ld.point), top, atol=1e-9),
          "a force snaps to a part's top face centre on the group")
    win.select(g.id)
    win.set_mode("scale")
    app.processEvents()
    check(not vp.gizmo.handles, "a group shows no scale handles")
    win.set_mode("select")
    win.select(g.id)
    app.processEvents()
    shot("group")
    button = next(x for x in win.props.findChildren(QPushButton) if x.text() == "Ungroup")
    button.click()
    app.processEvents()
    check([x.name for x in win.scene.bodies] == ["Box1", "Box2"]
          and win.scene.loads[0].body == win.scene.bodies[1].id,
          "Ungroup gives back the parts, the force on the part nearest it")


def meshes() -> None:
    """Import an STL in mm: it lands on the ground, takes a force at a snap point, falls."""
    import tempfile

    import pyvista as pv

    folder = Path(tempfile.mkdtemp())
    path = folder / "bracket.stl"
    pv.Cube(x_length=300, y_length=200, z_length=100, center=(40, 0, 0)).triangulate().save(path)
    win.dirty = False
    win.new_scene()
    win.import_mesh(str(path), units="mm", scale=1.0, density=1000.0, split=False)
    app.processEvents()
    b = win.scene.bodies[0] if win.scene.bodies else None
    check(b is not None and b.is_mesh and abs(b.mass - 6.0) < 1e-9
          and abs(b.position[2] - 0.05) < 1e-9 and win.selected == b.id,
          "an STL in mm imports at 6 kg, resting on the ground, selected")
    vp.reset_camera()
    win.set_mode("force")
    app.processEvents()
    check(len(vp._snap_actors) == 2, "the mesh shows its snap dots")
    corner = b.to_world([0.15, -0.1, 0.05])
    click(display(corner) + np.array([2.0, 2.0]))
    ld = win.scene.loads[0] if win.scene.loads else None
    check(ld is not None and np.allclose(ld.point, [0.15, -0.1, 0.05], atol=1e-9),
          f"a force snaps to a mesh corner: {ld and ld.point}")
    win.select(b.id)
    shot("mesh")
    win.toggle_run()
    for _ in range(20):
        win._advance()
    win.toggle_run()
    check(abs(win.sim.body_pose(b.id)[0][2] - 0.05) < 2e-3, "it sits on the ground")
    win.reset_sim()


def pv_color(hex_color):
    import pyvista as pv
    return pv.Color(hex_color)


def main() -> int:
    def run():
        try:
            placement()
            gizmos()
            time_loads()
            variables()
            rules()
            paths()
            view_controls()
            welds()
            snaps()
            sliders()
            balls()
            limits()
            couplings()
            joint_springs()
            masses()
            materials()
            groups()
            meshes()
        except Exception:  # noqa: BLE001
            failures.append(traceback.format_exc())
            print(failures[-1])
        win.dirty = False
        app.quit()

    QTimer.singleShot(400, run)
    app.exec()
    print(f"{len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
