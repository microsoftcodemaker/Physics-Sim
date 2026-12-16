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


def drag(start, end, steps=12) -> None:
    w = vp.plotter.interactor
    QTest.qWait(QApplication.doubleClickInterval() + 50)
    a, b = qt_point(start), qt_point(end)
    QTest.mouseMove(w, a)
    app.processEvents()
    QTest.mousePress(w, Qt.MouseButton.LeftButton, pos=a)
    for i in range(1, steps + 1):
        p = a + (b - a) * (i / steps)
        QTest.mouseMove(w, p)
        app.processEvents()
    QTest.mouseRelease(w, Qt.MouseButton.LeftButton, pos=b)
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
    check(vp._hover_marker.visibility and vp._hover_target == a.id,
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
    items = {plots.list.item(i).text(): plots.list.item(i) for i in range(plots.list.count())}
    for label in ("Box1 x [m]", "Box1 vx [m/s]"):
        check(label in items, f"plot list shows units: {label}")
    items["Box1 x [m]"].setCheckState(Qt.CheckState.Checked)
    check(plots.plot.getAxis("left").labelText == "m", "one unit: the y axis says m")
    items["Box1 vx [m/s]"].setCheckState(Qt.CheckState.Checked)
    check("mixed" in plots.plot.getAxis("left").labelText, "two units: the y axis points "
          "to the legend")
    items["Box1 x [m]"].setCheckState(Qt.CheckState.Unchecked)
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
    names = [win.plots.list.item(i).text() for i in range(win.plots.list.count())]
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
    names = [win.plots.list.item(i).text() for i in range(win.plots.list.count())]
    check("Table drive |F| [N]" in names, "the path force can be plotted")
    shot("shake_table")
    win.reset_sim()


def main() -> int:
    def run():
        try:
            placement()
            gizmos()
            time_loads()
            variables()
            rules()
            paths()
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
