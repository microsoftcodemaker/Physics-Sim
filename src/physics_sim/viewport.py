"""3D view: draws the scene, picks surface points, drags, moves, turns and scales bodies."""

from __future__ import annotations

import math

import numpy as np
import pyvista as pv
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
from pyvistaqt import QtInteractor
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkRenderingCore import vtkCellPicker

from physics_sim.gizmo import Gizmo
from physics_sim.scene import ATTACHMENT_KINDS, LOAD_KINDS, TWO_POINT_KINDS, Body, Scene
from physics_sim.simulation import LoadSignal, Simulation

TRANSFORM_TOOLS = ("move", "rotate", "scale")
PLACE_TOOLS = (*ATTACHMENT_KINDS, *LOAD_KINDS)
TARGET_COLOR = "#22D3EE"  # pulsing overlay on what the current tool can be put on
TARGET_PAD = 0.006  # m the overlay stands off the body's surface

SELECT_COLOR = "#FFD400"
ATTACHMENT_COLORS = {
    "pin": "#D62728",
    "weld": "#8C564B",
    "spring": "#2CA02C",
    "rope": "#C49A3A",
    "rod": "#555555",
}
LOAD_COLORS = {"force": "#1F77B4", "torque": "#9467BD", "impulse": "#E377C2"}
REACTION_COLOR = "#FF7F0E"
AXIS_COLORS = {"X": (0.86, 0.24, 0.20), "Y": (0.18, 0.62, 0.25), "Z": (0.16, 0.40, 0.86)}
VTK_CURSOR_DEFAULT, VTK_CURSOR_HAND = 0, 9  # vtkRenderWindow cursor ids

# --------------------------------------------------------------------- geometry


def pose_matrix(pos, rot) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = pos
    return m


def segment_matrix(p0, p1, width: float) -> np.ndarray:
    """Map the unit segment (0,0,0)-(1,0,0) onto p0-p1, scaling y and z by width."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    if length < 1e-9:
        x = np.array([1.0, 0, 0])
    else:
        x = d / length
    helper = np.array([0, 0, 1.0]) if abs(x[2]) < 0.9 else np.array([1.0, 0, 0])
    y = np.cross(helper, x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    m = np.eye(4)
    m[:3, :3] = np.column_stack([x * length, y * width, z * width])
    m[:3, 3] = p0
    return m


def _slerp(a: np.ndarray, b: np.ndarray, s: float, fallback: np.ndarray) -> np.ndarray:
    """Turn unit vector a towards b by fraction s; when opposite, turn through fallback."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    dot = float(np.clip(a @ b, -1.0, 1.0))
    if dot > 0.9999:
        v = a + (b - a) * s
        return v / np.linalg.norm(v)
    if dot < -0.9999:
        p = fallback - (fallback @ a) * a
        p = p / (np.linalg.norm(p) or 1.0)
        return math.cos(math.pi * s) * a + math.sin(math.pi * s) * p
    omega = math.acos(dot)
    return (math.sin((1 - s) * omega) * a + math.sin(s * omega) * b) / math.sin(omega)


def body_mesh(b: Body) -> pv.PolyData:
    if b.shape == "box":
        lx, ly, lz = (max(v, 1e-4) for v in b.size)
        return pv.Cube(x_length=lx, y_length=ly, z_length=lz)
    if b.shape == "cylinder":
        return pv.Cylinder(
            center=(0, 0, 0), direction=(0, 0, 1), radius=max(b.size[0], 1e-4),
            height=max(b.size[1], 1e-4), resolution=48,
        )
    return pv.Sphere(radius=max(b.size[0], 1e-4), theta_resolution=32, phi_resolution=20)


def _unit_arrow() -> pv.PolyData:
    return pv.Arrow(start=(0, 0, 0), direction=(1, 0, 0), scale=1.0, tip_length=0.25,
                    tip_radius=1.0, shaft_radius=0.4)


def _unit_spring(turns: int = 8) -> pv.PolyData:
    n = turns * 16 + 1
    s = np.linspace(0, 1, n)
    ang = s * turns * 2 * math.pi
    pts = np.column_stack([s, np.cos(ang), np.sin(ang)])
    pts[:4, 1:] = 0
    pts[-4:, 1:] = 0
    return pv.lines_from_points(pts)


def _unit_line() -> pv.PolyData:
    return pv.Line((0, 0, 0), (1, 0, 0))


def grid_step(size: float) -> float:
    """Grid line spacing that keeps about 10 to 40 lines across a ground of this size."""
    for step in (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0):
        if size / step <= 40:
            return step
    return size / 40


def _grid(extent: float = 5.0, step: float = 0.5) -> pv.PolyData:
    ticks = np.arange(-extent, extent + 1e-9, step)
    ticks = ticks[np.abs(ticks) <= extent + 1e-9]
    pts, lines = [], []
    for v in ticks:
        for a, b in (((v, -extent), (v, extent)), ((-extent, v), (extent, v))):
            i = len(pts)
            pts += [(a[0], a[1], 0.001), (b[0], b[1], 0.001)]
            lines += [2, i, i + 1]
    return pv.PolyData(np.array(pts, float), lines=np.array(lines))


# ------------------------------------------------------------------ interaction


class _Style(vtkInteractorStyleTrackballCamera):
    """Trackball camera, except where the viewport claims the left button."""

    viewport: Viewport

    def setup(self, viewport: Viewport) -> None:
        self.viewport = viewport
        self._claimed = False
        self.AddObserver("LeftButtonPressEvent", self._press)
        self.AddObserver("LeftButtonReleaseEvent", self._release)
        self.AddObserver("MouseMoveEvent", self._move)

    def _pos(self):
        return self.GetInteractor().GetEventPosition()

    def _press(self, *_):
        self._claimed = self.viewport._on_press(*self._pos(), self.GetInteractor().GetShiftKey())
        if not self._claimed:
            self.OnLeftButtonDown()

    def _move(self, *_):
        if self._claimed:
            self.viewport._on_drag(*self._pos())
            return
        if self.GetState() == 0:  # no button held: just hovering
            self.viewport._on_hover(*self._pos())
        self.OnMouseMove()

    def _release(self, *_):
        if self._claimed:
            self._claimed = False
            self.viewport._on_release()
        else:
            self.OnLeftButtonUp()


class Viewport(QWidget):
    itemClicked = Signal(str)  # item id, or "" for nothing
    bodyDragged = Signal(str)
    dragFinished = Signal(str)
    attachmentRequested = Signal(str, object, object, object, object)  # kind, a, pa, b, pb
    loadRequested = Signal(str, str, object)  # kind, body id, world point
    status = Signal(str)
    arrowScale = Signal(str)  # what one metre of arrow means

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(self)
        layout.addWidget(self.plotter.interactor)

        self.scene = Scene()
        self.sim: Simulation | None = None
        self.mode = "select"
        self.selected = ""
        self._pending: tuple | None = None  # first click of a two-click attachment
        self._drag: dict | None = None

        self._body_actors: dict[str, pv.Actor] = {}
        self._att_actors: dict[str, list[pv.Actor]] = {}
        self._load_actors: dict[str, pv.Actor] = {}
        self._reaction_actors: dict[str, pv.Actor] = {}
        self._pick_map: dict[int, str | None] = {}
        self._ground_actor: tuple | None = None
        self._marker = None
        self._peaks = {"force": 0.0, "torque": 0.0}  # largest values drawn so far
        self._scene_size = 1.0
        self._targets: dict[str | None, pv.Actor] = {}  # pulsing overlays, by body id
        self._hover_target: str | None | bool = False  # False: not over a target
        self._pulse_phase = 0.0
        self._pulse = QTimer(self)
        self._pulse.setInterval(40)
        self._pulse.timeout.connect(self._pulse_step)

        self._arrow = _unit_arrow()
        self._spring = _unit_spring()
        self._line = _unit_line()
        self._pin = pv.Cylinder(center=(0.5, 0, 0), direction=(1, 0, 0), radius=1, height=1)
        self._cube = pv.Cube()

        p = self.plotter
        p.set_background("#F4F5F7", top="#DCE3EC")
        p.enable_anti_aliasing("ssaa")
        self._style = _Style()
        self._style.setup(self)
        # Set through PyVista: it re-applies its stored style after every double-click
        # (to check for charts), which would otherwise drop this one for its own.
        p.iren.style = self._style
        self._picker = vtkCellPicker()
        self._picker.SetTolerance(0.0005)
        self._below_ground: bool | None = None
        p.renderer.AddObserver("StartEvent", self._on_render_start)
        self._setup_view_axes()
        self.gizmo = Gizmo(self)
        self._hover_marker = p.add_mesh(pv.Sphere(radius=1.0), color=TARGET_COLOR,
                                        pickable=False, reset_camera=False, lighting=False)
        self._hover_marker.visibility = False
        self.reset_camera()

    def _setup_view_axes(self) -> None:
        """Clickable axes in the corner: click X, Y or Z (or the -X, -Y, -Z dots) to look
        along that axis; drag the gizmo to orbit. The handle under the mouse lights up and
        the cursor becomes a hand."""
        # The widget's own animation runs on a timer and would fight the re-centring
        # below, so it snaps instantly and _animate_camera eases the move instead.
        widget = self.plotter.add_camera_orientation_widget(animate=False)
        rep = widget.GetRepresentation()
        rep.AnchorToLowerLeft()
        rep.SetSize(120, 120)
        rep.SetPadding(6, 6)
        for axis, color in AXIS_COLORS.items():
            getattr(rep, f"Set{axis}AxisColor")(color)
        self._axes_widget, self._axes_rep = widget, rep
        self._axes_hover: str | None = None  # "+X", "-Z", ... under the mouse
        self._axes_start: dict | None = None  # camera when an axis handle was pressed
        self._cam_anim: dict | None = None
        self._cam_timer = QTimer(self)
        self._cam_timer.setInterval(15)
        self._cam_timer.timeout.connect(self._camera_anim_step)
        iren = self.plotter.iren.interactor
        # run before the widget (priority 0.5) without consuming the event
        iren.AddObserver("MouseMoveEvent", self._axes_mouse_move, 1.0)
        iren.AddObserver("LeftButtonPressEvent", self._axes_mouse_press, 1.0)
        widget.AddObserver("EndInteractionEvent", self._axes_snapped)

    def _axes_handle_at(self, x: int, y: int) -> str | None:
        rep = self._axes_rep
        if not rep.ComputeInteractionState(x, y, 0) or not rep.IsAnyHandleSelected():
            return None
        return ("+" if rep.GetPickedDir() == 0 else "-") + "XYZ"[rep.GetPickedAxis()]

    def _axes_mouse_move(self, iren, _event) -> None:
        hover = self._axes_handle_at(*iren.GetEventPosition())
        if hover == self._axes_hover:
            return
        self._axes_hover = hover
        rep = self._axes_rep
        for axis, color in AXIS_COLORS.items():
            # hovered axis keeps full colour; the other two fade so it stands out
            faded = hover is not None and axis != hover[1]
            base = np.asarray(color)
            getattr(rep, f"Set{axis}AxisColor")(tuple(base + (0.85 - base) * 0.6) if faded
                                               else color)
        if hover is not None:
            self.plotter.ren_win.SetCurrentCursor(VTK_CURSOR_HAND)
            self.status.emit(f"Click to look along {hover} (drag the axes to orbit).")
        else:
            self.plotter.ren_win.SetCurrentCursor(VTK_CURSOR_DEFAULT)
        self.plotter.render()

    def _axes_mouse_press(self, iren, _event) -> None:
        on_handle = self._axes_handle_at(*iren.GetEventPosition()) is not None
        self._axes_start = self._camera_state() if on_handle else None

    def _axes_snapped(self, *_) -> None:
        """After a click on an axis: centre the bodies in the new view, easing into it."""
        start, self._axes_start = self._axes_start, None
        if start is None:
            return
        self._frame_bodies()
        self._animate_camera(start, self._camera_state())

    def _camera_state(self) -> dict:
        cam = self.plotter.camera
        focal = np.asarray(cam.focal_point, float)
        offset = np.asarray(cam.position, float) - focal
        dist = float(np.linalg.norm(offset))
        return {"focal": focal, "dir": offset / dist, "dist": dist,
                "up": np.asarray(cam.up, float)}

    def _animate_camera(self, start: dict, end: dict, frames: int = 16) -> None:
        self._cam_anim = {"start": start, "end": end, "i": 0, "n": frames}
        self._apply_camera(start)
        self._cam_timer.start()

    def _camera_anim_step(self) -> None:
        a = self._cam_anim
        if a is None:
            self._cam_timer.stop()
            return
        a["i"] += 1
        t = a["i"] / a["n"]
        s = 0.5 - 0.5 * math.cos(math.pi * t)  # ease in and out
        p, q = a["start"], a["end"]
        right = np.cross(p["dir"], p["up"])
        state = {
            "focal": p["focal"] + (q["focal"] - p["focal"]) * s,
            "dist": p["dist"] + (q["dist"] - p["dist"]) * s,
            "dir": _slerp(p["dir"], q["dir"], s, fallback=p["up"]),
            "up": _slerp(p["up"], q["up"], s, fallback=right),
        }
        self._apply_camera(state)
        if a["i"] >= a["n"]:
            self._cam_anim = None
            self._cam_timer.stop()

    def _apply_camera(self, state: dict) -> None:
        cam = self.plotter.camera
        cam.focal_point = tuple(state["focal"])
        cam.position = tuple(state["focal"] + state["dir"] * state["dist"])
        cam.up = tuple(state["up"])
        cam.OrthogonalizeViewUp()
        self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()

    def _on_render_start(self, *_) -> None:
        """Before each frame: when the camera is under the ground, look through it.

        The plane is back-face culled, so it vanishes on its own from below; here the
        grid fades and the plane stops catching clicks meant for the bodies above it.
        """
        self.gizmo.place()
        if self._ground_actor is None:
            return
        below = self.plotter.camera.position[2] < 0
        if below == self._below_ground:
            return
        self._below_ground = below
        plane, grid = self._ground_actor
        plane.SetPickable(not below)
        grid.prop.opacity = 0.25 if below else 1.0

    # ---- public

    def reset_camera(self) -> None:
        """Look at the bodies from the default angle, framing them with room for arrows."""
        self.plotter.camera_position = [(3.2, -4.2, 2.6), (0, 0, 0.4), (0, 0, 1)]
        self._frame_bodies()
        self.plotter.render()

    def _frame_bodies(self) -> None:
        """Keep the view direction; centre and fit the bodies, with room for arrows."""
        if not self._body_actors:
            return
        b = np.array([a.GetBounds() for a in self._body_actors.values()])
        lo, hi = b[:, 0::2].min(axis=0), b[:, 1::2].max(axis=0)
        pad = max(0.3, 0.35 * float(np.linalg.norm(hi - lo)))
        lo, hi = lo - pad, hi + pad
        if self.scene.settings.ground:
            lo[2] = max(lo[2], -0.05)
        self.plotter.renderer.ResetCamera(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])

    def set_scene(self, scene: Scene) -> None:
        self.scene = scene
        self.rebuild()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self._pending = None
        self._set_marker(None)
        hints = {
            "select": "Drag a body to move it on the grid; Shift+drag moves it up and down.",
            "move": "Drag an arrow to move along it, or a square to move in that plane "
                    "(Alt: no snapping).",
            "rotate": "Drag a ring to turn about that axis, or the outer ring to turn in "
                      "the view, in 15° steps (Alt: free).",
            "scale": "Drag a cube to stretch along that axis, or the centre to scale "
                     "evenly (Alt: no snapping).",
            "force": "Click a point on a body to apply a force there.",
            "torque": "Click a body to apply a torque.",
            "impulse": "Click a point on a body to add an impulse.",
        }
        if mode in TWO_POINT_KINDS:
            hint = f"Click the first end of the {mode} on a body or the ground."
        elif mode in ("pin", "weld"):
            hint = f"Click where the {mode} goes, on the first body (or the ground)."
        else:
            hint = hints.get(mode, "")
        if mode in TRANSFORM_TOOLS and not isinstance(self.scene.item(self.selected), Body):
            hint = "Click a body to show its handles. " + hint
        if mode in PLACE_TOOLS:
            hint += "  The flashing outlines show where it can go."
        self.status.emit(hint)
        self._update_targets()
        self._update_gizmo()

    def set_simulation(self, sim: Simulation | None) -> None:
        self.sim = sim
        self._drag = None
        self._pending = None
        self.rebuild()

    def set_selection(self, item_id: str) -> None:
        self.selected = item_id
        self._apply_selection_style()
        self._update_gizmo()
        self.plotter.render()

    def to_display(self, points) -> np.ndarray:
        """World points to display pixels (origin bottom left, device pixels)."""
        ren = self.plotter.renderer
        out = []
        for p in np.atleast_2d(np.asarray(points, float)):
            ren.SetWorldPoint(p[0], p[1], p[2], 1.0)
            ren.WorldToDisplay()
            out.append(ren.GetDisplayPoint()[:2])
        return np.array(out, float)

    def ray(self, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
        return self._ray(x, y)

    # ---- tool feedback

    def _gizmo_body(self) -> Body | None:
        if self.sim is not None or self.mode not in TRANSFORM_TOOLS:
            return None
        item = self.scene.item(self.selected) if self.selected else None
        return item if isinstance(item, Body) else None

    def _update_gizmo(self) -> None:
        b = self._gizmo_body()
        self.gizmo.set(self.mode if b is not None else None, b)

    def _valid_targets(self) -> list[str | None]:
        """Body ids (None: the ground) the current placement tool can be clicked on."""
        if self.sim is not None or self.mode not in PLACE_TOOLS:
            return []
        if self.mode in LOAD_KINDS:
            return [b.id for b in self.scene.bodies if not b.fixed]
        first = self._pending[0] if self._pending is not None else False
        targets: list[str | None] = [b.id for b in self.scene.bodies if b.id != first]
        if first is not None:  # one end must be on a body
            targets.append(None)
        return targets

    def _update_targets(self) -> None:
        """Rebuild the pulsing overlays on everything the current tool can go on."""
        p = self.plotter
        for actor in self._targets.values():
            p.remove_actor(actor, render=False)
        self._targets = {}
        self._hover_target = False
        self._hover_marker.visibility = False
        for target in self._valid_targets():
            if target is None:
                size = max(self.scene.settings.ground_size, 0.01)
                mesh = pv.Plane(center=(0, 0, 0.004), direction=(0, 0, 1), i_size=size,
                                j_size=size)
                matrix = np.eye(4)
            else:
                b = self.scene.body(target)
                padded = Body(name="", shape=b.shape, size=list(b.size))
                if b.shape == "box":
                    padded.size = [v + 2 * TARGET_PAD for v in b.size]
                else:
                    padded.size[0] += TARGET_PAD
                    padded.size[1] += 2 * TARGET_PAD
                mesh = body_mesh(padded)
                matrix = pose_matrix(b.position, b.matrix())
            actor = p.add_mesh(mesh, color=TARGET_COLOR, opacity=0.3, pickable=False,
                               lighting=False, reset_camera=False)
            actor.user_matrix = matrix
            self._targets[target] = actor
        if self._targets:
            self._pulse_phase = 0.0
            self._pulse.start()
            self._pulse_step()
        else:
            self._pulse.stop()
            p.render()

    def _pulse_step(self) -> None:
        self._pulse_phase += self._pulse.interval() / 1000
        wave = 0.5 + 0.5 * math.sin(2 * math.pi * 1.3 * self._pulse_phase)
        for target, actor in self._targets.items():
            if target == self._hover_target and self._hover_target is not False:
                opacity = 0.55
            else:
                opacity = (0.03 + 0.10 * wave) if target is None else (0.15 + 0.45 * wave)
            actor.prop.opacity = opacity
        self.plotter.render()

    def _on_hover(self, x: int, y: int) -> None:
        """Mouse moving with no button held: light up handles and placement targets."""
        if self.gizmo.handles:
            h, _ = self.gizmo.handle_at(x, y)
            if self.gizmo.set_hover(h):
                self.plotter.ren_win.SetCurrentCursor(VTK_CURSOR_HAND if h else
                                                      VTK_CURSOR_DEFAULT)
                self.plotter.render()
            return
        if not self._targets:
            return
        hit, item = self._pick(x, y)
        on_target = hit is not None and item in self._targets
        if on_target:
            size = 0.018 * max(0.5, self._scene_size) ** 0.5
            self._hover_marker.user_matrix = pose_matrix(hit, np.eye(3) * size)
        self._hover_marker.visibility = on_target
        target = item if on_target else False
        if target != self._hover_target:
            self._hover_target = target
            if on_target:
                what = {"spring": "an end of the spring", "rope": "an end of the rope",
                        "rod": "an end of the rod"}.get(self.mode, f"the {self.mode}")
                self.status.emit(f"Click to put {what} here, on "
                                 f"{self.scene.body_name(item)}.")
        if not self._pulse.isActive():
            self.plotter.render()

    def view_axis(self) -> list[float]:
        """The world axis closest to the viewing direction (pointing at the viewer)."""
        cam = self.plotter.camera
        d = np.asarray(cam.position) - np.asarray(cam.focal_point)
        i = int(np.argmax(np.abs(d)))
        axis = [0.0, 0.0, 0.0]
        axis[i] = 1.0 if d[i] > 0 else -1.0
        return axis

    # ---- building actors

    def rebuild(self) -> None:
        p = self.plotter
        for actor in [
            *self._body_actors.values(),
            *[a for group in self._att_actors.values() for a in group],
            *self._load_actors.values(),
            *self._reaction_actors.values(),
        ]:
            p.remove_actor(actor, render=False)
        if self._ground_actor is not None:
            for actor in self._ground_actor:
                p.remove_actor(actor, render=False)
        self._body_actors, self._att_actors, self._load_actors = {}, {}, {}
        self._reaction_actors, self._pick_map = {}, {}
        self._peaks = {"force": 0.0, "torque": 0.0}

        ground_on = self.scene.settings.ground
        size = max(self.scene.settings.ground_size, 0.01)
        plane = pv.Plane(center=(0, 0, 0), direction=(0, 0, 1), i_size=size, j_size=size)
        g = p.add_mesh(plane, color="#E9ECEF", opacity=1.0 if ground_on else 0.25,
                       lighting=False, reset_camera=False)
        half = size / 2
        step = grid_step(size)
        grid = p.add_mesh(_grid(half, step), color="#B8C0CC", line_width=1, pickable=False,
                          reset_camera=False)
        # from below, the plane is culled (see-through) and the grid fades: see _on_render_start
        g.prop.culling = "back"
        self._ground_actor = (g, grid)
        self._pick_map[id(g)] = None
        self._below_ground = None

        for b in self.scene.bodies:
            actor = p.add_mesh(
                body_mesh(b), color=b.color, smooth_shading=b.shape != "box",
                split_sharp_edges=True, specular=0.3, reset_camera=False,
            )
            self._body_actors[b.id] = actor
            self._pick_map[id(actor)] = b.id

        self._scene_size = 1.0
        if self.scene.bodies:
            pts = np.array([b.position for b in self.scene.bodies])
            reach = max(max(b.size[:2] if b.shape != "sphere" else [b.size[0]]) for b in self.scene.bodies)
            self._scene_size = max(0.5, float(np.linalg.norm(pts.max(0) - pts.min(0))) + reach)

        for a in self.scene.attachments:
            color = ATTACHMENT_COLORS.get(a.kind, "#333333")
            if a.kind == "pin":
                actors = [p.add_mesh(self._pin, color=color, pickable=False, reset_camera=False)]
            elif a.kind == "weld":
                actors = [p.add_mesh(self._cube, color=color, pickable=False, reset_camera=False)]
            else:
                mesh = self._spring if a.kind == "spring" else self._line
                width = {"spring": 3, "rope": 3, "rod": 6}[a.kind]
                actors = [p.add_mesh(mesh, color=color, line_width=width, pickable=False,
                                     render_lines_as_tubes=True, reset_camera=False)]
            self._att_actors[a.id] = actors
            if a.kind in ("pin", "weld") and self.sim is not None:
                self._reaction_actors[a.id] = p.add_mesh(
                    self._arrow, color=REACTION_COLOR, pickable=False, reset_camera=False
                )

        for ld in self.scene.loads:
            self._load_actors[ld.id] = p.add_mesh(
                self._arrow, color=LOAD_COLORS[ld.kind], pickable=False, reset_camera=False
            )
        self.update_poses()
        self._apply_selection_style()
        self._update_targets()
        self._update_gizmo()
        p.render()

    def update_poses(self, render: bool = False) -> None:
        """Move every actor to the current edit-mode or simulated pose."""
        sim, scene = self.sim, self.scene
        for b in scene.bodies:
            pos, rot = sim.body_pose(b.id) if sim else (b.position, b.matrix())
            self._body_actors[b.id].user_matrix = pose_matrix(pos, rot)

        readouts = sim.readouts() if sim else {}
        arrows_to_place: list[tuple] = []  # (actor, point, vector, "force" | "torque")
        for a in scene.attachments:
            actors = self._att_actors.get(a.id, [])
            r = readouts.get(a.id)
            broken = r is not None and r.broken
            for actor in actors:  # a rule broke it: it is gone
                actor.visibility = not broken
            arrow = self._reaction_actors.get(a.id)
            if broken:
                if arrow is not None:
                    arrow.visibility = False
                continue
            if a.kind in ("pin", "weld"):
                anchor = r.point if r is not None else scene.world_point(a.body_a, a.point_a)
                if a.kind == "pin":
                    axis = r.axis if r is not None else np.asarray(a.axis, float)
                    axis = axis / (np.linalg.norm(axis) or 1)
                    actors[0].user_matrix = segment_matrix(anchor - 0.07 * axis,
                                                           anchor + 0.07 * axis, 0.025)
                else:
                    actors[0].user_matrix = pose_matrix(anchor, np.eye(3) * 0.06)
                arrow = self._reaction_actors.get(a.id)
                if arrow is not None and r is not None:
                    arrows_to_place.append((arrow, r.point, r.force, "force"))
            else:
                if r is not None and r.ends is not None:
                    pa, pb = r.ends
                else:
                    pa = scene.world_point(a.body_a, a.point_a)
                    pb = scene.world_point(a.body_b, a.point_b)
                width = 0.03 if a.kind == "spring" else 1.0
                actors[0].user_matrix = segment_matrix(pa, pb, width)
                if a.kind == "rope" and r is not None:
                    taut = r.tension > 1e-6
                    actors[0].prop.color = ATTACHMENT_COLORS["rope"] if taut else "#D9C9A3"

        arrows = {}
        if sim is not None:
            arrows = {lid: (pt, vec) for lid, pt, vec in sim.load_arrows()}
        for ld in scene.loads:
            actor = self._load_actors[ld.id]
            if ld.id in arrows:
                pt, vec = arrows[ld.id]
            else:
                b = scene.body(ld.body)
                if b is None:
                    actor.visibility = False
                    continue
                try:
                    vec = LoadSignal(ld)(0.0)[0]
                    if not np.any(vec) and ld.uses_table():
                        # a table starting at zero: show where it is heading instead
                        vec = LoadSignal(ld)(float(ld.table[-1][0]))[0]
                except (ValueError, ArithmeticError, TypeError):
                    vec = np.zeros(3)
                if ld.frame == "body":
                    vec = b.matrix() @ vec
                if ld.kind == "impulse":
                    vec = vec / 0.05  # draw impulses as if spread over 50 ms
                pt = b.position if ld.kind == "torque" else b.to_world(ld.point)
            kind = "torque" if ld.kind == "torque" else "force"
            arrows_to_place.append((actor, pt, np.asarray(vec, float), kind))
        self._place_arrows(arrows_to_place)
        if render:
            self.plotter.render()

    def _place_arrows(self, arrows: list[tuple]) -> None:
        """Draw arrows at the fixed scale, or (scale 0) so the largest stays a readable length."""
        fixed = self.scene.settings.arrow_scale
        scales = {}
        for kind in ("force", "torque"):
            mags = [float(np.linalg.norm(v)) for *_, v, k in arrows if k == kind]
            self._peaks[kind] = max([self._peaks[kind], *mags])
            if fixed > 0:
                scales[kind] = fixed
            else:
                peak = self._peaks[kind]
                scales[kind] = 0.35 * self._scene_size / peak if peak > 1e-9 else 0.0
        for actor, point, vec, kind in arrows:
            self._place_arrow(actor, point, vec * scales[kind])
        parts = []
        for kind, unit in (("force", "N"), ("torque", "N·m")):
            if self._peaks[kind] > 1e-9 and scales[kind] > 0:
                parts.append(f"{1 / scales[kind]:.3g} {unit}")
        self.arrowScale.emit("Arrows: 1 m = " + " · ".join(parts) if parts else "")

    def _place_arrow(self, actor, point, vec) -> None:
        length = float(np.linalg.norm(vec))
        actor.visibility = length > 1e-4
        if length > 1e-4:
            width = min(0.04, max(0.01, 0.12 * length))
            point = np.asarray(point, float)
            actor.user_matrix = segment_matrix(point, point + vec, width)

    def _apply_selection_style(self) -> None:
        for bid, actor in self._body_actors.items():
            b = self.scene.body(bid)
            sel = bid == self.selected
            actor.prop.show_edges = sel or (b is not None and b.fixed)
            actor.prop.edge_color = SELECT_COLOR if sel else "#222222"
            actor.prop.line_width = 3 if sel else 1
        for aid, actors in self._att_actors.items():
            a = self.scene.item(aid)
            for actor in actors:
                actor.prop.color = SELECT_COLOR if aid == self.selected else ATTACHMENT_COLORS[a.kind]
        for lid, actor in self._load_actors.items():
            ld = self.scene.item(lid)
            actor.prop.color = SELECT_COLOR if lid == self.selected else LOAD_COLORS[ld.kind]

    def _set_marker(self, point) -> None:
        if self._marker is not None:
            self.plotter.remove_actor(self._marker, render=False)
            self._marker = None
        if point is not None:
            self._marker = self.plotter.add_mesh(
                pv.Sphere(radius=0.02, center=point), color=SELECT_COLOR, pickable=False,
                reset_camera=False,
            )
        self.plotter.render()

    # ---- picking

    def _pick(self, x: int, y: int):
        """Return (hit, item) where item is a body id or None for the ground."""
        if not self._picker.Pick(x, y, 0, self.plotter.renderer):
            return None, None
        actor = self._picker.GetActor()
        key = id(actor)
        if key not in self._pick_map:
            for a in [*self._body_actors.values(), self._ground_actor[0]]:
                if a == actor:
                    key = id(a)
                    break
            else:
                return None, None
        return np.array(self._picker.GetPickPosition()), self._pick_map[key]

    def _ray(self, x: int, y: int) -> tuple[np.ndarray, np.ndarray]:
        ren = self.plotter.renderer
        pts = []
        for z in (0.0, 1.0):
            ren.SetDisplayPoint(x, y, z)
            ren.DisplayToWorld()
            w = ren.GetWorldPoint()
            pts.append(np.array(w[:3]) / w[3])
        d = pts[1] - pts[0]
        return pts[0], d / np.linalg.norm(d)

    @staticmethod
    def _hit_plane(origin, direction, point, normal):
        denom = float(direction @ normal)
        if abs(denom) < 1e-9:
            return None
        t = float((point - origin) @ normal) / denom
        return origin + t * direction if t > 0 else None

    def _snap(self, v: float) -> float:
        g = self.scene.settings.grid
        modifiers = QApplication.keyboardModifiers()
        if g <= 0 or modifiers & Qt.KeyboardModifier.AltModifier:
            return v
        return round(v / g) * g

    # ---- mouse handling (called by _Style)

    def _on_press(self, x: int, y: int, shift: bool) -> bool:
        if self.gizmo.handles:
            handle, near = self.gizmo.handle_at(x, y)
            if handle is not None:
                self.gizmo.begin(handle, x, y, near, self.scene)
                self._drag = {"gizmo": True, "body": self.gizmo.body, "moved": False}
                return True
        hit, item = self._pick(x, y)
        if self.mode in ("rotate", "scale") and self.sim is None:
            if hit is None or item is None:
                return False
            self.itemClicked.emit(item)  # select it: its handles appear
            return True
        if self.sim is not None or self.mode in ("select", "move"):
            if hit is None or item is None:
                return False  # empty space or ground: rotate the camera
            self.itemClicked.emit(item)
            if self.sim is None:
                b = self.scene.body(item)
                self._drag = {
                    "body": b, "grab": hit, "start": np.array(b.position, float),
                    "vertical": shift, "moved": False,
                }
            return True

        if hit is None:
            return False
        if self.mode in ("force", "torque", "impulse"):
            if item is None:
                self.status.emit("Loads go on bodies, not the ground.")
                return True
            if item not in self._targets:
                self.status.emit(f"{self.scene.body_name(item)} is fixed in place, so a load "
                                 "on it does nothing. Untick 'Fixed in place' first.")
                return True
            self.loadRequested.emit(self.mode, item, hit)
            return True

        # attachments: two clicks
        if self._pending is None:
            self._pending = (item, hit)
            self._set_marker(hit)
            self._update_targets()  # the first body (or the ground) is no longer a target
            what = "the second end" if self.mode in TWO_POINT_KINDS else "the body to connect to"
            self.status.emit(f"Now click {what} (Esc cancels).")
            return True
        first, first_hit = self._pending
        self._pending = None
        self._set_marker(None)
        if first == item:
            self.status.emit("Both ends are on the same body; pick two different bodies.")
            return True
        self.attachmentRequested.emit(self.mode, first, first_hit, item, hit)
        return True

    def _on_drag(self, x: int, y: int) -> None:
        drag = self._drag
        if drag is None:
            return
        b: Body = drag["body"]
        if drag.get("gizmo"):
            free = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.AltModifier)
            if self.gizmo.move_to(x, y, self.scene, self._snap, free):
                drag["moved"] = True
                if self.gizmo.tool == "scale":
                    self._body_actors[b.id].GetMapper().SetInputData(body_mesh(b))
                self.update_poses(render=True)
                self.bodyDragged.emit(b.id)
                if self.gizmo.tool == "rotate":
                    self.status.emit(f"Turned {self.gizmo.drag.get('angle', 0):+.0f}°"
                                     " (Alt: free).")
            return
        origin, direction = self._ray(x, y)
        grab = drag["grab"]
        if drag["vertical"]:
            cam = np.asarray(self.plotter.camera.position) - grab
            normal = np.array([cam[0], cam[1], 0.0])
            if np.linalg.norm(normal) < 1e-9:
                return
            hit = self._hit_plane(origin, direction, grab, normal / np.linalg.norm(normal))
            if hit is None:
                return
            z = drag["start"][2] + hit[2] - grab[2]
            if self.scene.settings.ground:
                z = max(z, b.half_height())
            b.position[2] = self._snap(z)
        else:
            hit = self._hit_plane(origin, direction, grab, np.array([0, 0, 1.0]))
            if hit is None:
                return
            b.position[0] = self._snap(drag["start"][0] + hit[0] - grab[0])
            b.position[1] = self._snap(drag["start"][1] + hit[1] - grab[1])
        drag["moved"] = True
        self.update_poses(render=True)
        self.bodyDragged.emit(b.id)

    def _on_release(self) -> None:
        drag, self._drag = self._drag, None
        if drag is not None and drag.get("gizmo"):
            self.gizmo.end()
            self.plotter.render()
        if drag is not None and drag["moved"]:
            self.dragFinished.emit(drag["body"].id)

    def cancel_pending(self) -> None:
        if self._pending is not None:
            self._pending = None
            self._set_marker(None)
            self.set_mode(self.mode)  # also restores the targets
