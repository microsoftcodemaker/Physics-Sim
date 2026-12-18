"""3D view: draws the scene, picks surface points, drags, moves, turns and scales bodies."""

from __future__ import annotations

import math

import numpy as np
import pyvista as pv
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
from pyvistaqt import QtInteractor
from vtkmodules.vtkCommonCore import vtkCommand
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkRenderingCore import (
    vtkBillboardTextActor3D,
    vtkCellPicker,
    vtkRenderer,
    vtkTextActor,
)

from physics_sim.gizmo import Gizmo
from physics_sim.scene import (
    ATTACHMENT_KINDS,
    LOAD_KINDS,
    TWO_POINT_KINDS,
    Body,
    Scene,
    cross3,
    snap_points,
)
from physics_sim.simulation import LoadSignal, Simulation

TRANSFORM_TOOLS = ("move", "rotate", "scale")
PLACE_TOOLS = (*ATTACHMENT_KINDS, *LOAD_KINDS)
TARGET_COLOR = "#22D3EE"  # pulsing overlay on what the current tool can be put on
TARGET_PAD = 0.006  # m the overlay stands off the body's surface
SNAP_COLOR = "#0E7490"  # dots at the named points a tool snaps to
SNAP_PX = 10  # snap to a named point within this many (logical) pixels of the cursor

SELECT_COLOR = "#FFD400"
STOP_COLOR = "#E4572E"  # a joint's end stops and allowed range, when it is selected
ATTACHMENT_COLORS = {
    "pin": "#D62728",
    "slider": "#17808E",
    "ball": "#6B4FBB",
    "coupling": "#5D6D7E",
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
    y = cross3(helper, x)
    y /= np.linalg.norm(y)
    z = cross3(x, y)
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
    """The body's surface in its own frame. A group's parts are merged, each carrying its
    colour as point data "rgb"."""
    if b.is_group:
        meshes = []
        for part in b.parts:
            mesh = body_mesh(part).transform(
                pose_matrix(part.position, part.matrix()), inplace=False)
            rgb = (np.array(pv.Color(part.color).float_rgb) * 255).astype(np.uint8)
            mesh.point_data["rgb"] = np.tile(rgb, (mesh.n_points, 1))
            meshes.append(mesh)
        return pv.merge(meshes)
    if b.is_mesh:
        v = np.asarray(b.mesh_vertices, float)
        f = np.asarray(b.mesh_faces, int)
        return pv.PolyData(v, np.column_stack([np.full(len(f), 3), f]).ravel())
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


def _unit_dashes(n: int = 12) -> pv.PolyData:
    """n dashes along (0,0,0)-(1,0,0), each half of its slot."""
    pts, lines = [], []
    for i in range(n):
        a = i / n
        pts += [(a, 0, 0), (a + 0.5 / n, 0, 0)]
        lines += [2, 2 * i, 2 * i + 1]
    return pv.PolyData(np.array(pts, float), lines=np.array(lines))


def _unit_seam() -> pv.PolyData:
    """A short, thick ring in the xy plane (radius 1): a weld bead seen around a joint."""
    return pv.ParametricTorus(ringradius=1.0, crosssectionradius=0.14, u_res=48, v_res=16)


def _unit_support() -> tuple[pv.PolyData, pv.PolyData]:
    """The fixed-support symbol, lying flat on the ground (length 1 along x): a bar, and
    five hatch lines slanting away from it on the -y side."""
    bar = pv.Box(bounds=(-0.5, 0.5, -0.04, 0.04, 0.0, 0.03))
    pts, lines = [], []
    for i, x in enumerate(np.linspace(-0.4, 0.5, 5)):
        pts += [(x, -0.04, 0.002), (x - 0.16, -0.24, 0.002)]
        lines += [2, 2 * i, 2 * i + 1]
    return bar, pv.PolyData(np.array(pts, float), lines=np.array(lines))


def _unit_gear(teeth: int = 16) -> pv.PolyData:
    """A flat toothed ring of radius 1 about the z axis, for a coupling's ends."""
    ang = np.linspace(0, 2 * np.pi, teeth * 4, endpoint=False)
    r = np.where((np.arange(len(ang)) // 2) % 2 == 0, 1.0, 0.82)
    outer = np.column_stack([r * np.cos(ang), r * np.sin(ang), np.zeros_like(ang)])
    poly = pv.lines_from_points(np.vstack([outer, outer[:1]]))
    return poly.tube(radius=0.05, n_sides=8)


def _unit_turn_arrow() -> pv.PolyData:
    """A curved arrow round the z axis (radius 1) turning the right-handed (positive) way."""
    ang = np.radians(np.linspace(20, 290, 40))
    arc = pv.lines_from_points(np.column_stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)]))
    end = np.radians(290)
    tangent = np.array([-math.sin(end), math.cos(end), 0.0])
    tip = pv.Cone(center=np.array([math.cos(end), math.sin(end), 0.0]) + 0.17 * tangent,
                  direction=tangent, height=0.35, radius=0.17, resolution=16)
    return arc.tube(radius=0.06, n_sides=10).merge(tip.triangulate())


def line_through(b: Body, pos, rot, point, axis) -> tuple[float, float] | None:
    """Where the line point + t·axis is inside the body: (t_in, t_out), or None. For a
    group: from where it first enters a part to where it last leaves one."""
    if b.is_group:
        spans = []
        for part in b.parts:
            r = np.asarray(rot, float)
            span = line_through(part, np.asarray(pos, float) + r @ np.asarray(part.position),
                                r @ part.matrix(), point, axis)
            if span is not None:
                spans.append(span)
        if not spans:
            return None
        return min(lo for lo, _ in spans), max(hi for _, hi in spans)
    o = np.asarray(rot, float).T @ (np.asarray(point, float) - np.asarray(pos, float))
    d = np.asarray(rot, float).T @ np.asarray(axis, float)
    lo, hi = -math.inf, math.inf

    def clip(a: float, b_: float, c: float) -> tuple[float, float] | None:
        """t where a t² + b t + c <= 0."""
        if abs(a) < 1e-15:
            return (-math.inf, math.inf) if c <= 0 else None
        disc = b_ * b_ - 4 * a * c
        if disc < 0:
            return None
        r = math.sqrt(disc)
        return ((-b_ - r) / (2 * a), (-b_ + r) / (2 * a))

    if b.shape in ("box", "mesh"):  # a mesh: the box round it
        for i, h in enumerate(np.asarray(b.size, float) / 2):
            if abs(d[i]) < 1e-12:
                if abs(o[i]) > h:
                    return None
                continue
            t1, t2 = sorted(((-h - o[i]) / d[i], (h - o[i]) / d[i]))
            lo, hi = max(lo, t1), min(hi, t2)
    elif b.shape == "sphere":
        span = clip(d @ d, 2 * o @ d, o @ o - b.size[0] ** 2)
        if span is None:
            return None
        lo, hi = span
    else:
        r, h = float(b.size[0]), float(b.size[1]) / 2
        span = clip(d[0] ** 2 + d[1] ** 2, 2 * (o[0] * d[0] + o[1] * d[1]),
                    o[0] ** 2 + o[1] ** 2 - r * r)
        if span is None:
            return None
        lo, hi = span
        if abs(d[2]) < 1e-12:
            if abs(o[2]) > h:
                return None
        else:
            t1, t2 = sorted(((-h - o[2]) / d[2], (h - o[2]) / d[2]))
            lo, hi = max(lo, t1), min(hi, t2)
    return (lo, hi) if lo <= hi and math.isfinite(lo) and math.isfinite(hi) else None


def rotate_about(v, axis, angle: float) -> np.ndarray:
    """v turned by angle (rad) about the unit axis, right-handed (Rodrigues)."""
    v, k = np.asarray(v, float), np.asarray(axis, float)
    c, s = math.cos(angle), math.sin(angle)
    return v * c + cross3(k, v) * s + k * (k @ v) * (1 - c)


def turn_z_to(n) -> np.ndarray:
    """A rotation taking the z axis to unit vector n."""
    n = np.asarray(n, float)
    n = n / (np.linalg.norm(n) or 1.0)
    helper = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    x = cross3(helper, n)
    x /= np.linalg.norm(x)
    return np.column_stack([x, cross3(n, x), n])


def girth(b: Body, rot: np.ndarray, normal: np.ndarray) -> float:
    """Radius of the smallest circle about the body's centre line along normal that
    goes round its cross-section: what a seam around the body must clear."""
    n = normal / (np.linalg.norm(normal) or 1.0)
    if b.shape == "sphere":
        return float(b.size[0])
    if b.shape == "cylinder":
        axis = rot[:, 2]
        r, half = float(b.size[0]), float(b.size[1]) / 2
        # seen along n: a circle (end on) up to a rectangle half x r (side on)
        across = float(np.linalg.norm(cross3(axis, n)))
        return math.hypot(r, half * across)
    half = np.asarray(b.size, float) / 2
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    world = (rot @ (corners * half).T).T
    return float(np.max(np.linalg.norm(world - np.outer(world @ n, n), axis=1)))


def volume(b: Body) -> float:
    if b.is_mesh:
        from physics_sim.mesh import solid_properties

        return solid_properties(b.mesh_vertices, b.mesh_faces)[0]
    if b.is_group:
        return sum(volume(part) for part in b.parts)
    if b.shape == "box":
        return float(np.prod(b.size))
    if b.shape == "cylinder":
        return math.pi * b.size[0] ** 2 * b.size[1]
    return 4 / 3 * math.pi * b.size[0] ** 3


def body_radius(b: Body) -> float:
    """A typical half-size of a body, for sizing what is drawn on it."""
    if b.shape in ("box", "group", "mesh"):
        return float(sorted(b.size)[1]) / 2  # the middle side: a plate's width, not its thickness
    return float(b.size[0])


def footprint(b: Body) -> float:
    """How wide a body is seen from above."""
    if b.shape in ("box", "group", "mesh"):
        return float(max(b.size[0], b.size[1]))
    return 2 * float(b.size[0])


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
    """Trackball camera, except where the viewport claims the left button.

    Left-drag orbits (or drags what the viewport claims), right- and middle-drag pan,
    the wheel zooms. VTK's trackball would zoom on right-drag; observing the right
    button replaces that, because a style with observers for an event calls them
    instead of its own handler.
    """

    viewport: Viewport

    def setup(self, viewport: Viewport) -> None:
        self.viewport = viewport
        self._claimed = False
        self.AddObserver("LeftButtonPressEvent", self._press)
        self.AddObserver("LeftButtonReleaseEvent", self._release)
        self.AddObserver("MouseMoveEvent", self._move)
        self.AddObserver("RightButtonPressEvent", self._pan_press)
        self.AddObserver("RightButtonReleaseEvent", self._pan_release)

    def _pan_press(self, *_):
        # the same pan as the middle button: the scene follows the cursor. A click
        # without movement pans by nothing, so it does nothing.
        iren = self.GetInteractor()
        if self._claimed:
            return  # a left-button drag of the viewport's own is under way
        if self.GetState() != 0:
            self.StopState()  # e.g. an orbit left half-started by unbalanced clicks
        self.FindPokedRenderer(*iren.GetEventPosition())
        if self.GetCurrentRenderer() is not None:
            self.StartPan()

    def _pan_release(self, *_):
        if self.GetState() == 2:  # VTKIS_PAN
            self.EndPan()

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
    couplingRequested = Signal(str, str)  # joint a, joint b
    loadRequested = Signal(str, str, object)  # kind, body id, world point
    status = Signal(str)
    arrowScale = Signal(str)  # what one metre of arrow means

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(self)
        layout.addWidget(self.plotter.interactor)
        self._auto_render = self.plotter.render_timer.isActive()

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
        self._dashes = _unit_dashes()
        self._seam = _unit_seam()
        self._support_bar, self._support_hatch = _unit_support()
        self._links: dict[str, object] = {}  # dashed centre line of the selected weld
        self._turn_arrow = _unit_turn_arrow()
        self._gear = _unit_gear()
        self._ball = pv.Sphere(radius=1.0, theta_resolution=24, phi_resolution=16)
        # a cup round the +z side of the ball, open towards -z
        self._socket = pv.Sphere(radius=1.35, theta_resolution=32, phi_resolution=16,
                                 start_phi=0, end_phi=105)
        # per attachment: (actor, renderer, "always" | "selected"): marks and guides that
        # come and go with selection, and go when a rule breaks the attachment
        self._guides: dict[str, list[tuple]] = {}
        self._pin_anchors: dict[str, np.ndarray] = {}
        self._axle_spans: dict[str, list] = {}  # pin id -> where its axle crosses each body
        self._stops: dict[str, object] = {}  # attachment id -> its end stops drawing
        self._joint_targets: dict[str, object] = {}  # coupling tool: joint id -> its dot
        self._pin = pv.Cylinder(center=(0.5, 0, 0), direction=(1, 0, 0), radius=1, height=1)
        self._cube = pv.Cube()

        p = self.plotter
        p.set_background("#F4F5F7", top="#DCE3EC")
        # multi-sampling: as smooth as super-sampling here, without rendering 4x the pixels
        # (which is what made integrated graphics slow)
        p.enable_anti_aliasing("msaa", multi_samples=8)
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
        # guides drawn over the scene, never hidden inside bodies (selection lines, labels);
        # layer 1: above the scene, below the handles
        self.overlay = vtkRenderer()
        self.overlay.SetLayer(1)
        self.overlay.SetInteractive(0)
        self.overlay.SetActiveCamera(p.renderer.GetActiveCamera())
        p.ren_win.AddRenderer(self.overlay)
        self._snap_actors: list = []  # (renderer, actor) dots on the targets' snap points
        self._snap_label = vtkTextActor()
        tp = self._snap_label.GetTextProperty()
        tp.SetFontSize(round(13 * self.plotter.interactor.devicePixelRatioF()))
        tp.SetColor(0.06, 0.20, 0.27)
        tp.SetBackgroundColor(1, 1, 1)
        tp.SetBackgroundOpacity(0.85)
        tp.SetFrame(1)
        tp.SetFrameColor(0.05, 0.45, 0.56)
        self._snap_label.SetVisibility(0)
        self.overlay.AddViewProp(self._snap_label)
        self._exact: dict[tuple, np.ndarray] = {}  # (body, world point) -> exact local point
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
        self._take_axes_orienting(widget)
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

    def _take_axes_orienting(self, widget) -> None:
        """Turn the corner axes only when the view has turned, not before every frame.

        The widget re-orients itself before each render it draws, which marks its
        geometry changed and makes VTK rebuild it: about 3 ms a frame while running,
        with the camera still. Its observer is taken off here and run from
        _on_render_start when the camera or the window has changed. Should a VTK
        version not expose it, the widget keeps its own observer (just slower)."""
        self._axes_orient = None
        self._axes_view: tuple | None = None
        ren = widget.GetDefaultRenderer()
        if ren is None:
            return
        tags = [tag for tag in range(64)
                if ren.GetCommand(tag) is not None]
        if len(tags) != 1:  # not the one observer expected: leave the widget be
            return
        command = ren.GetCommand(tags[0])
        try:
            command.Execute(ren, vtkCommand.StartEvent, bytearray(8))
        except (TypeError, ValueError):
            return
        ren.RemoveObserver(tags[0])
        self._axes_orient = (command, ren)

    def _orient_axes(self) -> None:
        """Before a frame: turn the corner axes if the camera or the window changed."""
        if self._axes_orient is None:
            return
        cam = self.plotter.renderer.GetActiveCamera()
        view = (cam.GetPosition(), cam.GetFocalPoint(), cam.GetViewUp(),
                self.plotter.ren_win.GetSize())
        if view == self._axes_view:
            return
        self._axes_view = view
        command, ren = self._axes_orient
        command.Execute(ren, vtkCommand.StartEvent, bytearray(8))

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
        right = cross3(p["dir"], p["up"])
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
        self._place_anchor_dots()
        self._orient_axes()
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

    def frame_selected(self) -> None:
        """Centre the view on the selected item and fit it, keeping the view direction;
        with nothing selected, fit every body. Eases there like an axis click."""
        start = self._camera_state()
        box = self._item_bounds(self.selected) if self.selected else None
        if box is None:
            self._frame_bodies()
            end = self._camera_state()
        else:
            lo, hi = box
            radius = max(0.5 * float(np.linalg.norm(hi - lo)), 0.1)
            half_angle = math.radians(self.plotter.camera.GetViewAngle()) / 2
            # the item's bounding sphere fills about half the view's height
            end = dict(start, focal=(lo + hi) / 2, dist=radius / (0.5 * math.tan(half_angle)))
        self._animate_camera(start, end)

    def _item_bounds(self, item_id: str) -> tuple[np.ndarray, np.ndarray] | None:
        """World box (lo, hi) round what is drawn for an item: a body, or a joint, spring,
        coupling or load, falling back to the bodies it acts on."""
        actors = list(self._att_actors.get(item_id, []))
        if item_id in self._body_actors:
            actors = [self._body_actors[item_id]]
        boxes = [b for b in (a.GetBounds() for a in actors if a.GetVisibility())
                 if b[0] <= b[1] and np.all(np.isfinite(b))]
        if not boxes:
            item = self.scene.item(item_id)
            ids = [getattr(item, k, None) for k in ("body_a", "body_b", "body")]
            boxes = [self._body_actors[i].GetBounds() for i in ids if i in self._body_actors]
        if not boxes:
            return None
        b = np.array(boxes, float)
        return b[:, 0::2].min(axis=0), b[:, 1::2].max(axis=0)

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
        if mode == "coupling":
            hint = ("Click the first joint (a flashing dot on a pin or slider), then the one "
                    "it drives.")
        elif mode in TWO_POINT_KINDS:
            hint = f"Click the first end of the {mode} on a body or the ground."
        elif mode in ("pin", "weld", "slider", "ball"):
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

    def set_running(self, running: bool) -> None:
        """While running, every frame renders: pyvista's own refresh (5 times a second)
        would only draw the same picture again, about one render in ten."""
        timer = self.plotter.render_timer
        if running:
            timer.stop()
        elif self._auto_render and not timer.isActive():
            timer.start()

    def set_simulation(self, sim: Simulation | None) -> None:
        self.sim = sim
        self._drag = None
        self._pending = None
        self.rebuild()

    def set_selection(self, item_id: str) -> None:
        self.selected = item_id
        self.update_poses()  # a selected pin's guides are only placed while it is selected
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
        if b is not None and b.is_group and self.mode == "scale":
            self.status.emit(f"{b.name} is a group: ungroup it to resize its parts.")
            b = None
        elif b is not None and b.is_mesh and self.mode == "scale":
            self.status.emit(f"{b.name} is an imported mesh: set its scale when importing.")
            b = None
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
                if b.is_mesh:
                    grow = 1 + 2 * TARGET_PAD / max(min(b.size), 1e-3)
                    padded.mesh_vertices = [[x * grow for x in p] for p in b.mesh_vertices]
                    padded.mesh_faces = b.mesh_faces
                elif b.is_group:
                    padded.parts = []
                    for part in b.parts:
                        grown = Body(name="", shape=part.shape, size=list(part.size),
                                     position=part.position, rotation=part.rotation)
                        if part.shape == "box":
                            grown.size = [v + 2 * TARGET_PAD for v in part.size]
                        else:
                            grown.size[0] += TARGET_PAD
                            grown.size[1] += 2 * TARGET_PAD
                        padded.parts.append(grown)
                elif b.shape == "box":
                    padded.size = [v + 2 * TARGET_PAD for v in b.size]
                else:
                    padded.size[0] += TARGET_PAD
                    padded.size[1] += 2 * TARGET_PAD
                mesh = body_mesh(padded)
                mesh.point_data.clear()  # one flat colour, not the parts'
                matrix = pose_matrix(b.position, b.matrix())
            actor = p.add_mesh(mesh, color=TARGET_COLOR, opacity=0.3, pickable=False,
                               lighting=False, reset_camera=False)
            actor.user_matrix = matrix
            self._targets[target] = actor
        self._update_snap_dots()
        self._update_joint_targets()
        if self._targets or self._joint_targets:
            self._pulse_phase = 0.0
            self._pulse.start()
            self._pulse_step()
        else:
            self._pulse.stop()
            p.render()

    def _joints(self) -> list:
        return [a for a in self.scene.attachments if a.kind in ("pin", "slider")]

    def _joint_anchor(self, a) -> np.ndarray:
        r = self.sim.readouts().get(a.id) if self.sim is not None else None
        if r is not None:
            return np.asarray(r.point, float)
        return self.scene.world_point(a.body_a, a.point_a)

    def _update_joint_targets(self) -> None:
        """The coupling tool: a flashing dot on every joint it can link."""
        for actor in self._joint_targets.values():
            self.overlay.RemoveActor(actor)
        self._joint_targets = {}
        if self.sim is not None or self.mode != "coupling":
            return
        first = self._pending[0] if self._pending is not None else None
        for a in self._joints():
            if a.id == first:
                continue
            dot = self._overlay_actor(pv.PolyData(np.array([self._joint_anchor(a)])),
                                      TARGET_COLOR)
            dot.prop.point_size = 18
            dot.prop.render_points_as_spheres = True
            self._joint_targets[a.id] = dot

    def _joint_at(self, x: int, y: int) -> str | None:
        """The joint whose anchor is within 20 px of the cursor, nearest first."""
        if not self._joint_targets:
            return None
        ids = list(self._joint_targets)
        pts = self.to_display([self._joint_anchor(self.scene.item(i)) for i in ids])
        dist = np.linalg.norm(pts - np.array([x, y], float), axis=1)
        i = int(np.argmin(dist))
        return ids[i] if dist[i] <= 20 * self.plotter.interactor.devicePixelRatioF() else None

    def _update_snap_dots(self) -> None:
        """Dots on every target body's named points (none when no tool is active)."""
        for ren, actor in self._snap_actors:
            ren.RemoveActor(actor)
        self._snap_actors = []
        self._snap_label.SetVisibility(0)
        for target in self._targets:
            if target is None:
                continue
            b = self.scene.body(target)
            pad = TARGET_PAD + 0.003
            surface = [p + pad * p / np.linalg.norm(p) for name, p in snap_points(b)
                       if name != "Centre"]
            dots = self.plotter.add_mesh(
                pv.PolyData(np.array(surface)), color=SNAP_COLOR, point_size=9,
                render_points_as_spheres=True, pickable=False, lighting=False,
                reset_camera=False)
            dots.user_matrix = pose_matrix(b.position, b.matrix())
            self._snap_actors.append((self.plotter.renderer, dots))
            # the centre is inside the body: draw it over everything
            centre = self._overlay_actor(pv.PolyData(np.array([b.position], float)), SNAP_COLOR)
            centre.prop.point_size = 9
            centre.prop.render_points_as_spheres = True
            self._snap_actors.append((self.overlay, centre))

    def _snap_for(self, x: int, y: int, hit, item) -> dict | None:
        """The named point the cursor snaps to: the nearest within SNAP_PX pixels on a
        target body, preferring the body under the cursor. None with Alt held (free)."""
        if QApplication.keyboardModifiers() & Qt.KeyboardModifier.AltModifier:
            return None
        bodies = [t for t in self._targets if t is not None]
        if not bodies:
            return None
        radius = SNAP_PX * self.plotter.interactor.devicePixelRatioF()
        # over a body: only its own points (others are behind it); off every body: any
        # body's surface points, such as a corner on its outline
        order = [item] if item in bodies else bodies
        for bid in order:
            b = self.scene.body(bid)
            names, locals_, worlds = [], [], []
            for name, local in snap_points(b):
                if name == "Centre" and bid != item:
                    continue  # the centre only through the body under the cursor
                names.append(name)
                locals_.append(local)
                worlds.append(b.to_world(local))
            if not worlds:
                continue
            dist = np.linalg.norm(self.to_display(worlds) - np.array([x, y], float), axis=1)
            i = int(np.argmin(dist))
            if dist[i] <= radius:
                return {"body": bid, "name": names[i], "local": locals_[i],
                        "world": worlds[i]}
        return None

    def _show_snap_label(self, snap: dict | None) -> None:
        if snap is None:
            self._snap_label.SetVisibility(0)
            return
        x, y = self.to_display([snap["world"]])[0]
        dpr = self.plotter.interactor.devicePixelRatioF()
        self._snap_label.SetInput(f" {snap['name']} ")
        self._snap_label.SetDisplayPosition(int(x + 12 * dpr), int(y + 8 * dpr))
        self._snap_label.SetVisibility(1)

    def local_point(self, body_id: str | None, world) -> np.ndarray:
        """A clicked world point in the body's frame: exactly the named point if it was
        snapped to one, so a Top face centre is stored as exactly (0, 0, h/2)."""
        b = self.scene.body(body_id)
        if b is None:
            return np.asarray(world, float)
        key = (body_id, tuple(np.round(np.asarray(world, float), 12)))
        if key in self._exact:
            return self._exact[key].copy()
        return b.to_local(world)

    def _pulse_step(self) -> None:
        self._pulse_phase += self._pulse.interval() / 1000
        wave = 0.5 + 0.5 * math.sin(2 * math.pi * 1.3 * self._pulse_phase)
        for actor in self._joint_targets.values():
            actor.prop.opacity = 0.35 + 0.65 * wave
        for target, actor in self._targets.items():
            hover = self._hover_target[0] if self._hover_target is not False else False
            if target == hover and hover is not False:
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
        snap = self._snap_for(x, y, hit, item)
        if snap is not None:
            hit, item = snap["world"], snap["body"]
        self._show_snap_label(snap)
        on_target = hit is not None and item in self._targets
        if on_target:
            size = 0.018 * max(0.5, self._scene_size) ** 0.5 * (1.5 if snap else 1.0)
            self._hover_marker.user_matrix = pose_matrix(hit, np.eye(3) * size)
        self._hover_marker.visibility = on_target
        target = (item, snap["name"] if snap else None) if on_target else False
        if target != self._hover_target:
            self._hover_target = target
            if on_target:
                what = {"spring": "an end of the spring", "rope": "an end of the rope",
                        "rod": "an end of the rod"}.get(self.mode, f"the {self.mode}")
                where = f"at the {snap['name'].lower()} of" if snap else "here, on"
                self.status.emit(f"Click to put {what} {where} "
                                 f"{self.scene.body_name(item)} (Alt: anywhere).")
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
        """Redraw the whole scene, rendering once at the end: each actor added would
        otherwise render the whole view (dozens of renders per edit, and on Run)."""
        p = self.plotter
        was = p.suppress_rendering
        p.suppress_rendering = True
        try:
            self._rebuild()
        finally:
            p.suppress_rendering = was
        p.render()

    def _rebuild(self) -> None:
        p = self.plotter
        for group in self._att_actors.values():
            for actor in group:  # some are drawn over the scene
                self.overlay.RemoveActor(actor)
        for actor in [
            *self._body_actors.values(),
            *[a for group in self._att_actors.values() for a in group],
            *self._load_actors.values(),
            *self._reaction_actors.values(),
        ]:
            p.remove_actor(actor, render=False)
        for guides in self._guides.values():
            for actor, ren, _ in guides:
                ren.RemoveActor(actor)
        self._guides, self._links, self._pin_anchors, self._stops = {}, {}, {}, {}
        self._axle_spans = {}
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
            colours = {"scalars": "rgb", "rgb": True} if b.is_group else {"color": b.color}
            actor = p.add_mesh(
                body_mesh(b), smooth_shading=b.shape != "box", split_sharp_edges=True,
                specular=0.3, reset_camera=False, **colours,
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
                # an axle: a rod through both bodies, a disc where it leaves each body,
                # a dot at the anchor; when selected, the positive turn and the distances
                # from the anchor to each body's centre of mass
                actors = [p.add_mesh(self._pin, color=color, pickable=False, reset_camera=False)
                          for _ in range(3)]
                ring = self._overlay_actor(pv.PolyData(np.zeros((1, 3))), "#1F2937")
                ring.prop.point_size = 13
                ring.prop.render_points_as_spheres = True
                dot = self._overlay_actor(pv.PolyData(np.zeros((1, 3))), "#FFFFFF")
                dot.prop.point_size = 7
                dot.prop.render_points_as_spheres = True
                turn = p.add_mesh(self._turn_arrow, color=SELECT_COLOR, pickable=False,
                                  reset_camera=False)
                guides = [(ring, self.overlay, "always"), (dot, self.overlay, "always"),
                          (turn, p.renderer, "selected")]
                for _ in [i for i in (a.body_a, a.body_b) if i is not None]:
                    guides.append((self._overlay_actor(self._dashes, SELECT_COLOR, 2),
                                   self.overlay, "selected"))
                    guides.append((self._label3d(), self.overlay, "selected"))
                self._guides[a.id] = guides
            elif a.kind == "ball":
                # a ball in a socket: the cup sits on body A, open towards body B
                actors = [p.add_mesh(self._ball, color=color, smooth_shading=True, specular=0.5,
                                     pickable=False, reset_camera=False),
                          p.add_mesh(self._socket, color=color, smooth_shading=True,
                                     opacity=0.55, pickable=False, reset_camera=False)]
            elif a.kind == "slider":
                # a rail along the axis through the point on A, and a carriage on it
                actors = [p.add_mesh(self._pin, color=color, pickable=False, reset_camera=False),
                          p.add_mesh(self._cube, color=color, smooth_shading=False,
                                     specular=0.3, pickable=False, reset_camera=False)]
            elif a.kind == "weld":
                if self._weld_to_ground(a):
                    # the engineering fixed support: a bar on the ground, hatched, and a
                    # leader up to the weld point when it is above the ground
                    actors = [
                        p.add_mesh(self._support_bar, color=color, pickable=False,
                                   reset_camera=False),
                        p.add_mesh(self._support_hatch, color=color, line_width=3,
                                   render_lines_as_tubes=True, pickable=False,
                                   reset_camera=False),
                        p.add_mesh(self._line, color=color, line_width=2, pickable=False,
                                   reset_camera=False),
                    ]
                else:  # a weld seam ringing the joint between the two bodies
                    actors = [p.add_mesh(self._seam, color=color, smooth_shading=True,
                                         specular=0.4, pickable=False, reset_camera=False)]
                self._links[a.id] = self._overlay_actor(self._dashes, SELECT_COLOR, 3)
                self._guides[a.id] = [(self._links[a.id], self.overlay, "selected")]
            else:
                mesh = self._spring if a.kind == "spring" else self._line
                width = {"spring": 3, "rope": 3, "rod": 6}[a.kind]
                actors = [p.add_mesh(mesh, color=color, line_width=width, pickable=False,
                                     render_lines_as_tubes=True, reset_camera=False)]
            self._att_actors[a.id] = actors
            if a.kind in ("pin", "slider") and a.limited():
                stops = self._overlay_actor(pv.PolyData(np.zeros((1, 3))), STOP_COLOR, 4)
                self._stops[a.id] = stops
                self._guides.setdefault(a.id, []).append((stops, self.overlay, "selected"))
            if a.kind in ("pin", "weld", "slider", "ball") and self.sim is not None:
                self._reaction_actors[a.id] = p.add_mesh(
                    self._arrow, color=REACTION_COLOR, pickable=False, reset_camera=False
                )

        for cp in self.scene.couplings:
            # drawn over the scene: the joints it links are usually inside bodies
            color = ATTACHMENT_COLORS["coupling"]
            actors = [self._overlay_actor(self._dashes, color, 4)]
            for _ in (cp.joint_a, cp.joint_b):  # a toothed ring round each pin's axis
                actors.append(self._overlay_actor(self._gear, color))
            self._att_actors[cp.id] = actors

        for ld in self.scene.loads:
            self._load_actors[ld.id] = p.add_mesh(
                self._arrow, color=LOAD_COLORS[ld.kind], pickable=False, reset_camera=False
            )
        self.update_poses()
        self._apply_selection_style()
        self._update_targets()
        self._update_gizmo()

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
            if a.kind == "slider":
                if r is not None and r.ends is not None:
                    rail, carriage = r.ends
                else:
                    rail = carriage = scene.world_point(a.body_a, a.point_a)
                axis = r.axis if r is not None else np.asarray(a.axis, float)
                axis = axis / (np.linalg.norm(axis) or 1)
                self._pose_slider(a, actors, np.asarray(rail, float),
                                  np.asarray(carriage, float), axis)
                if a.id in self._stops and a.id == self.selected:  # shown only then
                    self._pose_slider_stops(a, np.asarray(rail, float), axis)
                if arrow is not None and r is not None:
                    arrows_to_place.append((arrow, r.point, r.force, "force"))
            elif a.kind in ("pin", "weld", "ball"):
                anchor = r.point if r is not None else scene.world_point(a.body_a, a.point_a)
                if a.kind == "ball":
                    self._pose_ball(a, actors, np.asarray(anchor, float))
                elif a.kind == "pin":
                    axis = r.axis if r is not None else np.asarray(a.axis, float)
                    axis = axis / (np.linalg.norm(axis) or 1)
                    self._pose_pin(a, actors, anchor, axis)
                    if a.id in self._stops and a.id == self.selected:  # shown only then
                        self._pose_pin_stops(a, np.asarray(anchor, float), axis,
                                             r.angle if r is not None else 0.0)
                else:
                    self._pose_weld(a, actors, anchor)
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

        for cp in scene.couplings:
            self._pose_coupling(cp, readouts)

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
        self._show_guides()
        if render:
            self.plotter.render()

    # ---- welds

    def _overlay_actor(self, mesh: pv.PolyData, color: str, line_width: float = 2.0):
        """An actor drawn on top of the scene (see self.overlay)."""
        actor = pv.Actor(mapper=pv.DataSetMapper(mesh))
        actor.prop.color = color
        actor.prop.line_width = line_width
        actor.prop.lighting = False
        actor.SetPickable(False)
        self.overlay.AddActor(actor)
        return actor

    def _weld_to_ground(self, a) -> bool:
        return a.body_a is None or a.body_b is None

    def _pose(self, body_id: str) -> tuple[np.ndarray, np.ndarray]:
        """A body's position and rotation now (simulated, or as edited)."""
        if self.sim is not None:
            return self.sim.body_pose(body_id)
        b = self.scene.body(body_id)
        return np.asarray(b.position, float), b.matrix()

    def _weld_ends(self, a) -> tuple[np.ndarray, np.ndarray | None]:
        """(centre of the welded body, centre of the other one, or None for the ground)."""
        ids = [i for i in (a.body_a, a.body_b) if i is not None]
        first = self._pose(ids[0])[0]
        return first, (self._pose(ids[1])[0] if len(ids) > 1 else None)

    def _pose_weld(self, a, actors, anchor) -> None:
        bodies = [self.scene.body(i) for i in (a.body_a, a.body_b) if i is not None]
        c1, c2 = self._weld_ends(a)
        link = self._links.get(a.id)
        if c2 is None:
            # fixed support: on the ground right under the point (at the point if there is
            # no ground), wider than the body so it shows around it, hatched on the side
            # facing the camera
            ground = self.scene.settings.ground
            z0 = 0.0 if ground else float(anchor[2])
            size = min(2.0, max(0.15, 1.8 * footprint(bodies[0])))
            base = np.array([anchor[0], anchor[1], z0 + 0.002])
            cam = self.plotter.camera
            look = np.asarray(cam.position, float) - base
            turn = math.atan2(look[1], look[0]) + math.pi / 2  # local -y toward the camera
            c, s_ = math.cos(turn), math.sin(turn)
            m = np.eye(4)
            m[:3, :3] = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) * size
            m[:3, 3] = base
            actors[0].user_matrix = m
            actors[1].user_matrix = m
            high = float(anchor[2]) - z0 > 0.01
            actors[2].visibility = high
            if high:
                actors[2].user_matrix = segment_matrix(base, anchor, 1.0)
            if link is not None:
                link.user_matrix = segment_matrix(c1, base, 1.0)
            return
        # a seam ring round the smaller body where it meets the other, flat in the plane
        # where they meet. Its axis runs from the weld point to the smaller body's centre
        # (for bodies joined face to face that is the line between their centres, square
        # to the joint); its size clears the smaller body's cross-section.
        small = min(bodies, key=volume)
        centre, rot = self._pose(small.id)
        normal = centre - np.asarray(anchor, float)
        if np.linalg.norm(normal) < 1e-6:
            normal = c2 - c1
        if np.linalg.norm(normal) < 1e-9:
            normal = np.array([0.0, 0.0, 1.0])
        normal = normal / np.linalg.norm(normal)
        radius = min(0.6, max(0.012, 1.06 * girth(small, rot, normal)))
        actors[0].user_matrix = pose_matrix(anchor, turn_z_to(normal) * radius)
        if link is not None:
            link.user_matrix = segment_matrix(c1, c2, 1.0)

    def _label3d(self):
        """A text label that faces the camera, drawn over the scene."""
        label = vtkBillboardTextActor3D()
        tp = label.GetTextProperty()
        tp.SetFontSize(round(13 * self.plotter.interactor.devicePixelRatioF()))
        tp.SetColor(0.12, 0.12, 0.12)
        tp.SetBackgroundColor(1.0, 0.92, 0.55)
        tp.SetBackgroundOpacity(0.9)
        tp.SetJustificationToCentered()
        label.SetPickable(False)
        self.overlay.AddActor(label)
        return label

    def _pose_pin(self, a, actors, anchor, axis) -> None:
        """Lay the axle along the axis through both bodies; discs where it leaves each."""
        anchor = np.asarray(anchor, float)
        ids = [i for i in (a.body_a, a.body_b) if i is not None]
        bodies = [self.scene.body(i) for i in ids]
        # where the axle enters and leaves each body: distances along a line fixed in the
        # bodies, so while running they are worked out once
        spans = self._axle_spans.get(a.id) if self.sim is not None else None
        if spans is None:
            spans = []
            for b in bodies:
                pos, rot = self._pose(b.id)
                spans.append(line_through(b, pos, rot, anchor, axis))
            if self.sim is not None:
                self._axle_spans[a.id] = spans
        disc = min(0.06, max(0.008, 0.3 * min(body_radius(b) for b in bodies)))
        found = [s_ for s_ in spans if s_ is not None]
        if found:
            lo = min(0.0, *(s_[0] for s_ in found))
            hi = max(0.0, *(s_[1] for s_ in found))
            over = 0.02 + 0.06 * (hi - lo)
            lo, hi = lo - over, hi + over
        else:
            lo, hi = -3 * disc, 3 * disc
        actors[0].user_matrix = segment_matrix(anchor + lo * axis, anchor + hi * axis,
                                               0.35 * disc)
        mids = [0.5 * (s_[0] + s_[1]) if s_ else 0.0 for s_ in spans]
        for k in range(2):
            span = spans[k] if k < len(spans) else None
            if span is None:
                actors[1 + k].visibility = False
                continue
            other = mids[1 - k] if len(spans) > 1 else 0.0
            t = span[0] if abs(span[0] - other) > abs(span[1] - other) else span[1]
            if len(spans) == 1 and abs(abs(span[0]) - abs(span[1])) < 1e-9:
                t = span[1]  # anchor in the middle: the +axis side
            centre = anchor + t * axis
            thick = 0.25 * disc
            actors[1 + k].user_matrix = segment_matrix(centre - 0.5 * thick * axis,
                                                       centre + 0.5 * thick * axis, disc)
        guides = self._guides.get(a.id, [])
        if not guides:
            return
        self._pin_anchors[a.id] = anchor
        self._place_anchor_dots(a.id)
        if a.id != self.selected:
            return  # its guides are hidden: placed when it is selected
        # the turn arrow at the end of the axle nearer the camera; it always shows the
        # positive (right-handed) turn about +axis
        cam = np.asarray(self.plotter.camera.position, float)
        ends = [anchor + (hi + 1.2 * disc) * axis, anchor + (lo - 1.2 * disc) * axis]
        near = min(ends, key=lambda e: float(np.linalg.norm(e - cam)))
        guides[2][0].user_matrix = pose_matrix(near, turn_z_to(axis) * 2.2 * disc)
        for k, bid in enumerate(ids):
            centre = self._mass_centre(bid)
            line, label = guides[3 + 2 * k][0], guides[4 + 2 * k][0]
            line.user_matrix = segment_matrix(anchor, centre, 1.0)
            label.SetPosition(*centre)  # at the body's end: clear of the anchor dot
            name = self.scene.body(bid).name
            label.SetInput(f" {name}: {np.linalg.norm(centre - anchor):.3f} m ")

    def _place_anchor_dots(self, only: str | None = None) -> None:
        """Each pin's dot (or just one's): a dark ring with a white centre, the centre
        drawn a hair nearer the camera so it shows on top (both are over the scene)."""
        cam = np.asarray(self.plotter.camera.position, float)
        anchors = (self._pin_anchors.items() if only is None
                   else [(only, self._pin_anchors[only])])
        for aid, anchor in anchors:
            guides = self._guides.get(aid)
            if not guides:
                continue
            guides[0][0].SetPosition(*anchor)
            guides[1][0].SetPosition(*(anchor + 0.01 * (cam - anchor)))

    def _pose_slider(self, a, actors, rail, carriage, axis) -> None:
        """The rail through the point on A, long enough for A and the travel so far, and
        the carriage where B is on it."""
        b = self.scene.body(a.body_b) or self.scene.body(a.body_a)
        size = min(0.15, max(0.02, 0.6 * body_radius(b)))
        half = max(0.3, 4 * size)
        body_a = self.scene.body(a.body_a)
        if body_a is not None:
            pos, rot = self._pose(body_a.id)
            span = line_through(body_a, pos, rot, rail, axis)
            if span is not None:
                half = max(half, abs(span[0]), abs(span[1]))
        half = max(half, abs(float((carriage - rail) @ axis)) + 2 * size,
                   *(abs(v) + size for v in (a.limit_lo, a.limit_hi) if v is not None))
        actors[0].user_matrix = segment_matrix(rail - half * axis, rail + half * axis,
                                               0.18 * size)
        actors[1].user_matrix = pose_matrix(carriage, turn_z_to(axis) @ np.diag([size, size,
                                                                                1.5 * size]))

    def _pose_ball(self, a, actors, anchor) -> None:
        """The ball at the anchor; its cup turned to face body A (down for the ground)."""
        bodies = [self.scene.body(i) for i in (a.body_a, a.body_b) if i is not None]
        size = min(0.08, max(0.015 * max(1.0, self._scene_size) ** 0.5,
                             0.45 * min(body_radius(b) for b in bodies)))
        if a.body_a is not None:
            towards = self._pose(a.body_a)[0] - anchor
        else:
            towards = np.array([0.0, 0.0, -1.0])
        if np.linalg.norm(towards) < 1e-9 and a.body_b is not None:
            towards = anchor - self._pose(a.body_b)[0]
        if np.linalg.norm(towards) < 1e-9:
            towards = np.array([0.0, 0.0, -1.0])
        actors[0].user_matrix = pose_matrix(anchor, np.eye(3) * size)
        actors[1].user_matrix = pose_matrix(anchor, turn_z_to(towards) * size)

    def _pose_coupling(self, cp, readouts) -> None:
        """A bar between the two joints and a toothed ring round each pin's axis."""
        actors = self._att_actors.get(cp.id, [])
        joints = [self.scene.item(cp.joint_a), self.scene.item(cp.joint_b)]
        gone = (self.sim is not None and cp.id in self.sim.broken) or None in joints
        for actor in actors:
            actor.visibility = not gone
        if gone:
            return
        ends = []
        for k, j in enumerate(joints):
            r = readouts.get(j.id)
            point = self._joint_anchor(j)
            axis = np.asarray(r.axis if r is not None else j.axis, float)
            axis = axis / (np.linalg.norm(axis) or 1.0)
            ends.append(point)
            ring = actors[1 + k]
            ring.visibility = j.kind == "pin"
            if j.kind == "pin":
                bodies = [self.scene.body(i) for i in (j.body_a, j.body_b) if i is not None]
                size = min(0.12, max(0.03, 0.8 * min(body_radius(b) for b in bodies)))
                ring.user_matrix = pose_matrix(point, turn_z_to(axis) * size)
        actors[0].user_matrix = segment_matrix(ends[0], ends[1], 1.0)

    def _pose_pin_stops(self, a, anchor, axis, angle) -> None:
        """An arc over the angles the pin may reach, with a tick at each stop."""
        b1 = self.scene.body(a.body_b) or self.scene.body(a.body_a)
        if self.sim is not None:
            c = next((c for c in self.sim._constraints if c.attachment.id == a.id), None)
            if c is not None:
                b1 = self.scene.body(c.body1)
        arm = self._pose(b1.id)[0] - anchor
        arm = arm - (arm @ axis) * axis
        if np.linalg.norm(arm) < 1e-6:
            arm = turn_z_to(axis)[:, 0]
        radius = min(0.5, max(0.06, 0.8 * float(np.linalg.norm(arm))))
        start = rotate_about(arm / np.linalg.norm(arm), axis, -math.radians(angle))
        lo, hi = a.limit_lo, a.limit_hi
        if lo is None:
            lo = hi - 300.0
        if hi is None:
            hi = lo + 300.0
        hi = max(hi, lo)
        angles = np.radians(np.linspace(lo, hi, max(2, int(abs(hi - lo) / 3) + 2)))
        pts = [anchor + radius * rotate_about(start, axis, t) for t in angles]
        lines = [len(pts), *range(len(pts))]
        for stop in (a.limit_lo, a.limit_hi):
            if stop is None:
                continue
            d = rotate_about(start, axis, math.radians(stop))
            lines += [2, len(pts), len(pts) + 1]
            pts += [anchor + 0.6 * radius * d, anchor + 1.25 * radius * d]
        self._stops[a.id].mapper.SetInputData(pv.PolyData(np.array(pts), lines=np.array(lines)))

    def _pose_slider_stops(self, a, rail, axis) -> None:
        """A bar across the rail at each end stop."""
        b = self.scene.body(a.body_b) or self.scene.body(a.body_a)
        size = min(0.15, max(0.02, 0.6 * body_radius(b)))
        across = turn_z_to(axis)
        pts, lines = [], []
        for stop in (a.limit_lo, a.limit_hi):
            if stop is None:
                continue
            centre = rail + stop * axis
            for v in (across[:, 0], across[:, 1]):
                lines += [2, len(pts), len(pts) + 1]
                pts += [centre - 1.6 * size * v, centre + 1.6 * size * v]
        if pts:
            self._stops[a.id].mapper.SetInputData(
                pv.PolyData(np.array(pts), lines=np.array(lines)))

    def _mass_centre(self, body_id: str) -> np.ndarray:
        """A body's centre of mass (its centre: bodies are uniform)."""
        return self._pose(body_id)[0]

    def _welded_to_selection(self) -> set[str]:
        """The bodies the selected weld holds together (empty unless a weld is selected)."""
        a = self.scene.item(self.selected) if self.selected else None
        if getattr(a, "kind", None) != "weld" or not hasattr(a, "body_a"):
            return set()
        return {i for i in (a.body_a, a.body_b) if i is not None}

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
        pair = self._welded_to_selection()
        for bid, actor in self._body_actors.items():
            b = self.scene.body(bid)
            sel = bid == self.selected or bid in pair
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
        self._show_guides()

    def _show_guides(self) -> None:
        broken = self.sim.broken if self.sim is not None else set()
        for aid, guides in self._guides.items():
            for actor, _, when in guides:
                on = aid not in broken and (when == "always" or aid == self.selected)
                actor.SetVisibility(int(on))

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

        if self.mode == "coupling":
            joint = self._joint_at(x, y)
            if joint is None:
                self.status.emit("Click a pin or slider: the flashing dots mark them.")
                return True
            if self._pending is None:
                self._pending = (joint, None)
                self._set_marker(self._joint_anchor(self.scene.item(joint)))
                self._update_targets()
                self.status.emit(f"Now click the joint {self.scene.item(joint).name} drives "
                                 "(Esc cancels).")
                return True
            first = self._pending[0]
            self._pending = None
            self._set_marker(None)
            self.couplingRequested.emit(first, joint)
            return True
        if self.mode in PLACE_TOOLS:
            snap = self._snap_for(x, y, hit, item)
            if snap is not None:
                hit, item = snap["world"], snap["body"]
                self._exact[(item, tuple(np.round(hit, 12)))] = snap["local"]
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
        if self._pending is not None or self.mode == "coupling":
            self._pending = None
            self._set_marker(None)
            self.set_mode(self.mode)  # also restores the targets
