"""Move, rotate and scale handles drawn on top of the selected body.

The handles live in their own renderer layer so bodies never hide them, keep a
constant size on screen, and are picked in screen space (distance in pixels to each
handle's outline), which stays reliable for thin lines seen at any angle.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper, vtkRenderer

from physics_sim.scene import Body, matrix_to_euler_xyz

AXIS_RGB = ((0.86, 0.24, 0.20), (0.18, 0.62, 0.25), (0.16, 0.40, 0.86))
HOVER_RGB = (1.0, 0.83, 0.0)
NEUTRAL_RGB = (0.78, 0.80, 0.84)
SIZE_PX = 110  # handle length on screen, in device-independent pixels
PICK_PX = 9
ROTATE_SNAP_DEG = 15.0
SCALE_SNAP = 0.01  # m


def rotation_matrix(axis, angle: float) -> np.ndarray:
    """Rotation by angle (radians) about a unit axis."""
    x, y, z = np.asarray(axis, float) / (np.linalg.norm(axis) or 1.0)
    c, s, k = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return np.array([
        [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
        [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
        [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
    ])


def _basis(i: int) -> np.ndarray:
    """Columns: axis i, then the next two axes in cyclic order (right-handed)."""
    e = np.eye(3)
    return np.column_stack([e[i], e[(i + 1) % 3], e[(i + 2) % 3]])


def _circle(radius: float, n: int = 96) -> np.ndarray:
    """Points of a circle in the local y-z plane (normal along x)."""
    a = np.linspace(0, 2 * math.pi, n + 1)
    return np.column_stack([np.zeros_like(a), radius * np.cos(a), radius * np.sin(a)])


def _ring_mesh(radius: float, tube: float) -> pv.PolyData:
    return pv.Spline(_circle(radius), 97).tube(radius=tube, n_sides=10)


def _seg_dist(p, a, b) -> float:
    ab = b - a
    t = float(np.clip((p - a) @ ab / (ab @ ab or 1.0), 0, 1))
    return float(np.linalg.norm(p - (a + t * ab)))


def _inside(p, poly) -> bool:
    """Point in convex polygon (either winding)."""
    signs = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=True):
        signs.append((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
    return all(s >= 0 for s in signs) or all(s <= 0 for s in signs)


def line_param(origin, direction, point, axis) -> float | None:
    """Parameter s of the point on point + s*axis closest to the ray (unit vectors)."""
    w0 = np.asarray(point) - np.asarray(origin)
    b = float(axis @ direction)
    denom = 1 - b * b
    if denom < 1e-4:
        return None  # looking straight down the axis
    return (b * float(direction @ w0) - float(axis @ w0)) / denom


class _Handle:
    def __init__(self, kind: str, i: int, color, actors: list[vtkActor]):
        self.kind, self.i, self.color, self.actors = kind, i, color, actors

    def paint(self, rgb) -> None:
        for a in self.actors:
            a.GetProperty().SetColor(*rgb)


class Gizmo:
    """Handles for one tool ("move", "rotate" or "scale") on one body."""

    def __init__(self, viewport):
        self.vp = viewport
        self.renderer = vtkRenderer()
        self.renderer.SetLayer(2)
        self.renderer.SetInteractive(0)
        rw = viewport.plotter.ren_win
        rw.SetNumberOfLayers(max(3, rw.GetNumberOfLayers()))
        rw.AddRenderer(self.renderer)
        self.renderer.SetActiveCamera(viewport.plotter.renderer.GetActiveCamera())
        self.tool: str | None = None
        self.body: Body | None = None
        self.handles: list[_Handle] = []
        self.hover: _Handle | None = None
        self.drag: dict | None = None
        self.scale = 1.0  # world size of the handles this frame
        self.frame = np.eye(3)
        self.center = np.zeros(3)

    # ---- building

    def _actor(self, mesh: pv.PolyData, rgb, opacity: float = 1.0) -> vtkActor:
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(mesh)
        mapper.ScalarVisibilityOff()
        actor = vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*rgb)
        prop.SetOpacity(opacity)
        prop.LightingOff()
        actor.PickableOff()
        self.renderer.AddActor(actor)
        return actor

    def set(self, tool: str | None, body: Body | None) -> None:
        """Show handles for tool on body, or nothing when either is None."""
        if tool == self.tool and body is self.body and self.handles:
            return
        self.renderer.RemoveAllViewProps()
        self.handles, self.hover, self.drag = [], None, None
        self.tool, self.body = tool, body
        if tool is None or body is None:
            return
        add = self.handles.append
        for i, rgb in enumerate(AXIS_RGB):
            m = _basis(i)
            if tool == "move":
                shaft = pv.Cylinder(center=(0.47, 0, 0), direction=(1, 0, 0), radius=0.013,
                                    height=0.82, resolution=12)
                cone = pv.Cone(center=(0.92, 0, 0), direction=(1, 0, 0), height=0.17,
                               radius=0.055, resolution=24)
                add(_Handle("axis", i, rgb, [self._actor(_rot(shaft, m), rgb),
                                              self._actor(_rot(cone, m), rgb)]))
            elif tool == "rotate":
                add(_Handle("ring", i, rgb, [self._actor(_rot(_ring_mesh(1.0, 0.012), m), rgb)]))
            elif tool == "scale":
                shaft = pv.Cylinder(center=(0.44, 0, 0), direction=(1, 0, 0), radius=0.013,
                                    height=0.76, resolution=12)
                cube = pv.Cube(center=(0.9, 0, 0), x_length=0.11, y_length=0.11, z_length=0.11)
                add(_Handle("axis", i, rgb, [self._actor(_rot(shaft, m), rgb),
                                              self._actor(_rot(cube, m), rgb)]))
        if tool == "move":
            for i, rgb in enumerate(AXIS_RGB):
                quad = pv.Plane(center=(0, 0.23, 0.23), direction=(1, 0, 0), i_size=0.17,
                                j_size=0.17)
                add(_Handle("plane", i, rgb, [self._actor(_rot(quad, _basis(i)), rgb, 0.45)]))
        elif tool == "rotate":
            ring = pv.Spline(_circle(1.18), 97).tube(radius=0.009, n_sides=8)
            add(_Handle("view", 0, NEUTRAL_RGB, [self._actor(ring, NEUTRAL_RGB)]))
        elif tool == "scale":
            cube = pv.Cube(x_length=0.15, y_length=0.15, z_length=0.15)
            add(_Handle("uniform", 0, NEUTRAL_RGB, [self._actor(cube, NEUTRAL_RGB)]))

    # ---- placing (every frame, so the handles keep their size on screen)

    def _px_per_world(self) -> float:
        ren = self.vp.plotter.renderer
        cam = ren.GetActiveCamera()
        h = max(1, ren.GetSize()[1])
        if cam.GetParallelProjection():
            return h / (2 * cam.GetParallelScale())
        eye = np.asarray(cam.GetPosition())
        look = np.asarray(cam.GetFocalPoint()) - eye
        look /= np.linalg.norm(look) or 1.0
        depth = max(1e-6, float((self.center - eye) @ look))
        return h / (2 * depth * math.tan(math.radians(cam.GetViewAngle()) / 2))

    def dpr(self) -> float:
        return self.vp.plotter.interactor.devicePixelRatioF()

    def place(self) -> None:
        if not self.handles or self.body is None:
            return
        b = self.body
        self.center = np.asarray(b.position, float)
        self.frame = b.matrix() if self.tool == "scale" else np.eye(3)
        self.scale = SIZE_PX * self.dpr() / self._px_per_world()
        m = np.eye(4)
        m[:3, :3] = self.frame * self.scale
        m[:3, 3] = self.center
        vm = pv.vtkmatrix_from_array(m)
        cam = self.vp.plotter.renderer.GetActiveCamera()
        for h in self.handles:
            if h.kind == "view":
                # the outer ring always faces the camera
                towards = np.asarray(cam.GetPosition()) - self.center
                towards /= np.linalg.norm(towards) or 1.0
                up = np.asarray(cam.GetViewUp(), float)
                right = np.cross(up, towards)
                right /= np.linalg.norm(right) or 1.0
                v = np.eye(4)
                v[:3, :3] = np.column_stack([towards, right, np.cross(towards, right)]) * self.scale
                v[:3, 3] = self.center
                for a in h.actors:
                    a.SetUserMatrix(pv.vtkmatrix_from_array(v))
            else:
                for a in h.actors:
                    a.SetUserMatrix(vm)

    # ---- picking

    def _outline(self, h: _Handle) -> tuple[str, np.ndarray]:
        """('segment' | 'polygon' | 'polyline' | 'point', display points) for handle h."""
        c, s, f = self.center, self.scale, self.frame
        if h.kind == "axis":
            a = f[:, h.i]
            return "segment", self.vp.to_display([c + 0.1 * s * a, c + 1.0 * s * a])
        if h.kind == "plane":
            m = f @ _basis(h.i)
            u, v = m[:, 1], m[:, 2]
            corners = [(0.145, 0.145), (0.315, 0.145), (0.315, 0.315), (0.145, 0.315)]
            return "polygon", self.vp.to_display([c + s * (p * u + q * v) for p, q in corners])
        if h.kind == "ring":
            pts = _circle(1.0) @ _basis(h.i).T
            return "polyline", self.vp.to_display(c + s * pts)
        if h.kind == "view":
            cam = self.vp.plotter.renderer.GetActiveCamera()
            towards = np.asarray(cam.GetPosition()) - c
            towards /= np.linalg.norm(towards) or 1.0
            up = np.asarray(cam.GetViewUp(), float)
            right = np.cross(up, towards)
            right /= np.linalg.norm(right) or 1.0
            m = np.column_stack([towards, right, np.cross(towards, right)])
            return "polyline", self.vp.to_display(c + s * (_circle(1.18) @ m.T))
        return "point", self.vp.to_display([c])

    def handle_at(self, x: float, y: float) -> tuple[_Handle | None, np.ndarray | None]:
        """The handle under display point (x, y), and the nearest point of its outline."""
        if not self.handles:
            return None, None
        p = np.array([x, y], float)
        tol = PICK_PX * self.dpr()
        best, best_d, best_pt = None, tol, None
        for h in self.handles:
            shape, pts = self._outline(h)
            if shape == "segment":
                d = _seg_dist(p, pts[0], pts[1])
                d -= 0.5 * tol  # the arrow heads and cubes are fatter than the shafts
                near = pts[1]
            elif shape == "polygon":
                d = 0.0 if _inside(p, pts) else math.inf
                d += 0.25 * tol  # lines win where they overlap a square
                near = pts.mean(axis=0)
            elif shape == "polyline":
                ds = [_seg_dist(p, a, b) for a, b in itertools.pairwise(pts)]
                k = int(np.argmin(ds))
                d, near = ds[k], pts[k]
            else:
                d = float(np.linalg.norm(p - pts[0])) - 0.5 * tol
                near = pts[0]
            if d < best_d:
                best, best_d, best_pt = h, d, near
        return best, best_pt

    def set_hover(self, h: _Handle | None) -> bool:
        """Light up h; return True if anything changed."""
        if h is self.hover:
            return False
        if self.hover is not None and (self.drag is None or self.drag["handle"] is not self.hover):
            self.hover.paint(self.hover.color)
        self.hover = h
        if h is not None:
            h.paint(HOVER_RGB)
        return True

    # ---- dragging

    def begin(self, h: _Handle, x: float, y: float, near: np.ndarray, scene) -> None:
        b = self.body
        origin, direction = self.vp.ray(x, y)
        d = {
            "handle": h, "mouse": np.array([x, y], float), "pos": np.array(b.position, float),
            "rot": b.matrix(), "size": list(b.size), "scale": self.scale,
            "center": self.center.copy(), "frame": self.frame.copy(),
            "on_ground": scene.settings.ground and abs(b.position[2] - b.half_height()) < 1e-3,
            "points": _body_points(scene, b.id),
        }
        if h.kind == "axis":
            d["s0"] = line_param(origin, direction, self.center, self.frame[:, h.i])
        elif h.kind == "plane":
            d["p0"] = self.vp._hit_plane(origin, direction, self.center, self.frame[:, h.i])
        elif h.kind in ("ring", "view"):
            axis = self._ring_axis(h)
            # the direction a positive turn moves the grabbed point, on screen
            grab = self._grab_world(h, near)
            tangent = np.cross(axis, grab - self.center)
            tangent /= np.linalg.norm(tangent) or 1.0
            p0, p1 = self.vp.to_display([grab, grab + tangent * 0.1 * self.scale])
            t = p1 - p0
            d["axis"], d["tangent"] = axis, t / (np.linalg.norm(t) or 1.0)
        self.drag = d
        h.paint(HOVER_RGB)

    def _ring_axis(self, h: _Handle) -> np.ndarray:
        if h.kind == "view":
            cam = self.vp.plotter.renderer.GetActiveCamera()
            towards = np.asarray(cam.GetPosition()) - self.center
            return towards / (np.linalg.norm(towards) or 1.0)
        return self.frame[:, h.i]

    def _grab_world(self, h: _Handle, near_display: np.ndarray) -> np.ndarray:
        """The world point of ring h drawn closest to near_display."""
        _, pts = self._outline(h)
        k = int(np.argmin(np.linalg.norm(pts - near_display, axis=1)))
        if h.kind == "view":
            cam = self.vp.plotter.renderer.GetActiveCamera()
            towards = self._ring_axis(h)
            up = np.asarray(cam.GetViewUp(), float)
            right = np.cross(up, towards)
            right /= np.linalg.norm(right) or 1.0
            m = np.column_stack([towards, right, np.cross(towards, right)])
            return self.center + self.scale * (_circle(1.18)[k] @ m.T)
        return self.center + self.scale * (_circle(1.0)[k] @ _basis(h.i).T)

    def move_to(self, x: float, y: float, scene, snap, free: bool) -> bool:
        """Update the body for the mouse at (x, y). snap(v) rounds to the grid."""
        d, b = self.drag, self.body
        if d is None or b is None:
            return False
        h = d["handle"]
        origin, direction = self.vp.ray(x, y)
        if self.tool == "move":
            pos = d["pos"].copy()
            if h.kind == "axis":
                s = line_param(origin, direction, d["center"], d["frame"][:, h.i])
                if s is None or d["s0"] is None:
                    return False
                pos[h.i] = snap(d["pos"][h.i] + s - d["s0"])
            else:
                n = d["frame"][:, h.i]
                hit = self.vp._hit_plane(origin, direction, d["center"], n)
                if hit is None or d["p0"] is None:
                    return False
                for j in range(3):
                    if j != h.i:
                        pos[j] = snap(d["pos"][j] + hit[j] - d["p0"][j])
            if scene.settings.ground:
                pos[2] = max(pos[2], b.half_height())
            b.position = [float(v) for v in pos]
            return True

        if self.tool == "rotate":
            moved = np.array([x, y], float) - d["mouse"]
            angle = float(moved @ d["tangent"]) / (SIZE_PX * self.dpr())
            if not free:
                step = math.radians(ROTATE_SNAP_DEG)
                angle = round(angle / step) * step
            r = rotation_matrix(d["axis"], angle) @ d["rot"]
            b.rotation = [round(v, 6) for v in matrix_to_euler_xyz(r)]
            d["angle"] = math.degrees(angle)
            return True

        # scale
        if h.kind == "axis":
            s = line_param(origin, direction, d["center"], d["frame"][:, h.i])
            if s is None or not d["s0"]:
                return False
            factor = s / d["s0"]
        else:
            moved = np.array([x, y], float) - d["mouse"]
            factor = 1 + float(moved[0] + moved[1]) / (SIZE_PX * self.dpr())
        factor = max(0.02, factor)
        _scale_body(b, d, h, factor, free)
        if d["on_ground"]:
            b.position[2] = b.half_height()
        return True

    def end(self) -> dict | None:
        d, self.drag = self.drag, None
        if d is not None:
            h = d["handle"]
            h.paint(HOVER_RGB if h is self.hover else h.color)
        return d


def _rot(mesh: pv.PolyData, m: np.ndarray) -> pv.PolyData:
    out = mesh.copy()
    out.points = np.asarray(mesh.points) @ m.T
    return out


def _body_points(scene, body_id: str) -> dict:
    """Copies of every attachment and load point given in this body's frame."""
    pts = {}
    for a in scene.attachments:
        if a.body_a == body_id:
            pts[(a.id, "point_a")] = (a, list(a.point_a))
        if a.body_b == body_id:
            pts[(a.id, "point_b")] = (a, list(a.point_b))
    for ld in scene.loads:
        if ld.body == body_id:
            pts[(ld.id, "point")] = (ld, list(ld.point))
    return pts


def _dims(shape: str, size) -> np.ndarray:
    """Extent along the body's own x, y, z."""
    if shape == "box":
        return np.array(size[:3], float)
    if shape == "cylinder":
        return np.array([size[0], size[0], size[1]], float)
    return np.array([size[0]] * 3, float)


def _scale_body(b: Body, d: dict, h, factor: float, free: bool) -> None:
    """Scale b from its size at the start of the drag, carrying attached points along."""
    start = _dims(b.shape, d["size"])
    f = np.ones(3)
    if h.kind == "uniform" or b.shape == "sphere":
        f[:] = factor
    elif b.shape == "cylinder" and h.i < 2:
        f[:2] = factor  # x and y both set the radius
    else:
        f[h.i] = factor
    new = start * f
    if not free:
        new = np.where(f != 1, np.round(new / SCALE_SNAP) * SCALE_SNAP, new)
    new = np.maximum(new, 0.002)
    real = new / np.maximum(start, 1e-9)
    size = list(d["size"])
    if b.shape == "box":
        size[:3] = [float(v) for v in new]
    elif b.shape == "cylinder":
        size[0], size[1] = float(new[0]), float(new[2])
    else:
        size[0] = float(new[0])
    b.size = size
    for (_, attr), (item, original) in d["points"].items():
        setattr(item, attr, [float(v) for v in np.asarray(original) * real])
