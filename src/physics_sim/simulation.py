"""Compile a :class:`Scene` into a MuJoCo model and run it.

How each attachment maps onto MuJoCo:

  pin    two ``connect`` equality constraints on the hinge axis (a loop-safe hinge)
  weld   a ``weld`` equality constraint
  spring a spatial tendon with stiffness, damping and rest length
  rope   a spatial tendon with an upper length limit (pulls only, goes slack)
  rod    a spatial tendon held at a fixed length by a ``tendon`` equality

Every moving body has a free joint; fixed bodies are static. Loads, air drag
(F = ½ ρ Cd A v², with Cd and A from each body's shape and direction of travel) and
motors are applied as external forces each step.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import quoteattr

import mujoco
import numpy as np

from physics_sim.profiles import HELPERS, TableError, check_table, table_value
from physics_sim.scene import Attachment, Body, Load, Scene, matrix_to_quat

PIN_HALF_SPAN = 0.05  # m between the hinge's anchor and each of its two connect points

_EXPR_NAMES = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
_EXPR_NAMES.update(abs=abs, min=min, max=max, **HELPERS)


def _f(values) -> str:
    return " ".join(f"{float(v):.9g}" for v in values)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.array([1.0, 0.0, 0.0])


def _rgba(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    try:
        r, g, b = (int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))
    except ValueError:
        r, g, b = 0.6, 0.6, 0.6
    return _f([r, g, b, 1])


class SceneError(ValueError):
    """The scene cannot be simulated as it stands."""


def compile_expression(text: str, label: str):
    try:
        code = compile(text.strip() or "0", label, "eval")
        float(eval(code, {"__builtins__": {}}, {**_EXPR_NAMES, "t": 0.0}))
    except Exception as exc:
        raise SceneError(f"{label}: cannot evaluate '{text}': {exc}") from exc
    return code


def eval_expression(code, t: float) -> float:
    return float(eval(code, {"__builtins__": {}}, {**_EXPR_NAMES, "t": t}))


class LoadSignal:
    """A load's value over time: call it with t for (vector, value).

    The vector is in the load's frame (world, or the body's own axes). The value is
    the signed magnitude for an expression or a one-column table, and the vector's
    length for an x, y, z table.
    """

    def __init__(self, ld: Load):
        self.load = ld
        self.direction = _unit(ld.direction)
        self.table = None
        if ld.uses_table():
            try:
                self.table = check_table(ld.table)
            except TableError as exc:
                raise SceneError(f"{ld.name}: {exc}") from exc
        else:
            self.code = compile_expression(ld.magnitude, ld.name)

    @property
    def is_vector(self) -> bool:
        return self.table is not None and self.table.shape[1] == 4

    def __call__(self, t: float) -> tuple[np.ndarray, float]:
        ld = self.load
        if self.table is None:
            value = eval_expression(self.code, t)
            return self.direction * value, value
        row = table_value(self.table, t, ld.interpolation, ld.repeat) * ld.table_scale
        if row.size == 3:
            return row, float(np.linalg.norm(row))
        return self.direction * float(row[0]), float(row[0])


# ------------------------------------------------------------------------ compile


@dataclass
class _Constraint:
    """What one attachment became in the MuJoCo model."""

    attachment: Attachment
    body1: str | None  # scene body id the reported force acts on (None: ground)
    body2: str | None
    anchor1: np.ndarray  # anchor in body1's frame (world frame if body1 is None)
    axis1: np.ndarray  # pin axis in body1's frame
    eq_ids: list[int] = field(default_factory=list)
    tendon_id: int = -1
    length: float = 0.0  # rest length (spring) or length (rope, rod)


def build_mjcf(scene: Scene) -> tuple[str, list[_Constraint]]:
    s = scene.settings
    bodies_xml: list[str] = []
    world_sites: list[str] = []
    sites: dict[str, list[str]] = {b.id: [] for b in scene.bodies}
    tendons: list[str] = []
    equalities: list[str] = []
    excludes: list[str] = []
    constraints: list[_Constraint] = []

    def site(owner: str | None, name: str, local: np.ndarray) -> None:
        xml = f'<site name="{name}" pos="{_f(local)}" size="0.01"/>'
        (sites[owner] if owner else world_sites).append(xml)

    for a in scene.attachments:
        body_a, body_b = scene.body(a.body_a), scene.body(a.body_b)
        if a.body_a and body_a is None or a.body_b and body_b is None:
            raise SceneError(f"{a.name}: refers to a body that no longer exists")
        moving = [b for b in (body_a, body_b) if b is not None and not b.fixed]
        if not moving:
            continue  # ground-to-ground or fixed-to-fixed: nothing to simulate

        if a.kind in ("pin", "weld"):
            anchor_world = scene.world_point(a.body_a, a.point_a)
            # body1 is a moving body, so the reported force is the force on it
            first, second = (body_b, body_a) if body_b is not None and not body_b.fixed else (
                body_a,
                body_b,
            )
            anchor1 = first.to_local(anchor_world)
            axis1 = first.matrix().T @ _unit(a.axis)
            c = _Constraint(a, first.id, second.id if second else None, anchor1, axis1)
            b1 = f'body1="b_{first.id}"' + (f' body2="b_{second.id}"' if second else "")
            if a.kind == "pin":
                for sign in (-1, 1):
                    p = anchor1 + sign * PIN_HALF_SPAN * axis1
                    equalities.append(f'<connect name="e_{a.id}_{sign}" {b1} anchor="{_f(p)}"/>')
            else:
                # the weld's anchor is given in body2's frame
                anchor2 = second.to_local(anchor_world) if second else anchor_world
                equalities.append(f'<weld name="e_{a.id}" {b1} anchor="{_f(anchor2)}"/>')
            if second is not None:
                excludes.append(f'<exclude body1="b_{first.id}" body2="b_{second.id}"/>')
            constraints.append(c)
            continue

        pa = scene.world_point(a.body_a, a.point_a)
        pb = scene.world_point(a.body_b, a.point_b)
        dist = float(np.linalg.norm(pa - pb))
        site(a.body_a, f"s_{a.id}_a", np.asarray(a.point_a, float))
        site(a.body_b, f"s_{a.id}_b", np.asarray(a.point_b, float))
        path = f'<site site="s_{a.id}_a"/><site site="s_{a.id}_b"/>'
        if a.kind == "spring":
            length = a.rest_length if a.rest_length >= 0 else dist
            attrs = f'stiffness="{a.stiffness:.9g}" damping="{a.damping:.9g}" springlength="{length:.9g}"'
        elif a.kind == "rope":
            length = a.length if a.length >= 0 else dist
            attrs = f'limited="true" range="0 {max(length, 1e-6):.9g}" damping="{a.damping:.9g}"'
        elif a.kind == "rod":
            length = a.length if a.length >= 0 else dist
            attrs = ""
            # MuJoCo holds (length - length at start) at polycoef[0]
            equalities.append(
                f'<tendon name="e_{a.id}" tendon1="t_{a.id}" '
                f'polycoef="{length - dist:.9g} 0 0 0 0"/>'
            )
            if body_a is not None and body_b is not None:
                excludes.append(f'<exclude body1="b_{body_a.id}" body2="b_{body_b.id}"/>')
        else:
            raise SceneError(f"{a.name}: unknown attachment kind '{a.kind}'")
        tendons.append(f'<spatial name="t_{a.id}" width="0.005" {attrs}>{path}</spatial>')
        c = _Constraint(a, a.body_a, a.body_b, np.zeros(3), np.zeros(3), length=length)
        constraints.append(c)

    for b in scene.bodies:
        bodies_xml.append(_body_xml(b, sites[b.id]))

    ground = ""
    if s.ground:
        ground = (
            f'<geom name="ground" type="plane" size="0 0 1" '
            f'friction="{s.ground_friction:.9g} 0.005 0.0001" rgba="0.8 0.8 0.8 1"/>'
        )
    # Stiff joints: MuJoCo's default constraints are soft enough to sag visibly.
    # The time constant cannot go below two time steps.
    stiff = f'"{max(4 * s.timestep, 0.002):.9g} 1"'
    imp = '"0.99 0.999 0.001 0.5 2"'
    xml = f"""<mujoco model="scene">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{s.timestep:.9g}" gravity="{_f(s.gravity)}" integrator="implicitfast"/>
  <default>
    <equality solref={stiff} solimp={imp}/>
    <tendon solreflimit={stiff} solimplimit={imp}/>
  </default>
  <worldbody>
    {ground}
    {"".join(world_sites)}
    {"".join(bodies_xml)}
  </worldbody>
  <contact>{"".join(excludes)}</contact>
  <tendon>{"".join(tendons)}</tendon>
  <equality>{"".join(equalities)}</equality>
</mujoco>"""
    return xml, constraints


def _body_xml(b: Body, sites: list[str]) -> str:
    if b.shape == "box":
        size = [max(v, 1e-4) / 2 for v in b.size]
    elif b.shape == "cylinder":
        size = [max(b.size[0], 1e-4), max(b.size[1], 1e-4) / 2]
    elif b.shape == "sphere":
        size = [max(b.size[0], 1e-4)]
    else:
        raise SceneError(f"{b.name}: unknown shape '{b.shape}'")
    if b.mass <= 0 and not b.fixed:
        raise SceneError(f"{b.name}: mass must be positive")
    quat = matrix_to_quat(b.matrix())
    joint = "" if b.fixed else f'<freejoint name="j_{b.id}"/>'
    mass = f' mass="{b.mass:.9g}"' if not b.fixed else ""
    return (
        f'<body name="b_{b.id}" pos="{_f(b.position)}" quat="{_f(quat)}">{joint}'
        f'<geom name="g_{b.id}" type="{b.shape}" size="{_f(size)}"{mass} '
        f'friction="{b.friction:.9g} 0.005 0.0001" rgba={quoteattr(_rgba(b.color))}/>'
        f'{"".join(sites)}</body>'
    )


# --------------------------------------------------------------------- simulation


@dataclass
class Readout:
    """Forces in one attachment at the current time."""

    point: np.ndarray  # world point where the force is drawn
    force: np.ndarray  # world force on ``on_body`` (pin, weld)
    torque: np.ndarray  # world moment on ``on_body`` about ``point`` (pin, weld)
    tension: float = 0.0  # spring, rope, rod: positive pulls the ends together
    length: float = 0.0
    on_body: str | None = None
    motor_torque: float = 0.0
    motor_speed: float = 0.0
    ends: tuple[np.ndarray, np.ndarray] | None = None  # spring/rope/rod end points
    axis: np.ndarray | None = None  # pin axis in world axes


class Simulation:
    def __init__(self, scene: Scene):
        self.scene = scene.copy()
        xml, self._constraints = build_mjcf(self.scene)
        self.xml = xml
        try:
            self.model = mujoco.MjModel.from_xml_string(xml)
        except ValueError as exc:
            raise SceneError(f"MuJoCo rejected the scene: {exc}") from exc
        self.data = mujoco.MjData(self.model)
        m = self.model

        self._body_index = {b.id: m.body(f"b_{b.id}").id for b in self.scene.bodies}
        self._moving = [b for b in self.scene.bodies if not b.fixed]
        for c in self._constraints:
            a = c.attachment
            if a.kind == "pin":
                c.eq_ids = [m.equality(f"e_{a.id}_{s}").id for s in (-1, 1)]
            elif a.kind in ("weld", "rod"):
                c.eq_ids = [m.equality(f"e_{a.id}").id]
            if a.kind in ("spring", "rope", "rod"):
                c.tendon_id = m.tendon(f"t_{a.id}").id

        self._loads: list[tuple[Load, LoadSignal]] = []
        for ld in self.scene.loads:
            if self.scene.body(ld.body) is None:
                raise SceneError(f"{ld.name}: refers to a body that no longer exists")
            self._loads.append((ld, LoadSignal(ld)))
        self._motor_codes = {}
        self._pending_impulses: set[str] = set()
        self._fired: set[str] = set()
        self._load_values: dict[str, float] = {}
        self._load_vectors: dict[str, np.ndarray] = {}  # world vectors, for arrows
        self._motor_values: dict[str, tuple[float, float]] = {}
        self._drag_values: dict[str, tuple[float, float, float]] = {}  # |F|, Cd, A

        mujoco.mj_forward(self.model, self.data)
        self._readouts = self._compute_readouts()

    # ---- state

    @property
    def time(self) -> float:
        return float(self.data.time)

    def body_pose(self, body_id: str) -> tuple[np.ndarray, np.ndarray]:
        i = self._body_index[body_id]
        return self.data.xpos[i].copy(), self.data.xmat[i].reshape(3, 3).copy()

    def _velocity(self, body_id: str | None) -> np.ndarray:
        """[wx, wy, wz, vx, vy, vz] in world axes (zeros for the ground)."""
        if body_id is None:
            return np.zeros(6)
        res = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self._body_index[body_id], res, 0
        )
        return res

    def _is_moving(self, body_id: str | None) -> bool:
        b = self.scene.body(body_id)
        return b is not None and not b.fixed

    # ---- stepping

    def fire_impulse(self, load_id: str) -> None:
        self._pending_impulses.add(load_id)

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self._apply_forces()
            mujoco.mj_step(self.model, self.data)
        # Recompute velocities and constraint forces for the state we have now,
        # so readouts and samples belong to the current time.
        self._apply_forces(peek=True)
        mujoco.mj_forward(self.model, self.data)
        self._readouts = self._compute_readouts()

    def _add_force(self, body_id: str, force, point) -> None:
        i = self._body_index[body_id]
        self.data.xfrc_applied[i, :3] += force
        self.data.xfrc_applied[i, 3:] += np.cross(np.asarray(point) - self.data.xipos[i], force)

    def _add_torque(self, body_id: str | None, torque) -> None:
        if self._is_moving(body_id):
            self.data.xfrc_applied[self._body_index[body_id], 3:] += torque

    def _apply_forces(self, peek: bool = False) -> None:
        """Fill xfrc_applied for the current state. With peek, impulses are left alone."""
        d, s, t = self.data, self.scene.settings, self.time
        d.xfrc_applied[:] = 0
        dt = self.model.opt.timestep

        for ld, signal in self._loads:
            pos, rot = self.body_pose(ld.body)
            if ld.kind == "impulse":
                if peek:
                    self._load_values[ld.id] = 0.0
                    self._load_vectors[ld.id] = np.zeros(3)
                    continue
                due = ld.fire_time >= 0 and t >= ld.fire_time and ld.id not in self._fired
                if due:
                    self._fired.add(ld.id)
                if not (due or ld.id in self._pending_impulses):
                    self._load_values[ld.id] = 0.0
                    self._load_vectors[ld.id] = np.zeros(3)
                    continue
                self._pending_impulses.discard(ld.id)
            vec, value = signal(t)
            if ld.frame == "body":
                vec = rot @ vec
            self._load_values[ld.id] = value
            self._load_vectors[ld.id] = vec
            if not self._is_moving(ld.body):
                continue
            if ld.kind == "impulse":
                self._add_force(ld.body, vec / dt, pos + rot @ ld.point)
            elif ld.kind == "force":
                self._add_force(ld.body, vec, pos + rot @ ld.point)
            else:
                self._add_torque(ld.body, vec)

        for b in self._moving:
            vel = self._velocity(b.id)
            i = self._body_index[b.id]
            if s.linear_drag or s.angular_drag:
                d.xfrc_applied[i, :3] -= s.linear_drag * vel[3:]
                d.xfrc_applied[i, 3:] -= s.angular_drag * vel[:3]
            self._drag_values[b.id] = self._air_drag(b, vel[3:], i, dt)

        for c in self._constraints:
            a = c.attachment
            if a.kind != "pin" or a.motor == "none":
                continue
            _, rot = self.body_pose(c.body1)
            axis = rot @ c.axis1
            rel = float((self._velocity(c.body1)[:3] - self._velocity(c.body2)[:3]) @ axis)
            if a.motor == "speed":
                torque = a.motor_gain * (a.motor_speed - rel)
                torque = max(-a.motor_torque, min(a.motor_torque, torque))
            else:
                torque = a.motor_torque
            self._motor_values[a.id] = (torque, rel)
            self._add_torque(c.body1, torque * axis)
            self._add_torque(c.body2, -torque * axis)

    def _air_drag(self, b: Body, v: np.ndarray, i: int, dt: float) -> tuple[float, float, float]:
        """Apply F = -½ ρ Cd A |v| v at the body's centre; return (|F|, Cd, A)."""
        speed = float(np.linalg.norm(v))
        rho = self.scene.settings.air_density
        if rho <= 0 or speed < 1e-9:
            return 0.0, *b.drag(v if speed > 1e-9 else [0.0, 0.0, -1.0])
        cd, area = b.drag(v / speed)
        force = 0.5 * rho * cd * area * speed * speed
        # never more than stops the body within one step (keeps huge Cd values stable)
        force = min(force, b.mass * speed / dt)
        self.data.xfrc_applied[i, :3] -= force * v / speed
        return force, cd, area

    def air_drag(self, body_id: str) -> tuple[float, float, float]:
        """(drag force magnitude in N, drag coefficient, exposed area in m²) right now."""
        return self._drag_values.get(body_id, (0.0, 0.0, 0.0))

    # ---- results

    def readouts(self) -> dict[str, Readout]:
        return self._readouts

    def _compute_readouts(self) -> dict[str, Readout]:
        d, m = self.data, self.model
        eq_rows: dict[int, list[int]] = {}
        limit_rows: dict[int, list[int]] = {}
        for i in range(d.nefc):
            kind = d.efc_type[i]
            if kind == mujoco.mjtConstraint.mjCNSTR_EQUALITY:
                eq_rows.setdefault(int(d.efc_id[i]), []).append(i)
            elif kind == mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON:
                limit_rows.setdefault(int(d.efc_id[i]), []).append(i)

        jac = None
        out: dict[str, Readout] = {}
        for c in self._constraints:
            a = c.attachment
            r = Readout(np.zeros(3), np.zeros(3), np.zeros(3), on_body=c.body1)
            if a.kind in ("pin", "weld"):
                pos, rot = self.body_pose(c.body1)
                r.point = pos + rot @ c.anchor1
                r.axis = rot @ c.axis1
                rows = [i for eq in c.eq_ids for i in eq_rows.get(eq, [])]
                if rows:
                    if jac is None:
                        jac = self._constraint_jacobian()
                    # generalized force on body1's free joint: [force (world), torque (local)]
                    dof = m.jnt_dofadr[m.body_jntadr[self._body_index[c.body1]]]
                    gen = jac[rows, dof : dof + 6].T @ d.efc_force[rows]
                    r.force = gen[:3].copy()
                    # moment about the anchor (the free joint's torque acts about the body origin)
                    r.torque = rot @ gen[3:] + np.cross(pos - r.point, r.force)
                r.motor_torque, r.motor_speed = self._motor_values.get(a.id, (0.0, 0.0))
            else:
                tid = c.tendon_id
                r.length = float(d.ten_length[tid])
                adr = m.tendon_adr[tid]
                ends = (d.site_xpos[m.wrap_objid[adr]].copy(), d.site_xpos[m.wrap_objid[adr + 1]].copy())
                r.ends = ends
                r.point = (ends[0] + ends[1]) / 2
                if a.kind == "spring":
                    r.tension = a.stiffness * (r.length - c.length) + a.damping * float(
                        d.ten_velocity[tid]
                    )
                elif a.kind == "rope":
                    r.tension = float(sum(d.efc_force[i] for i in limit_rows.get(tid, [])))
                else:
                    r.tension = -float(sum(d.efc_force[i] for i in eq_rows.get(c.eq_ids[0], [])))
            out[a.id] = r
        return out

    def _constraint_jacobian(self) -> np.ndarray:
        d, m = self.data, self.model
        if mujoco.mj_isSparse(m):
            jac = np.zeros((d.nefc, m.nv))
            mujoco.mju_sparse2dense(
                jac, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind
            )
            return jac
        return np.asarray(d.efc_J).reshape(-1)[: d.nefc * m.nv].reshape(d.nefc, m.nv)

    def load_arrows(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """(load id, world point, world vector) for each force or torque load."""
        arrows = []
        for ld, signal in self._loads:
            pos, rot = self.body_pose(ld.body)
            vec = self._load_vectors.get(ld.id)
            if vec is None:
                if ld.kind == "impulse":
                    vec = np.zeros(3)
                else:
                    vec = signal(self.time)[0]
                    vec = rot @ vec if ld.frame == "body" else vec
            point = pos + rot @ ld.point if ld.kind != "torque" else pos
            arrows.append((ld.id, point, np.asarray(vec, float)))
        return arrows

    # ---- recording

    def channel_names(self) -> list[str]:
        names = ["t"]
        for b in self._moving:
            names += [f"{b.name} {k}" for k in
                      ("x", "y", "z", "vx", "vy", "vz", "speed", "wx", "wy", "wz", "drag")]
        for c in self._constraints:
            a = c.attachment
            if a.kind in ("pin", "weld"):
                names += [f"{a.name} {k}" for k in ("Fx", "Fy", "Fz", "|F|", "|M|")]
                if a.motor != "none" and a.kind == "pin":
                    names += [f"{a.name} motor torque", f"{a.name} motor speed"]
            else:
                names += [f"{a.name} tension", f"{a.name} length"]
        names += [f"{ld.name} value" for ld, _ in self._loads]
        return names

    def sample(self) -> list[float]:
        row = [self.time]
        for b in self._moving:
            pos, _ = self.body_pose(b.id)
            vel = self._velocity(b.id)
            row += [*pos, *vel[3:], float(np.linalg.norm(vel[3:])), *vel[:3],
                    self.air_drag(b.id)[0]]
        for c in self._constraints:
            a, r = c.attachment, self._readouts[c.attachment.id]
            if a.kind in ("pin", "weld"):
                row += [*r.force, float(np.linalg.norm(r.force)), float(np.linalg.norm(r.torque))]
                if a.motor != "none" and a.kind == "pin":
                    row += [r.motor_torque, r.motor_speed]
            else:
                row += [r.tension, r.length]
        row += [self._load_values.get(ld.id, 0.0) for ld, _ in self._loads]
        return [float(v) for v in row]


class Recorder:
    """Keeps sampled channels in memory and writes them to CSV."""

    def __init__(self, names: list[str]):
        self.names = names
        self.rows: list[list[float]] = []

    def add(self, row: list[float]) -> None:
        self.rows.append(row)

    def column(self, name: str) -> np.ndarray:
        i = self.names.index(name)
        return np.array([r[i] for r in self.rows])

    def save_csv(self, path: str | Path) -> None:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(self.names)
            w.writerows(self.rows)
