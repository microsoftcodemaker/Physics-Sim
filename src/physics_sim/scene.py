"""Scene model: bodies, attachments and loads, independent of the physics engine.

Units are SI throughout (m, kg, s, N, N·m, N·s). The world is z-up.
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

SHAPES = ("box", "cylinder", "sphere")
ATTACHMENT_KINDS = ("pin", "weld", "spring", "rope", "rod")
TWO_POINT_KINDS = ("spring", "rope", "rod")
LOAD_KINDS = ("force", "torque", "impulse")
MOTOR_MODES = ("none", "speed", "torque", "angle")
VARIABLE_KINDS = ("parameter", "formula")
# what a rule can do, with the kind of item each acts on
ACTION_KINDS = ("set", "on", "off", "break", "fire", "pause")
ACTION_LABELS = {"set": "Set parameter", "on": "Turn on", "off": "Turn off",
                 "break": "Break", "fire": "Fire impulse", "pause": "Pause"}
Number = float | str  # a fixed value, or a formula (see physics_sim.expressions)
LOAD_FRAMES = ("world", "body")
LOAD_SOURCES = ("expression", "table")

AIR_DENSITY = 1.225  # kg/m³, sea level at 15 °C

DEFAULT_COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#9D755D"]


def new_id() -> str:
    return uuid.uuid4().hex[:8]


# --------------------------------------------------------------------------- data


@dataclass
class Body:
    """A rigid primitive.

    ``size`` depends on ``shape``:
      box      -> [length x, width y, height z] (full lengths)
      cylinder -> [radius, length, unused]       (axis along local z)
      sphere   -> [radius, unused, unused]
    ``rotation`` is intrinsic x-y-z Euler angles in degrees.

    A ``driven`` body (not fixed) follows a path instead of being free: ``path`` is
    its offset from the start position (m) and ``path_turn`` its turn from the start
    orientation (° about the world x, then y, then z axes), each a number or a formula
    in t. With ``drive_rotation`` off only the position is driven and it turns freely.
    It still has its mass: the force the path needs includes moving the body itself.
    """

    name: str
    shape: str = "box"
    size: list[float] = field(default_factory=lambda: [0.2, 0.2, 0.2])
    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.1])
    rotation: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    mass: float = 1.0
    fixed: bool = False
    friction: float = 0.8
    color: str = "#4C78A8"
    auto_drag: bool = True  # work out the drag coefficient from shape and direction of travel
    driven: bool = False
    path: list = field(default_factory=lambda: [0.0, 0.0, 0.0])  # Number each
    path_turn: list = field(default_factory=lambda: [0.0, 0.0, 0.0])  # Number each, °
    drive_rotation: bool = True
    drag_coefficient: float = 1.0  # used when auto_drag is off
    id: str = field(default_factory=new_id)

    def matrix(self) -> np.ndarray:
        return euler_xyz_to_matrix(self.rotation)

    def to_world(self, local: list[float] | np.ndarray) -> np.ndarray:
        return np.asarray(self.position, float) + self.matrix() @ np.asarray(local, float)

    def to_local(self, world: list[float] | np.ndarray) -> np.ndarray:
        return self.matrix().T @ (np.asarray(world, float) - np.asarray(self.position, float))

    def drag(self, direction_world) -> tuple[float, float]:
        """(drag coefficient, exposed area in m²) for travel along a world direction.

        The area is the body's silhouette seen along the direction; the coefficient is
        estimated from the shape (see :func:`shape_drag`) unless ``auto_drag`` is off.
        """
        local = self.matrix().T @ np.asarray(direction_world, float)
        cd, area = shape_drag(self.shape, self.size, local)
        return (cd if self.auto_drag else self.drag_coefficient), area

    def half_height(self) -> float:
        """Half the extent along world z (for resting a body on the ground)."""
        r = self.matrix()
        if self.shape == "sphere":
            return self.size[0]
        if self.shape == "box":
            half = np.asarray(self.size, float) / 2
            return float(np.abs(r[2, :]) @ half)
        radius, length = self.size[0], self.size[1]
        axis_z = abs(r[2, 2])
        return float(length / 2 * axis_z + radius * math.sqrt(max(0.0, 1 - axis_z**2)))


@dataclass
class Attachment:
    """A connection between two bodies, or a body and the ground (``None``).

    ``point_a`` is in body A's frame (world frame if A is the ground), likewise
    ``point_b``. Pins and welds act at ``point_a``; springs, ropes and rods run
    from ``point_a`` to ``point_b``.

    A negative ``rest_length`` (spring) or ``length`` (rope, rod) means "use
    the distance between the points when the simulation starts".

    Fields typed :data:`Number` take a number or a formula, worked out every step:
    a spring's rest length, a rope's or rod's length (a winch or a linear
    actuator), and a pin motor's target speed (rad/s), torque (N·m) or angle (°,
    from the start). In ``angle`` mode the motor is a servo: torque =
    ``servo_stiffness`` × error − ``servo_damping`` × speed, capped at ``motor_torque``.
    """

    name: str
    kind: str = "pin"
    body_a: str | None = None
    body_b: str | None = None
    point_a: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    point_b: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    axis: list[float] = field(default_factory=lambda: [0.0, 1.0, 0.0])
    stiffness: float = 500.0
    damping: float = 5.0
    rest_length: Number = -1.0
    length: Number = -1.0
    motor: str = "none"
    motor_speed: Number = 1.0
    motor_torque: Number = 10.0
    motor_gain: float = 5.0
    motor_angle: Number = 0.0
    servo_stiffness: float = 50.0  # N·m/rad
    servo_damping: float = 5.0  # N·m·s/rad
    motor_on: bool = True  # the motor runs from the start (a rule can switch it)
    id: str = field(default_factory=new_id)


@dataclass
class Load:
    """A load on one body.

    With ``source == "expression"``, ``magnitude`` is an expression in ``t``
    (seconds), e.g. ``"50"``, ``"100*sin(2*pi*t)"`` or ``"20*ramp(t, 0, 2)"``.
    With ``source == "table"`` (forces and torques), ``table`` holds rows
    ``[t, value]`` or ``[t, x, y, z]`` (see :mod:`physics_sim.profiles`), multiplied
    by ``table_scale``. Units: N (force), N·m (torque), N·s (impulse).
    ``direction`` is normalised when applied; a ``[t, x, y, z]`` table gives the
    whole vector instead. With ``frame == "body"`` the direction turns with the
    body. An impulse fires once at ``fire_time`` (never automatically if negative)
    and can also be fired by hand.
    """

    name: str
    kind: str = "force"
    body: str = ""
    point: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    direction: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])
    magnitude: str = "10"
    frame: str = "world"
    fire_time: float = -1.0
    source: str = "expression"
    table: list[list[float]] = field(default_factory=list)
    table_name: str = ""  # where the table came from, for display
    interpolation: str = "linear"  # "linear" or "step"
    repeat: bool = False  # play the table again from its start once it ends
    table_scale: float = 1.0
    enabled: bool = True  # acts from the start (a rule can switch it)
    id: str = field(default_factory=new_id)

    def uses_table(self) -> bool:
        return self.source == "table" and self.kind != "impulse"


@dataclass
class Variable:
    """A named number formulas can use.

    A ``parameter`` holds ``value`` and can be changed while running (a slider
    from ``lo`` to ``hi``). A ``formula`` is worked out from ``formula`` every step.
    """

    name: str
    kind: str = "parameter"
    value: float = 0.0
    formula: str = "0"
    unit: str = ""
    lo: float = 0.0
    hi: float = 10.0
    id: str = field(default_factory=new_id)


@dataclass
class Action:
    """One thing a rule does. ``target`` is an item's id: a parameter (set), a load or
    a pin's motor (on, off), an attachment (break) or an impulse (fire). ``value`` is
    the formula a parameter is set to."""

    kind: str = "pause"
    target: str = ""
    value: str = "0"


@dataclass
class Rule:
    """When ``condition`` becomes true, do ``actions`` in order.

    The condition is a formula; non-zero counts as true. The rule fires when it
    turns from false to true (also at the start if it is true then): once, or
    every time with ``repeat``.
    """

    name: str
    condition: str = "t > 1"
    actions: list[Action] = field(default_factory=list)
    repeat: bool = False
    enabled: bool = True
    id: str = field(default_factory=new_id)


@dataclass
class Settings:
    gravity: list[float] = field(default_factory=lambda: [0.0, 0.0, -9.81])
    air_density: float = AIR_DENSITY  # kg/m³ for air drag; 0 turns air drag off
    linear_drag: float = 0.0  # N·s/m of extra damping on every moving body
    angular_drag: float = 0.0  # N·m·s/rad
    timestep: float = 0.001
    ground: bool = True
    ground_size: float = 10.0  # m, side of the square ground; bodies past its edge fall off
    ground_friction: float = 0.8
    grid: float = 0.1  # snap spacing in m; 0 turns snapping off
    arrow_scale: float = 0.0  # m of arrow per N (or N·m); 0 scales arrows to fit the view


@dataclass
class Scene:
    bodies: list[Body] = field(default_factory=list)
    attachments: list[Attachment] = field(default_factory=list)
    loads: list[Load] = field(default_factory=list)
    variables: list[Variable] = field(default_factory=list)
    rules: list[Rule] = field(default_factory=list)
    settings: Settings = field(default_factory=Settings)

    # ---- lookup

    def body(self, body_id: str | None) -> Body | None:
        if body_id is None:
            return None
        return next((b for b in self.bodies if b.id == body_id), None)

    def item(self, item_id: str) -> Body | Attachment | Load | Variable | Rule | None:
        for group in (self.bodies, self.attachments, self.loads, self.variables, self.rules):
            for it in group:
                if it.id == item_id:
                    return it
        return None

    def body_name(self, body_id: str | None) -> str:
        b = self.body(body_id)
        return b.name if b else "Ground"

    def unique_name(self, prefix: str) -> str:
        taken = {it.name for it in (*self.bodies, *self.attachments, *self.loads,
                                    *self.variables, *self.rules)}
        n = 1
        while f"{prefix}{n}" in taken:
            n += 1
        return f"{prefix}{n}"

    # ---- edits

    def add_body(self, shape: str, position: list[float] | None = None, **kw) -> Body:
        sizes = {"box": [0.2, 0.2, 0.2], "cylinder": [0.1, 0.3, 0.0], "sphere": [0.1, 0.0, 0.0]}
        b = Body(
            name=self.unique_name(shape.capitalize()),
            shape=shape,
            size=list(kw.pop("size", sizes[shape])),
            color=DEFAULT_COLORS[len(self.bodies) % len(DEFAULT_COLORS)],
            **kw,
        )
        if position is None:
            b.position = [0.0, 0.0, b.half_height()]
        else:
            b.position = list(position)
        self.bodies.append(b)
        return b

    def add_attachment(self, kind: str, **kw) -> Attachment:
        a = Attachment(name=self.unique_name(kind.capitalize()), kind=kind, **kw)
        self.attachments.append(a)
        return a

    def add_load(self, kind: str, body: str, **kw) -> Load:
        defaults = {"force": "10", "torque": "1", "impulse": "1"}
        kw.setdefault("magnitude", defaults[kind])
        ld = Load(name=self.unique_name(kind.capitalize()), kind=kind, body=body, **kw)
        self.loads.append(ld)
        return ld

    def remove(self, item_id: str) -> None:
        """Remove an item; removing a body also removes what refers to it."""
        self.bodies = [b for b in self.bodies if b.id != item_id]
        self.attachments = [
            a
            for a in self.attachments
            if a.id != item_id and item_id not in (a.body_a, a.body_b)
        ]
        self.loads = [ld for ld in self.loads if ld.id != item_id and ld.body != item_id]
        self.variables = [v for v in self.variables if v.id != item_id]
        self.rules = [r for r in self.rules if r.id != item_id]
        # actions on anything that is gone go too
        alive = {it.id for it in (*self.attachments, *self.loads, *self.variables)}
        for r in self.rules:
            r.actions = [a for a in r.actions if a.kind == "pause" or a.target in alive]

    def add_rule(self, **kw) -> Rule:
        r = Rule(name=kw.pop("name", None) or self.unique_name("Rule"), **kw)
        self.rules.append(r)
        return r

    def add_variable(self, kind: str = "parameter", **kw) -> Variable:
        name = kw.pop("name", None) or self.unique_name("p" if kind == "parameter" else "f")
        v = Variable(name=name, kind=kind, **kw)
        self.variables.append(v)
        return v

    def world_point(self, body_id: str | None, local: list[float]) -> np.ndarray:
        b = self.body(body_id)
        return b.to_world(local) if b else np.asarray(local, float)

    # ---- persistence

    def to_dict(self) -> dict:
        return {"format": "physics-sim", "version": 1, **asdict(self)}

    @classmethod
    def from_dict(cls, data: dict) -> Scene:
        def build(klass, d):
            names = {f.name for f in fields(klass)}
            return klass(**{k: v for k, v in d.items() if k in names})

        return cls(
            bodies=[build(Body, d) for d in data.get("bodies", [])],
            attachments=[build(Attachment, d) for d in data.get("attachments", [])],
            loads=[build(Load, d) for d in data.get("loads", [])],
            variables=[build(Variable, d) for d in data.get("variables", [])],
            rules=[build(Rule, {**d, "actions": [build(Action, a) for a in d.get("actions", [])]})
                   for d in data.get("rules", [])],
            settings=build(Settings, data.get("settings", {})),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Scene:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def copy(self) -> Scene:
        return Scene.from_dict(json.loads(json.dumps(self.to_dict())))


# ---------------------------------------------------------------------- air drag

# Drag coefficients for sharp-edged shapes at everyday Reynolds numbers (about 1e4 to
# 1e5), after Hoerner, "Fluid-Dynamic Drag" (1965).
# Flat face square to the flow, by depth along the flow / sqrt(face area):
# a thin plate, a cube, then longer blocks end on.
_FACE_CD = ((0.0, 1.17), (0.5, 1.15), (1.0, 1.05), (2.0, 0.92), (4.0, 0.85))
# Cylinder end on, by length / diameter: a disc down to a long rod.
_CYL_AXIAL_CD = ((0.0, 1.17), (0.5, 1.15), (1.0, 0.90), (2.0, 0.85), (4.0, 0.87), (8.0, 0.99))
# Cylinder side on, by length / diameter: short stubs lose less to end effects.
_CYL_CROSS_CD = ((1.0, 0.64), (2.0, 0.68), (5.0, 0.74), (10.0, 0.82), (20.0, 0.91),
                 (40.0, 0.98), (1e6, 1.20))
SPHERE_CD = 0.47


def _lookup(table, x: float) -> float:
    xs, ys = zip(*table, strict=True)
    return float(np.interp(x, xs, ys))


def shape_drag(shape: str, size: list[float], direction_local) -> tuple[float, float]:
    """(drag coefficient, projected area) for flow along a direction in the body frame.

    The area is the exact silhouette of the shape. The coefficient blends the values
    for each face (box) or for end-on and side-on flow (cylinder), weighted by how
    much of the silhouette each contributes.
    """
    u = np.abs(np.asarray(direction_local, float))
    n = float(np.linalg.norm(u))
    u = u / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])
    if shape == "sphere":
        r = max(size[0], 1e-6)
        return SPHERE_CD, math.pi * r * r
    if shape == "cylinder":
        r, length = max(size[0], 1e-6), max(size[1], 1e-6)
        ratio = length / (2 * r)
        cos = u[2]
        sin = math.sqrt(max(0.0, 1 - cos * cos))
        end, side = math.pi * r * r * cos, 2 * r * length * sin
        area = end + side
        cd = (end * _lookup(_CYL_AXIAL_CD, ratio) + side * _lookup(_CYL_CROSS_CD, ratio)) / area
        return float(cd), float(area)
    dims = [max(v, 1e-6) for v in size[:3]]
    parts = []
    for i in range(3):
        face = dims[(i + 1) % 3] * dims[(i + 2) % 3]
        parts.append((u[i] * face, _lookup(_FACE_CD, dims[i] / math.sqrt(face))))
    area = sum(a for a, _ in parts)
    return float(sum(a * cd for a, cd in parts) / area), float(area)


# ----------------------------------------------------------------------- geometry


def euler_xyz_to_matrix(deg: list[float]) -> np.ndarray:
    """Intrinsic x-y-z rotation (degrees) to a 3x3 matrix."""
    ax, ay, az = (math.radians(v) for v in deg)
    cx, sx, cy, sy, cz, sz = (
        math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    )
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rx @ ry @ rz


def matrix_to_quat(r: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix to unit quaternion (w, x, y, z)."""
    tr = np.trace(r)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return q / np.linalg.norm(q)


def matrix_to_euler_xyz(r: np.ndarray) -> list[float]:
    """Inverse of :func:`euler_xyz_to_matrix` (degrees)."""
    sy = max(-1.0, min(1.0, r[0, 2]))
    ay = math.asin(sy)
    if abs(sy) < 0.999999:
        ax = math.atan2(-r[1, 2], r[2, 2])
        az = math.atan2(-r[0, 1], r[0, 0])
    else:
        ax = math.atan2(r[2, 1], r[1, 1])
        az = 0.0
    return [math.degrees(ax), math.degrees(ay), math.degrees(az)]
