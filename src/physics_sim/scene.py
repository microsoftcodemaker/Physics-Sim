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
ATTACHMENT_KINDS = ("pin", "slider", "ball", "weld", "spring", "rope", "rod")
JOINT_KINDS = ("pin", "slider")  # one moving freedom, can carry a motor
TWO_POINT_KINDS = ("spring", "rope", "rod")
LOAD_KINDS = ("force", "torque", "impulse")
MOTOR_MODES = ("none", "speed", "torque", "angle")
SLIDER_MOTOR_MODES = ("none", "speed", "force", "position")


def motor_modes(kind: str) -> tuple[str, ...]:
    return SLIDER_MOTOR_MODES if kind == "slider" else MOTOR_MODES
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


def cross3(a, b) -> np.ndarray:
    """The cross product of two 3-vectors (np.cross is slow on tiny vectors: it reshapes)."""
    a0, a1, a2 = (float(v) for v in a)
    b0, b1, b2 = (float(v) for v in b)
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])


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

    ``mass_formula``, when not empty, is a formula for the mass (kg), worked out every
    step like any other (e.g. ``m_payload`` or ``5 - 0.2*t``); ``mass`` then holds its
    value at the start as last worked out, which the editor uses (inertia, grouping).
    The inertia changes with the mass, the shape staying as it is.
    """

    name: str
    shape: str = "box"
    size: list[float] = field(default_factory=lambda: [0.2, 0.2, 0.2])
    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.1])
    rotation: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    mass: float = 1.0
    mass_formula: str = ""  # empty: the mass is fixed
    fixed: bool = False
    friction: float = 0.8
    restitution: float = 0.0  # bounce, 0 to 0.99: 0 keeps the usual (dead) contact
    rolling_friction: float = 0.0  # m: resists rolling with this × the normal force
    color: str = "#4C78A8"
    auto_drag: bool = True  # work out the drag coefficient from shape and direction of travel
    driven: bool = False
    path: list = field(default_factory=lambda: [0.0, 0.0, 0.0])  # Number each
    path_turn: list = field(default_factory=lambda: [0.0, 0.0, 0.0])  # Number each, °
    drive_rotation: bool = True
    drag_coefficient: float = 1.0  # used when auto_drag is off
    # a compound body ("group"): its parts, each a body posed in this body's frame (whose
    # origin is their combined centre of mass); size is then their bounding box
    parts: list = field(default_factory=list)
    # an imported mesh ("mesh"): triangles in this body's frame, whose origin is their
    # centroid; optional convex pieces [[vertices, faces], ...] for concave shapes
    mesh_vertices: list = field(default_factory=list)
    mesh_faces: list = field(default_factory=list)
    mesh_pieces: list = field(default_factory=list)
    mesh_source: str = ""
    id: str = field(default_factory=new_id)

    def matrix(self) -> np.ndarray:
        return euler_xyz_to_matrix(self.rotation)

    @property
    def is_group(self) -> bool:
        return self.shape == "group"

    @property
    def is_mesh(self) -> bool:
        return self.shape == "mesh"

    def _mesh_key(self) -> tuple:
        v = self.mesh_vertices
        return (self.id, len(v), tuple(v[0]) if v else (), len(self.mesh_faces))

    def inertia_tensor(self) -> np.ndarray:
        """Inertia about the body's origin, in its own axes (kg·m², 3×3). A group adds up
        its parts' own inertias and their offsets (parallel axes): exact."""
        if self.is_mesh:
            from physics_sim.mesh import solid_properties

            volume, _, unit = solid_properties(self.mesh_vertices, self.mesh_faces)
            return unit * (self.mass / volume)
        if not self.is_group:
            return np.diag(self.inertia())
        total = np.zeros((3, 3))
        for part in self.parts:
            r = part.matrix()
            d = np.asarray(part.position, float)
            total += r @ np.diag(part.inertia()) @ r.T
            total += part.mass * (d @ d * np.eye(3) - np.outer(d, d))
        return total

    def inertia(self) -> np.ndarray:
        """Principal moments of inertia about the centre, in the body's axes (kg·m²)."""
        if self.is_group or self.is_mesh:
            return np.linalg.eigvalsh(self.inertia_tensor())
        m = self.mass
        if self.shape == "box":
            x, y, z = self.size
            return m / 12 * np.array([y * y + z * z, x * x + z * z, x * x + y * y])
        if self.shape == "cylinder":
            r, h = self.size[0], self.size[1]
            side = m * (3 * r * r + h * h) / 12
            return np.array([side, side, m * r * r / 2])
        return np.full(3, 2 / 5 * m * self.size[0] ** 2)

    def inertia_about(self, point, axis) -> float:
        """Moment of inertia about a world axis through a world point (kg·m²)."""
        n = np.asarray(axis, float) / (np.linalg.norm(axis) or 1.0)
        rot = self.matrix()
        local = rot.T @ n
        d = np.asarray(self.position, float) - np.asarray(point, float)
        off = d - (d @ n) * n
        return float(local @ self.inertia_tensor() @ local + self.mass * off @ off)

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
        return self.drag_local(local)

    def drag_local(self, local) -> tuple[float, float]:
        """drag() for a direction in the body's own frame."""
        return DragModel(self)(local)

    def half_height(self) -> float:
        """Half the extent along world z (for resting a body on the ground). For a group:
        how far its lowest point is below its origin."""
        r = self.matrix()
        if self.is_mesh:
            return float(max(0.0, -(np.asarray(self.mesh_vertices, float) @ r.T)[:, 2].min()))
        if self.is_group:
            low = 0.0
            for part in self.parts:
                turned = Body(name="", shape=part.shape, size=part.size,
                              rotation=matrix_to_euler_xyz(r @ part.matrix()))
                z = float((r @ np.asarray(part.position, float))[2])
                low = max(low, turned.half_height() - z)
            return low
        if self.shape == "sphere":
            return self.size[0]
        if self.shape == "box":
            half = np.asarray(self.size, float) / 2
            return float(np.abs(r[2, :]) @ half)
        radius, length = self.size[0], self.size[1]
        axis_z = abs(r[2, 2])
        return float(length / 2 * axis_z + radius * math.sqrt(max(0.0, 1 - axis_z**2)))


COUPLING_STYLES = ("gear", "belt", "rack")


@dataclass
class Coupling:
    """Two joints made to move together: a gear pair, a belt, or a rack and pinion.

    Joint B's motion = ``ratio`` × joint A's, each counted from the start: pin angles in
    radians, slider travel in metres. So two pins give a plain turn ratio (gears turn the
    opposite way: negative; a belt the same way: positive), and a pin with a slider gives
    metres per radian (the pinion's radius). ``style`` only picks the drawing and words.
    """

    name: str
    joint_a: str = ""
    joint_b: str = ""
    ratio: float = -1.0
    style: str = "gear"
    id: str = field(default_factory=new_id)
    kind: str = "coupling"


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

    A ``slider`` lets body B move along ``axis`` (world axes at the start) through the
    point on A and nothing else: no turning relative to A. Its motor modes are speed
    (m/s), force (N) and position (a servo, m from the start); ``motor_torque`` is then
    the force or the force limit and ``motor_position`` the target position.

    Pins and sliders may have end stops, ``limit_lo`` and ``limit_hi`` (° or m from the
    start, None for no stop on that side). Stops push only at the end, like a rope.
    """

    def sprung(self) -> bool:
        return self.kind in JOINT_KINDS and (self.joint_stiffness > 0 or self.joint_damping > 0)

    def limited(self) -> bool:
        return self.kind in JOINT_KINDS and (self.limit_lo is not None
                                             or self.limit_hi is not None)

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
    servo_damping: float = 5.0  # N·m·s/rad (slider: N·s/m)
    motor_position: Number = 0.0  # slider servo target, m from the start
    motor_on: bool = True
    # end stops (pin: ° from the start, slider: m from the start); None: no stop that side
    limit_lo: float | None = None
    limit_hi: float | None = None
    # a spring and damper in the joint itself (pin: N·m/rad, ° and N·m·s/rad; slider: N/m,
    # m and N·s/m), pushing it back to its rest angle or position from the start
    joint_stiffness: float = 0.0
    joint_rest: Number = 0.0
    joint_damping: float = 0.0  # the motor runs from the start (a rule can switch it)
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
    # friction for particular pairs: [body id, body id or "" for the ground, μ]
    pair_friction: list = field(default_factory=list)


@dataclass
class Scene:
    bodies: list[Body] = field(default_factory=list)
    attachments: list[Attachment] = field(default_factory=list)
    loads: list[Load] = field(default_factory=list)
    variables: list[Variable] = field(default_factory=list)
    rules: list[Rule] = field(default_factory=list)
    settings: Settings = field(default_factory=Settings)
    couplings: list[Coupling] = field(default_factory=list)

    # ---- lookup

    def body(self, body_id: str | None) -> Body | None:
        if body_id is None:
            return None
        return next((b for b in self.bodies if b.id == body_id), None)

    def item(self, item_id: str) -> Body | Attachment | Load | Variable | Rule | Coupling | None:
        for group in (self.bodies, self.attachments, self.loads, self.variables, self.rules,
                      self.couplings):
            for it in group:
                if it.id == item_id:
                    return it
        return None

    def body_name(self, body_id: str | None) -> str:
        b = self.body(body_id)
        return b.name if b else "Ground"

    def unique_name(self, prefix: str) -> str:
        taken = {it.name for it in (*self.bodies, *self.attachments, *self.loads,
                                    *self.variables, *self.rules, *self.couplings)}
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

    def add_coupling(self, joint_a: str, joint_b: str, **kw) -> Coupling:
        a, b = self.item(joint_a), self.item(joint_b)
        if "style" not in kw:
            kw["style"] = "gear" if a.kind == b.kind == "pin" else "rack"
        if "ratio" not in kw:
            # gears of equal size; a 5 cm pinion (m/rad), or its inverse (rad/m)
            kw["ratio"] = (-1.0 if kw["style"] == "gear" else 1.0 if kw["style"] == "belt"
                           else 0.05 if a.kind == "pin" else 20.0)
        cp = Coupling(name=self.unique_name(kw["style"].capitalize()), joint_a=joint_a,
                      joint_b=joint_b, **kw)
        self.couplings.append(cp)
        return cp

    def add_attachment(self, kind: str, **kw) -> Attachment:
        if kind == "slider":  # linear motor gains sized for newtons and metres
            for key, value in (("motor_torque", 100.0), ("motor_gain", 50.0),
                               ("servo_stiffness", 2000.0), ("servo_damping", 100.0)):
                kw.setdefault(key, value)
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
        self.settings.pair_friction = [row for row in self.settings.pair_friction
                                       if item_id not in (row[0], row[1])]
        # a coupling goes with either of its joints
        joints = {a.id for a in self.attachments}
        self.couplings = [cp for cp in self.couplings if cp.id != item_id
                          and cp.joint_a in joints and cp.joint_b in joints]
        # actions on anything that is gone go too
        alive = {it.id for it in (*self.attachments, *self.loads, *self.variables,
                                  *self.couplings)}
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

    def group(self, body_ids: list[str]) -> tuple[Body | None, str]:
        """Join bodies into one rigid compound body. Returns (the group, "") or (None, why).

        Its frame is at the parts' combined centre of mass, turned like the world. What
        was attached to or loaded on a part moves onto the group at the same point;
        attachments between two of its parts go (they are rigid now).
        """
        parts = [self.body(i) for i in body_ids]
        if len(parts) < 2 or None in parts:
            return None, "Pick at least two bodies to group."
        if any(b.driven for b in parts):
            return None, "A body that follows a path can't be grouped; turn its path off first."
        if len({b.fixed for b in parts}) > 1:
            return None, "Group bodies that are all fixed, or all free to move."
        if any(b.is_group for b in parts):
            return None, "Ungroup a group before putting it in another."
        if any(b.is_mesh for b in parts):
            return None, "Imported meshes can't be grouped yet."
        if any(b.mass_formula for b in parts):
            return None, ("A body whose mass follows a formula can't be grouped; give it a "
                          "fixed mass first.")
        mass = sum(b.mass for b in parts)
        com = sum(b.mass * np.asarray(b.position, float) for b in parts) / mass
        group = Body(name=self.unique_name("Group"), shape="group",
                     position=[float(v) for v in com],
                     mass=mass, fixed=parts[0].fixed, color=parts[0].color)
        for b in parts:
            part = Body(**{f.name: getattr(b, f.name) for f in fields(Body)})
            part.position = [float(v) for v in np.asarray(b.position, float) - com]
            part.parts = []
            group.parts.append(part)
        group.size = [float(v) for v in _group_extent(group)]
        ids = set(body_ids)
        removed = []
        for a in list(self.attachments):
            if a.body_a in ids and a.body_b in ids:
                self.attachments.remove(a)
                removed.append(a.name)
                continue
            for end, point in (("body_a", "point_a"), ("body_b", "point_b")):
                old = self.body(getattr(a, end))
                if old is not None and old.id in ids:
                    setattr(a, point, [float(v) for v in
                                       group.to_local(old.to_world(getattr(a, point)))])
                    setattr(a, end, group.id)  # joint axes are in world axes: unchanged
        for ld in self.loads:
            old = self.body(ld.body)
            if old is not None and old.id in ids:
                ld.point = [float(v) for v in group.to_local(old.to_world(ld.point))]
                if ld.frame == "body":
                    ld.direction = list(old.matrix() @ np.asarray(ld.direction, float))
                ld.body = group.id
        rows = []
        for a, b, mu in self.settings.pair_friction:
            a2, b2 = (group.id if a in ids else a), (group.id if b in ids else b)
            if a2 != b2 and [a2, b2, mu] not in rows:
                rows.append([a2, b2, mu])
        self.settings.pair_friction = rows
        index = min(self.bodies.index(b) for b in parts)
        self.bodies = [b for b in self.bodies if b.id not in ids]
        self.bodies.insert(index, group)
        alive = {it.id for it in (*self.attachments, *self.loads, *self.variables,
                                  *self.couplings)}
        joints = {a.id for a in self.attachments}
        self.couplings = [cp for cp in self.couplings
                          if cp.joint_a in joints and cp.joint_b in joints]
        for r in self.rules:
            r.actions = [x for x in r.actions if x.kind in ("pause", "set") or x.target in alive]
        note = f" ({', '.join(removed)} joined two of its parts, so it went.)" if removed else ""
        return group, note

    def ungroup(self, group_id: str) -> list[Body]:
        """Split a group back into its parts where they are now. What was attached to or
        loaded on the group goes to the part nearest each point."""
        g = self.body(group_id)
        if g is None or not g.is_group:
            return []
        rot = g.matrix()
        parts = []
        for part in g.parts:
            b = Body(**{f.name: getattr(part, f.name) for f in fields(Body)})
            b.position = [float(v) for v in g.to_world(part.position)]
            b.rotation = [float(v) for v in matrix_to_euler_xyz(rot @ part.matrix())]
            b.fixed = g.fixed
            if any(x.name == b.name for x in self.bodies if x.id != g.id):
                b.name = self.unique_name(b.shape.capitalize())
            parts.append(b)

        def nearest(world) -> Body:
            return min(parts, key=lambda b: float(np.linalg.norm(b.to_world(
                np.clip(b.to_local(world), -np.asarray(_half(b)), np.asarray(_half(b))))
                - np.asarray(world, float))) + 1e-9 * float(np.linalg.norm(
                np.asarray(b.position, float) - np.asarray(world, float))))

        for a in self.attachments:
            for end, point in (("body_a", "point_a"), ("body_b", "point_b")):
                if getattr(a, end) == g.id:
                    world = g.to_world(getattr(a, point))
                    b = nearest(world)
                    setattr(a, point, [float(v) for v in b.to_local(world)])
                    setattr(a, end, b.id)
        for ld in self.loads:
            if ld.body == g.id:
                world = g.to_world(ld.point)
                b = nearest(world)
                if ld.frame == "body":
                    ld.direction = list(b.matrix().T @ g.matrix() @ np.asarray(ld.direction,
                                                                                float))
                ld.point = [float(v) for v in b.to_local(world)]
                ld.body = b.id
        rows = []
        for a, b2, mu in self.settings.pair_friction:
            for x in parts if a == g.id else [None]:
                for y in parts if b2 == g.id else [None]:
                    rows.append([x.id if x else a, y.id if y else b2, mu])
        self.settings.pair_friction = rows
        index = self.bodies.index(g)
        self.bodies[index:index + 1] = parts
        return parts

    def snap_together(self, attachment_id: str) -> str:
        """Move body B, keeping its rotation, so its anchor meets body A's anchor exactly.

        Returns "" when done, else why it can't be done.
        """
        a = self.item(attachment_id)
        b = self.body(getattr(a, "body_b", None))
        if b is None:
            return "Body B is the ground, which can't move."
        if b.fixed:
            return f"{b.name} is fixed in place, so it can't be moved to meet the other end."
        if b.driven:
            return f"{b.name} follows a path, so it can't be moved to meet the other end."
        target = self.world_point(a.body_a, a.point_a)
        b.position = list(np.asarray(b.position, float) + target - b.to_world(a.point_b))
        return ""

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
            bodies=[build(Body, {**d, "parts": [build(Body, p) for p in d.get("parts", [])]})
                    for d in data.get("bodies", [])],
            attachments=[build(Attachment, d) for d in data.get("attachments", [])],
            loads=[build(Load, d) for d in data.get("loads", [])],
            variables=[build(Variable, d) for d in data.get("variables", [])],
            rules=[build(Rule, {**d, "actions": [build(Action, a) for a in d.get("actions", [])]})
                   for d in data.get("rules", [])],
            settings=build(Settings, data.get("settings", {})),
            couplings=[build(Coupling, d) for d in data.get("couplings", [])],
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


# --------------------------------------------------------------------- snap points

_SIDES = {0: ("Left", "Right"), 1: ("Front", "Back"), 2: ("Bottom", "Top")}


def snap_points(b: Body) -> list[tuple[str, np.ndarray]]:
    """Named points on a body, in its own frame: where attachments and loads can snap.

    Box: face centres, edge middles, corners and the centre. Cylinder: both end centres,
    the axis centre, 8 points round each end rim and 8 round the middle of the side.
    Sphere: the centre and the 6 poles. Names use the body's own axes: right/left = +x/-x,
    back/front = +y/-y, top/bottom = +z/-z.
    """
    if b.is_group:
        return _group_snap_points(b)
    if b.is_mesh:
        from physics_sim.mesh import cached_snap_points

        return [(n, p.copy()) for n, p in cached_snap_points(b._mesh_key(), b.mesh_vertices)]
    out: list[tuple[str, np.ndarray]] = [("Centre", np.zeros(3))]
    if b.shape == "box":
        half = np.asarray(b.size, float) / 2
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1):
                for sz in (-1, 0, 1):
                    signs = (sx, sy, sz)
                    nonzero = [i for i in (2, 1, 0) if signs[i]]
                    if not nonzero:
                        continue
                    words = [_SIDES[i][(signs[i] + 1) // 2] for i in nonzero]
                    kind = {1: "face centre", 2: "edge middle", 3: "corner"}[len(nonzero)]
                    name = " ".join(words) + " " + kind
                    out.append((name[0] + name[1:].lower(), np.array(signs, float) * half))
    elif b.shape == "cylinder":
        r, h = float(b.size[0]), float(b.size[1]) / 2
        out += [("Top end centre", np.array([0.0, 0.0, h])),
                ("Bottom end centre", np.array([0.0, 0.0, -h]))]
        for label, z in (("Top rim", h), ("Bottom rim", -h), ("Side middle", 0.0)):
            for k in range(8):
                ang = math.radians(45 * k)
                out.append((f"{label} {45 * k}°",
                            np.array([r * math.cos(ang), r * math.sin(ang), z])))
    else:
        r = float(b.size[0])
        for i in (2, 1, 0):
            for sign in (1, -1):
                v = np.zeros(3)
                v[i] = sign * r
                out.append((f"{_SIDES[i][(sign + 1) // 2]} pole", v))
    return out


def _group_snap_points(b: Body) -> list[tuple[str, np.ndarray]]:
    out: list[tuple[str, np.ndarray]] = [("Centre", np.zeros(3))]
    for part in b.parts:
        for name, local in snap_points(part):
            out.append((f"{part.name}: {name[0].lower()}{name[1:]}", part.to_world(local)))
    return out


def snap_point(b: Body, name: str) -> np.ndarray | None:
    """The local point of a named snap point, or None."""
    return next((p.copy() for n, p in snap_points(b) if n == name), None)


def snap_name(b: Body | None, local, tol: float = 1e-9) -> str:
    """The name of the snap point at local (within tol), or "custom"."""
    if b is None:
        return "custom"
    p = np.asarray(local, float)
    for name, q in snap_points(b):
        if np.max(np.abs(q - p)) <= tol * max(1.0, float(np.max(np.abs(q)))):
            return name
    return "custom"


def _half(b: Body) -> list[float]:
    """Half extents of a primitive body's bounding box in its own frame."""
    if b.shape == "box":
        return [v / 2 for v in b.size]
    if b.shape == "cylinder":
        return [b.size[0], b.size[0], b.size[1] / 2]
    if b.is_group:
        return [v / 2 for v in b.size]
    return [b.size[0]] * 3


def _group_extent(g: Body) -> np.ndarray:
    """Size of the box round a group's parts, in its own frame, centred on its origin
    (so it is at least as big as the parts on every side)."""
    reach = np.zeros(3)
    for part in g.parts:
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                            for sz in (-1, 1)]) * np.asarray(_half(part))
        world = (part.matrix() @ corners.T).T + np.asarray(part.position, float)
        reach = np.maximum(reach, np.abs(world).max(axis=0))
    return 2 * reach


class DragModel:
    """A body's drag coefficient and exposed area for any direction in its own frame,
    worked out once: the same values as :func:`shape_drag` (and a mesh's silhouette), but
    cheap enough to ask every time step.

    For a box both are sums over its faces weighted by |u_i|, so Cd·A and A are dot
    products with |u|; a cylinder splits into its end and side the same way.
    """

    def __init__(self, b: Body):
        self.fixed_cd = None if b.auto_drag else float(b.drag_coefficient)
        self.kind = "sphere" if b.shape == "sphere" else (
            "cylinder" if b.shape == "cylinder" else "box")
        size = b.size
        if self.kind == "sphere":
            r = max(size[0], 1e-6)
            self.area0, self.cd0 = math.pi * r * r, SPHERE_CD
        elif self.kind == "cylinder":
            r, length = max(size[0], 1e-6), max(size[1], 1e-6)
            ratio = length / (2 * r)
            self.end, self.side = math.pi * r * r, 2 * r * length
            self.cd_end = _lookup(_CYL_AXIAL_CD, ratio)
            self.cd_side = _lookup(_CYL_CROSS_CD, ratio)
        else:
            dims = [max(v, 1e-6) for v in size[:3]]
            faces = [dims[(i + 1) % 3] * dims[(i + 2) % 3] for i in range(3)]
            self.faces = np.array(faces)
            self.face_cda = np.array([faces[i] * _lookup(_FACE_CD, dims[i] / math.sqrt(faces[i]))
                                      for i in range(3)])
        self.silhouette = None
        if b.is_mesh:  # its own silhouette: half the sum of |n·u|·area over its hull
            from physics_sim.mesh import convex_hull

            hv, hf = convex_hull(np.asarray(b.mesh_vertices, float))
            self.silhouette = 0.5 * np.cross(hv[hf[:, 1]] - hv[hf[:, 0]],
                                             hv[hf[:, 2]] - hv[hf[:, 0]])

    def __call__(self, local) -> tuple[float, float]:
        u = np.abs(np.asarray(local, float))
        n = math.sqrt(float(u @ u))
        u = u / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])
        if self.kind == "sphere":
            cd, area = self.cd0, self.area0
        elif self.kind == "cylinder":
            cos = float(u[2])
            sin = math.sqrt(max(0.0, 1 - cos * cos))
            end, side = self.end * cos, self.side * sin
            area = end + side
            cd = (end * self.cd_end + side * self.cd_side) / area
        else:
            area = float(self.faces @ u)
            cd = float(self.face_cda @ u) / area
        if self.silhouette is not None:
            area = float(0.5 * np.abs(self.silhouette @ u).sum())
        return (cd if self.fixed_cd is None else self.fixed_cd), area
