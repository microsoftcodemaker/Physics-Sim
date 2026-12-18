"""Compile a :class:`Scene` into a MuJoCo model and run it.

How each attachment maps onto MuJoCo:

  pin    two ``connect`` equality constraints on the hinge axis (a loop-safe hinge); with
         end stops, a hidden carriage on a limited ``hinge`` joint instead, like a slider
  ball   one ``connect`` equality at the anchor: the bodies keep every turn
  slider a hidden, nearly massless carriage on a ``slide`` joint fixed to body A (or the
         ground), with body B welded to it: B keeps one freedom, along the axis
  weld   a ``weld`` equality constraint
  spring a spatial tendon with stiffness, damping and rest length
  rope   a spatial tendon with an upper length limit (pulls only, goes slack)
  rod    a spatial tendon held at a fixed length by a ``tendon`` equality

Every moving body has a free joint; fixed bodies are static. A driven body is welded
(or, position only, connected) to an invisible mocap target that is moved along its
path every step, aimed ahead by twice the weld's time constant so it doesn't lag. Loads, air drag
(F = ½ ρ Cd A v², with Cd and A from each body's shape and direction of travel) and
motors are applied as external forces each step.

Formulas (see :mod:`physics_sim.expressions`) are worked out at the start of every
step, in this order: pin angles, formula variables (each after the ones it needs),
rules (whose actions take effect in the same step), then loads, motors, attachment
lengths and body masses that use them. A body's mass is set in the model each step,
its inertia scaled with it (same shape); the mass gained or lost moves with the body,
so it gives no push of its own.
"""

from __future__ import annotations

import csv
import functools
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import quoteattr

import mujoco
import numpy as np

from physics_sim.expressions import (
    Evaluator,
    FormulaError,
    fixed_value,
    is_formula,
    order_formulas,
)
from physics_sim.profiles import TableError, check_table, table_value
from physics_sim.scene import (
    ACTION_LABELS,
    Attachment,
    Body,
    Coupling,
    DragModel,
    Load,
    Scene,
    cross3,
    matrix_to_euler_xyz,
    matrix_to_quat,
)

GROUND_DEPTH = 0.2  # m, thickness of the ground slab below z = 0
PIN_HALF_SPAN = 0.05  # m between the hinge's anchor and each of its two connect points
# A carriage (slider; pin with stops or in a coupling), as a fraction of body B's mass and
# of its inertia about the joint. It adds that much inertia (its weight is cancelled), so
# motion is 0.1 % slow; lighter would be more exact, but MuJoCo softens a constraint to a
# very light body, so the joint would give more.
CARRIAGE_MASS = 1e-3
CARRIAGE_IMP = '"0.9999 0.9999 0.001 0.5 2"'  # solimp of carriage welds and couplings
_YZX, _ZXY = [1, 2, 0], [2, 0, 1]  # columns for a cross product: (a × b) = a_yzx b_zxy - ...

DRIVEN_FIELDS = {  # attachment fields that may hold a formula, by kind
    "pin": ("motor_speed", "motor_torque", "motor_angle", "joint_rest"),
    "slider": ("motor_speed", "motor_torque", "motor_position", "joint_rest"),
    "spring": ("rest_length",),
    "rope": ("length",),
    "rod": ("length",),
}


def _f(values) -> str:
    return " ".join(f"{float(v):.9g}" for v in values)


def turn_matrix(deg) -> np.ndarray:
    """Turns about the world x, then y, then z axes (degrees) as a 3x3 matrix."""
    ax, ay, az = (math.radians(float(v)) for v in deg)
    cx, sx, cy, sy, cz, sz = (math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay),
                              math.cos(az), math.sin(az))
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def drive_time_constant(timestep: float) -> float:
    """How quickly a driven body's weld pulls it onto its path (s)."""
    return 2 * timestep


def is_driven(b: Body) -> bool:
    return b.driven and not b.fixed


def has_mass_formula(b: Body) -> bool:
    """A moving body whose mass follows a formula (a fixed body's mass plays no part)."""
    return bool(str(b.mass_formula).strip()) and not b.fixed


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


class LoadSignal:
    """A load's value over time: call it with t for (vector, value).

    The vector is in the load's frame (world, or the body's own axes). The value is
    the signed magnitude for an expression or a one-column table, and the vector's
    length for an x, y, z table. ``ev`` supplies the names a formula may use (just
    t and math without one); ``update`` runs after the time is set, before the formula.
    """

    def __init__(self, ld: Load, ev: Evaluator | None = None, update=None):
        self.load = ld
        self.ev = ev or Evaluator()
        self.update = update
        self.direction = _unit(ld.direction)
        self.table = None
        if ld.uses_table():
            try:
                self.table = check_table(ld.table)
            except TableError as exc:
                raise SceneError(f"{ld.name}: {exc}") from exc
        else:
            try:
                self.code = self.ev.compile(ld.magnitude, ld.name)
            except FormulaError as exc:
                raise SceneError(str(exc)) from None

    @property
    def is_vector(self) -> bool:
        return self.table is not None and self.table.shape[1] == 4

    def __call__(self, t: float) -> tuple[np.ndarray, float]:
        ld = self.load
        if self.table is None:
            self.ev.set_time(t)
            try:
                if self.update is not None:
                    self.update()
                value = self.ev.eval(self.code)
            except FormulaError as exc:
                raise SceneError(str(exc)) from None
            return self.direction * value, value
        row = table_value(self.table, t, ld.interpolation, ld.repeat) * ld.table_scale
        if row.size == 3:
            return row, float(np.linalg.norm(row))
        return self.direction * float(row[0]), float(row[0])


class ScenePreview:
    """Works out a scene's formulas without simulating, for previews in the editor.

    Readings of the simulation (``Box1.vx`` …) count as 0 here.
    """

    def __init__(self, scene: Scene, dt: float = 0.001):
        ev = self.ev = Evaluator(dt)
        for b in scene.bodies:  # a body's mass is known before simulating: its start value
            ev.add_item(b.name, "body", lambda q, b=b: float(b.mass) if q == "mass" else 0.0)
        for ld in scene.loads:
            ev.add_item(ld.name, "load", lambda q: 0.0)
        for a in scene.attachments:
            ev.add_item(a.name, a.kind, lambda q: 0.0)
        for r in scene.rules:
            ev.add_item(r.name, "rule", lambda q: -1.0 if q == "last" else 0.0)
        for cp in scene.couplings:
            ev.add_item(cp.name, "coupling", lambda q: 0.0)
        for v in scene.variables:
            ev.add_variable(v.name, v.value, formula=v.kind == "formula")
        formulas = {v.name: v.formula for v in scene.variables if v.kind == "formula"}
        self._order = [(n, ev.compile(formulas[n], n)) for n in order_formulas(ev, formulas)]

    def update(self) -> None:
        for name, code in self._order:
            self.ev.ns[name] = self.ev.eval(code)

    def signal(self, ld: Load) -> LoadSignal:
        return LoadSignal(ld, self.ev, self.update)

    def value(self, text, label: str, t: float = 0.0) -> float:
        """One formula's value at time t (variables worked out first)."""
        code = self.ev.compile(text, label)
        self.ev.set_time(t)
        self.update()
        return self.ev.eval(code)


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
    length: float = 0.0  # rest length (spring) or length (rope, rod) at the start
    start_distance: float = 0.0  # spring, rope, rod: distance between the ends at the start
    anchor2: np.ndarray | None = None  # slider: rail point in body2's frame (world: ground)
    slide_qadr: int = -1  # slider: the carriage joint's position and velocity indices
    slide_dof: int = -1
    carriage: int = -1  # slider: MuJoCo body id of the carriage
    joint_id: int = -1  # the carriage's MuJoCo joint (slider, limited pin)


def build_mjcf(scene: Scene) -> tuple[str, list[_Constraint]]:
    s = scene.settings
    bodies_xml: list[str] = []
    world_sites: list[str] = []
    sites: dict[str, list[str]] = {b.id: [] for b in scene.bodies}
    tendons: list[str] = []
    equalities: list[str] = []
    excludes: list[str] = []
    constraints: list[_Constraint] = []
    # Stiff joints: MuJoCo's default constraints are soft enough to sag visibly.
    # The time constant cannot go below two time steps.
    stiff = f'"{max(4 * s.timestep, 0.002):.9g} 1"'
    imp = '"0.99 0.999 0.001 0.5 2"'
    coupled = coupled_joints(scene)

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

        if a.kind in ("pin", "weld", "slider", "ball"):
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
            if has_carriage(a, coupled):
                # a carriage on a real joint fixed to body2 (or the world), body1 welded to
                # it as it stands: body1 keeps that one freedom relative to body2, and
                # MuJoCo's joint limits give exact one-sided end stops
                anchor2 = second.to_local(anchor_world) if second else anchor_world
                axis2 = (second.matrix().T @ _unit(a.axis)) if second else _unit(a.axis)
                c.anchor2 = np.asarray(anchor2, float)
                # 0.1 % of body1's mass, and of its inertia about the axis: a much lighter
                # carriage lets MuJoCo's weld and stop give way
                mass = max(CARRIAGE_MASS * first.mass, 1e-6)
                inertia = max(CARRIAGE_MASS * first.inertia_about(anchor_world, a.axis),
                              mass * 1e-4)
                jtype = "slide" if a.kind == "slider" else "hinge"
                stops = ""
                if a.limited():
                    scale = 1.0 if a.kind == "slider" else math.pi / 180
                    lo = a.limit_lo * scale if a.limit_lo is not None else -1e6
                    hi = a.limit_hi * scale if a.limit_hi is not None else 1e6
                    stops = (f' limited="true" range="{lo:.12g} {max(hi, lo):.12g}"'
                             f' solreflimit={stiff} solimplimit={imp}')
                spring = ""
                if a.sprung():
                    # MuJoCo's own joint spring and damper (the damping is integrated
                    # implicitly, so it stays stable); a formula rest is set every step
                    scale = 1.0 if a.kind == "slider" else math.pi / 180
                    rest = fixed_value(a.joint_rest) or 0.0  # a formula: set at the start
                    spring = (f' stiffness="{a.joint_stiffness:.12g}" damping='
                              f'"{a.joint_damping:.12g}" springref="{rest * scale:.12g}"')
                carriage = (
                    f'<body name="c_{a.id}" pos="{_f(anchor2)}" gravcomp="1">'
                    f'<joint name="j_{a.id}" type="{jtype}" axis="{_f(axis2)}"{stops}{spring}/>'
                    f'<inertial pos="0 0 0" mass="{mass:.9g}" '
                    f'diaginertia="{inertia:.9g} {inertia:.9g} {inertia:.9g}"/></body>'
                )
                (sites[second.id] if second else world_sites).append(carriage)
                # stiffer than other joints: the carriage is so light that MuJoCo's usual
                # softness (scaled by inverse mass) would let it drift from body1
                equalities.append(f'<weld name="e_{a.id}" body1="b_{first.id}" '
                                  f'body2="c_{a.id}" solimp={CARRIAGE_IMP}/>')
            elif a.kind == "pin":
                for sign in (-1, 1):
                    p = anchor1 + sign * PIN_HALF_SPAN * axis1
                    equalities.append(f'<connect name="e_{a.id}_{sign}" {b1} anchor="{_f(p)}"/>')
            elif a.kind == "ball":
                equalities.append(f'<connect name="e_{a.id}" {b1} anchor="{_f(anchor1)}"/>')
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
        # a formula's value is set when the simulation starts; build with the distance
        fixed = fixed_value(a.rest_length if a.kind == "spring" else a.length)
        if a.kind == "spring":
            length = fixed if fixed is not None and fixed >= 0 else dist
            attrs = f'stiffness="{a.stiffness:.9g}" damping="{a.damping:.9g}" springlength="{length:.9g}"'
        elif a.kind == "rope":
            length = fixed if fixed is not None and fixed >= 0 else dist
            attrs = f'limited="true" range="0 {max(length, 1e-6):.9g}" damping="{a.damping:.9g}"'
        elif a.kind == "rod":
            length = fixed if fixed is not None and fixed >= 0 else dist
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
        c = _Constraint(a, a.body_a, a.body_b, np.zeros(3), np.zeros(3), length=length,
                        start_distance=dist)
        constraints.append(c)

    for b in scene.bodies:
        bodies_xml.append(_body_xml(b, sites[b.id]))
        if is_driven(b):
            # the target the body is held to; moved along the path every step
            quat = matrix_to_quat(b.matrix())
            bodies_xml.append(f'<body name="m_{b.id}" mocap="true" pos="{_f(b.position)}" '
                              f'quat="{_f(quat)}"/>')
            # a driven body is a support: the path holds it, not the ground or fixed bodies
            excludes.append(f'<exclude body1="world" body2="b_{b.id}"/>')
            excludes += [f'<exclude body1="b_{f.id}" body2="b_{b.id}"/>'
                         for f in scene.bodies if f.fixed]
            ref = f'solref="{drive_time_constant(s.timestep):.9g} 1"'
            if b.drive_rotation:
                equalities.append(f'<weld name="d_{b.id}" body1="b_{b.id}" body2="m_{b.id}" {ref}/>')
            else:
                equalities.append(f'<connect name="d_{b.id}" body1="b_{b.id}" body2="m_{b.id}" '
                                  f'anchor="0 0 0" {ref}/>')

    ground = ""
    if s.ground:
        # a slab rather than a plane: MuJoCo planes are infinite, and bodies should be
        # able to fall off the edge that is drawn
        half = max(s.ground_size, 0.01) / 2
        ground = (
            f'<geom name="ground" type="box" size="{half:.9g} {half:.9g} {GROUND_DEPTH / 2:.9g}" '
            f'pos="0 0 {-GROUND_DEPTH / 2:.9g}" '
            f'friction="{s.ground_friction:.9g} 0.005 0.0001" rgba="0.8 0.8 0.8 1"/>'
        )
    built = {c.attachment.id for c in constraints}
    for cp in scene.couplings:
        ja, jb = scene.item(cp.joint_a), scene.item(cp.joint_b)
        for j in (ja, jb):
            if j is None or getattr(j, "kind", None) not in ("pin", "slider"):
                raise SceneError(f"{cp.name}: couples pins and sliders; pick two of them.")
            if j.id not in built:
                raise SceneError(f"{cp.name}: {j.name} joins two fixed bodies, so it can't "
                                 "move, and the coupling would lock the other joint.")
        if ja.id == jb.id:
            raise SceneError(f"{cp.name}: pick two different joints.")
        # joint B = ratio × joint A, both from the start (joint1 = poly(joint2) in MuJoCo)
        equalities.append(f'<joint name="g_{cp.id}" joint1="j_{jb.id}" joint2="j_{ja.id}" '
                          f'polycoef="0 {float(cp.ratio):.12g} 0 0 0" solimp={CARRIAGE_IMP}/>')
    pairs = _contact_pairs(scene, excludes)
    assets = [x for b in scene.bodies for x in _mesh_assets(b)]
    xml = f"""<mujoco model="scene">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{s.timestep:.9g}" gravity="{_f(s.gravity)}" integrator="implicitfast"
          cone="elliptic"/>
  <default>
    <equality solref={stiff} solimp={imp}/>
    <tendon solreflimit={stiff} solimplimit={imp}/>
  </default>
  <asset>{"".join(assets)}</asset>
  <worldbody>
    {ground}
    {"".join(world_sites)}
    {"".join(bodies_xml)}
  </worldbody>
  <contact>{"".join(pairs)}{"".join(excludes)}</contact>
  <tendon>{"".join(tendons)}</tendon>
  <equality>{"".join(equalities)}</equality>
</mujoco>"""
    return xml, constraints


def coupled_joints(scene: Scene) -> set[str]:
    """Ids of the joints some coupling links."""
    return {j for cp in scene.couplings for j in (cp.joint_a, cp.joint_b)}


def has_carriage(a, coupled: set[str] = frozenset()) -> bool:
    """Built on a hidden carriage joint: every slider, and pins with end stops, a joint
    spring or damper, or in a coupling (all of which act on a real joint's coordinate)."""
    return a.kind == "slider" or (a.kind == "pin" and (a.limited() or a.sprung()
                                                       or a.id in coupled))


def eq_names(a, coupled: set[str] = frozenset()) -> list[str]:
    """The MuJoCo equalities an attachment became."""
    if a.kind == "pin" and not has_carriage(a, coupled):
        return [f"e_{a.id}_{s}" for s in (-1, 1)]
    if a.kind in ("pin", "slider", "weld", "rod", "ball"):
        return [f"e_{a.id}"]
    return []


def attach_slider(m, c: _Constraint) -> None:
    """Look up a carriage joint (slider, limited pin) in a built model."""
    j = m.joint(f"j_{c.attachment.id}")
    c.slide_qadr, c.slide_dof = int(j.qposadr[0]), int(j.dofadr[0])
    c.joint_id = int(j.id)
    c.carriage = m.body(f"c_{c.attachment.id}").id


# ------------------------------------------------------------------ contact materials

CONTACT_STEPS = 20  # a bouncy contact lasts about this many time steps
BOUNCE_IMP = '"0.9999 0.9999 0.001 0.5 2"'


def _unit_restitution(zeta: float) -> float:
    """Restitution of a unit spring-damper contact that can only push: x'' = -x - 2ζx',
    from x = 0, x' = 1, until the push x + 2ζx' falls to zero (it lets go early, so the
    bounce is higher than the textbook exp(-πζ/√(1-ζ²)))."""
    x, v, dt = 0.0, 1.0, 1.5e-3
    for _ in range(20000):
        v += (-x - 2 * zeta * v) * dt
        x += v * dt
        if x + 2 * zeta * v <= 0 or x <= 0:
            return -v
    return 0.0


@functools.lru_cache(maxsize=256)
def bounce_damping(e: float) -> float:
    """The damping ratio whose contact bounces back with restitution e."""
    lo, hi = 0.0, 3.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _unit_restitution(mid) > e else (lo, mid)
    return 0.5 * (lo + hi)


def contact_solref(e: float, timestep: float) -> str:
    """MuJoCo's direct form (-stiffness -damping, per unit mass) for a contact with
    restitution e, lasting about CONTACT_STEPS steps."""
    e = min(max(e, 0.01), 0.99)
    w0 = math.pi / (CONTACT_STEPS * timestep)
    return f'"{-w0 * w0:.9g} {-2 * bounce_damping(round(e, 4)) * w0:.9g}"'


def _contact_pairs(scene: Scene, excludes: list[str]) -> list[str]:
    """Explicit contacts where a pair needs its own material: a bouncy body (restitution),
    or a friction set for that pair. The automatic contact between them is excluded."""
    s = scene.settings
    taken = {frozenset(re.findall(r'body[12]="([^"]+)"', x)) for x in excludes}
    override = {}
    for a, b, mu in s.pair_friction:
        override[frozenset((f"b_{a}", f"b_{b}" if b else "world"))] = float(mu)
    # every solid: (its MuJoCo body, geom, the scene body or part it is, the scene body)
    solids = [(f"b_{b.id}", geom, part, b) for b in scene.bodies for geom, part in _geoms(b)]
    if s.ground:
        solids.append(("world", "ground", None, None))
    out = []
    for i, (body1, geom1, b1, owner1) in enumerate(solids):
        for body2, geom2, b2, owner2 in solids[i + 1:]:
            key = frozenset((body1, body2))
            if body1 == body2 or key in taken:
                continue  # one body, joined, or a driven body and its supports: no contact
            static1 = owner1 is None or owner1.fixed
            static2 = owner2 is None or owner2.fixed
            if static1 and static2:
                continue
            bounces = [b.restitution for b in (b1, b2) if b is not None and b.restitution > 0]
            if not bounces and key not in override:
                continue
            mus = [b.friction if b is not None else s.ground_friction for b in (b1, b2)]
            mu = override.get(key, max(mus))
            rolls = [b.rolling_friction for b in (b1, b2) if b is not None]
            roll = max([1e-4, *rolls])
            condim = 6 if max(rolls, default=0.0) > 0 else 3
            material = ""
            if bounces:
                e = sum(bounces) / len(bounces)  # two bouncy bodies: the average
                material = (f' solref={contact_solref(e, s.timestep)}'
                            f' solimp={BOUNCE_IMP}')
            out.append(f'<pair geom1="{geom1}" geom2="{geom2}" condim="{condim}" '
                       f'friction="{mu:.9g} {mu:.9g} 0.005 {roll:.9g} {roll:.9g}"{material}/>')
            excludes.append(f'<exclude body1="{body1}" body2="{body2}"/>')
    return out


def _geoms(b: Body) -> list[tuple[str, Body]]:
    """(geom name, the body or part it is) of each solid a body is made of."""
    if b.is_group:
        return [(f"g_{b.id}_{k}", part) for k, part in enumerate(b.parts)]
    if b.is_mesh and b.mesh_pieces:
        # convex pieces of a concave mesh, sharing its mass by volume
        from physics_sim.mesh import solid_properties

        vols = [solid_properties(v, f)[0] for v, f in b.mesh_pieces]
        out = []
        for k, ((v, f), vol) in enumerate(zip(b.mesh_pieces, vols, strict=True)):
            piece = _massless(b)
            piece.mesh_vertices, piece.mesh_faces = v, f
            piece.mass = b.mass * vol / sum(vols)
            out.append((f"g_{b.id}_{k}", piece))
        return out
    return [(f"g_{b.id}", b)]


def _mesh_assets(b: Body) -> list[str]:
    """The inline MuJoCo <mesh> each mesh geom of a body uses."""
    from physics_sim.mesh import is_closed

    out = []
    for name, part in _geoms(b):
        if part.shape != "mesh":
            continue
        verts = " ".join(f"{x:.9g}" for p in part.mesh_vertices for x in p)
        faces = " ".join(str(int(i)) for t in part.mesh_faces for i in t)
        # exact inertia for a closed surface; otherwise that of its convex hull
        inertia = "exact" if is_closed(np.asarray(part.mesh_faces, int)) else "convex"
        out.append(f'<mesh name="m{name[1:]}" vertex="{verts}" face="{faces}" '
                   f'inertia="{inertia}"/>')
    return out


def _geom_xml(name: str, b: Body, pose: str = "") -> str:
    """One solid: its shape, mass and surface (friction, rolling friction, colour)."""
    if b.shape == "mesh":
        rolls = ' condim="6"' if b.rolling_friction > 0 else ""
        mass = f' mass="{b.mass:.9g}"' if b.mass > 0 else ""
        return (f'<geom name="{name}" type="mesh" mesh="m{name[1:]}"{mass}{pose} '
                f'friction="{b.friction:.9g} 0.005 {max(b.rolling_friction, 1e-4):.9g}"'
                f'{rolls} rgba={quoteattr(_rgba(b.color))}/>')
    if b.shape == "box":
        size = [max(v, 1e-4) / 2 for v in b.size]
    elif b.shape == "cylinder":
        size = [max(b.size[0], 1e-4), max(b.size[1], 1e-4) / 2]
    elif b.shape == "sphere":
        size = [max(b.size[0], 1e-4)]
    else:
        raise SceneError(f"{b.name}: unknown shape '{b.shape}'")
    rolls = ' condim="6"' if b.rolling_friction > 0 else ""
    mass = f' mass="{b.mass:.9g}"' if b.mass > 0 else ""
    return (f'<geom name="{name}" type="{b.shape}" size="{_f(size)}"{mass}{pose} '
            f'friction="{b.friction:.9g} 0.005 {max(b.rolling_friction, 1e-4):.9g}"'
            f'{rolls} rgba={quoteattr(_rgba(b.color))}/>')


def _body_xml(b: Body, sites: list[str]) -> str:
    if b.mass <= 0 and not b.fixed:
        raise SceneError(f"{b.name}: mass must be positive")
    if b.is_group and any(part.mass <= 0 for part in b.parts) and not b.fixed:
        raise SceneError(f"{b.name}: every part needs a positive mass")
    quat = matrix_to_quat(b.matrix())
    joint = "" if b.fixed else f'<freejoint name="j_{b.id}"/>'
    if b.is_group:
        # one MuJoCo body, a geom per part: MuJoCo adds up their masses and inertias
        geoms = "".join(
            _geom_xml(name, part, f' pos="{_f(part.position)}" '
                                  f'quat="{_f(matrix_to_quat(part.matrix()))}"')
            if not b.fixed else
            _geom_xml(name, _massless(part), f' pos="{_f(part.position)}" '
                                             f'quat="{_f(matrix_to_quat(part.matrix()))}"')
            for name, part in _geoms(b))
    else:
        geoms = "".join(_geom_xml(name, _massless(part) if b.fixed else part)
                        for name, part in _geoms(b))
    return (f'<body name="b_{b.id}" pos="{_f(b.position)}" quat="{_f(quat)}">{joint}'
            f'{geoms}{"".join(sites)}</body>')


def _massless(b: Body) -> Body:
    """A fixed body's solid: MuJoCo ignores its mass, so none is written."""
    out = Body(**{k: getattr(b, k) for k in ("name", "shape", "size", "friction",
                                             "rolling_friction", "color", "mesh_vertices",
                                             "mesh_faces")})
    out.mass = 0.0
    return out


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
    angle: float = 0.0  # pin: turn since the start, degrees
    stalled: bool = False  # pin motor held at its torque limit
    target: float | None = None  # pin motor's target (rad/s or °) or a length's target
    broken: bool = False  # broken by a rule: it no longer holds anything
    position: float = 0.0  # slider: travel along the axis since the start (m)
    limit_force: float = 0.0  # end stop push along the axis (pin: N·m about it, slider: N)
    at_limit: bool = False


@dataclass
class _Path:
    """A driven body: its mocap target, drive equality and path formulas."""

    body: Body
    eq_id: int
    mocap_id: int
    codes: list  # six compiled formulas or floats: x, y, z (m), turn x, y, z (°)
    p0: np.ndarray
    r0: np.ndarray
    values: np.ndarray = field(default_factory=lambda: np.zeros(6))
    rate: np.ndarray = field(default_factory=lambda: np.zeros(6))
    at: float = -1.0  # time of values
    force: np.ndarray = field(default_factory=lambda: np.zeros(3))  # drive force on the body
    torque: np.ndarray = field(default_factory=lambda: np.zeros(3))


class Simulation:
    def __init__(self, scene: Scene):
        self.scene = scene.copy()
        self._start_masses()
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
        self._drag_models = {b.id: DragModel(b) for b in self._moving}
        self._setup_drag()
        self._one_readout: tuple = (None, None)  # ((time, attachment id), its readout)
        coupled = coupled_joints(self.scene)
        for c in self._constraints:
            a = c.attachment
            c.eq_ids = [m.equality(n).id for n in eq_names(a, coupled)]
            if a.kind in ("spring", "rope", "rod"):
                c.tendon_id = m.tendon(f"t_{a.id}").id
            if has_carriage(a, coupled):
                attach_slider(m, c)
        # couplings: (coupling, equality id); their loads (on joint A, on joint B)
        self._couplings = [(cp, m.equality(f"g_{cp.id}").id) for cp in self.scene.couplings]
        self._coupling_loads = {cp.id: (0.0, 0.0) for cp in self.scene.couplings}

        self._pending_impulses: set[str] = set()
        self._fired: set[str] = set()
        self._load_values: dict[str, float] = {}
        self._load_vectors: dict[str, np.ndarray] = {}  # world vectors, for arrows
        self._motor_values: dict[str, tuple[float, float]] = {}
        self._motor_state: dict[str, tuple[bool, float | None]] = {}  # stalled, target
        self._readouts: dict[str, Readout] = {}
        self._readouts_at = -1.0
        self._load_on = {ld.id: ld.enabled for ld in self.scene.loads}
        self._motor_on = {a.id: a.motor_on for a in self.scene.attachments}
        self.broken: set[str] = set()  # attachment ids
        self.events: list[tuple[float, str, str]] = []  # (t, rule name, what it did)
        self.pause_requested = False

        mujoco.mj_forward(self.model, self.data)
        # where each pin starts: body1's orientation relative to body2, and the axis in
        # body2's frame; angles are measured from here and unwrapped every step
        self._pin_start: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._pin_quat: dict[str, tuple] = {}
        self._pin_angles: dict[str, float] = {}
        for c in self._constraints:
            if c.attachment.kind == "pin":
                q0 = self._relative_rotation(c)
                self._pin_start[c.attachment.id] = (q0, q0 @ c.axis1)
                self._pin_angles[c.attachment.id] = 0.0
                # the same as quaternions, for the per-step update: the start's relative
                # turn (inverted) and the axis in body2's frame
                w, x, y, z = self._relative_quat(c)
                self._pin_quat[c.attachment.id] = ((w, -x, -y, -z),
                                                   tuple(float(v) for v in q0 @ c.axis1))

        try:
            self._setup_formulas()
        except FormulaError as exc:
            raise SceneError(str(exc)) from None
        from physics_sim.freedom import analyse_model

        self.freedom = analyse_model(self.scene, self.model, self.data, self._constraints)
        if self.freedom.conflicts:
            raise SceneError("\n\n".join(self.freedom.conflicts.values()))
        self._apply_forces(peek=True)  # sets lengths, motor targets and paths for t = 0
        if self._paths:
            self._start_paths()
            mujoco.mj_forward(self.model, self.data)
            self._apply_forces(peek=True)
        mujoco.mj_forward(self.model, self.data)
        self._readouts = self._compute_readouts()

    # ---- formulas

    def _setup_formulas(self) -> None:
        ev = self.ev = Evaluator(self.model.opt.timestep)
        sc = self.scene
        for b in sc.bodies:
            ev.add_item(b.name, "body", lambda q, bid=b.id: self._body_reading(bid, q))
        for a in sc.attachments:
            ev.add_item(a.name, a.kind, lambda q, aid=a.id: self._attachment_reading(aid, q))
        for cp in sc.couplings:
            ev.add_item(cp.name, "coupling", lambda q, cid=cp.id: self._coupling_reading(cid, q))
        for ld in sc.loads:
            ev.add_item(ld.name, "load", lambda q, lid=ld.id: self._load_reading(lid, q))
        for r in sc.rules:
            ev.add_item(r.name, "rule", lambda q, rid=r.id: self._rule_state[rid][q])
        for v in sc.variables:
            ev.add_variable(v.name, v.value, formula=v.kind == "formula")
        formulas = {v.name: v.formula for v in sc.variables if v.kind == "formula"}
        self._var_order = [(n, ev.compile(formulas[n], n)) for n in order_formulas(ev, formulas)]

        self._loads: list[tuple[Load, LoadSignal]] = []
        for ld in sc.loads:
            if sc.body(ld.body) is None:
                raise SceneError(f"{ld.name}: refers to a body that no longer exists")
            self._loads.append((ld, LoadSignal(ld, ev)))

        # attachment fields that hold formulas: (attachment id, field) -> code
        self._driven: dict[tuple[str, str], object] = {}
        for c in self._constraints:
            a = c.attachment
            for name in DRIVEN_FIELDS.get(a.kind, ()):
                value = getattr(a, name)
                if is_formula(value):
                    self._driven[a.id, name] = ev.compile(value, f"{a.name} {name.replace('_', ' ')}")
                else:
                    setattr(a, name, float(value))
        self._compile_rules()
        # bodies whose mass follows a formula: [body, model body, code, mass and inertia
        # as built]; the masses now, of every body, for the mass reading
        m = self.model
        self._masses = []
        for b in sc.bodies:
            if has_mass_formula(b):
                i = self._body_index[b.id]
                self._masses.append((b, i, ev.compile(b.mass_formula, f"{b.name} mass"),
                                     float(m.body_mass[i]), m.body_inertia[i].copy()))
        self._mass_now = {b.id: float(b.mass) for b in sc.bodies}
        self._const_data: mujoco.MjData | None = None
        self._paths: list[_Path] = []
        for b in sc.bodies:
            if not is_driven(b):
                continue
            codes = []
            for i, value in enumerate([*b.path, *b.path_turn]):
                label = f"{b.name} {'move' if i < 3 else 'turn'} {'xyz'[i % 3]}"
                codes.append(ev.compile(value, label) if is_formula(value) else float(value))
            self._paths.append(_Path(
                b, self.model.equality(f"d_{b.id}").id,
                int(self.model.body_mocapid[self.model.body(f"m_{b.id}").id]), codes,
                np.asarray(b.position, float), b.matrix()))

    # ---- driven bodies

    def _path_values(self, path: _Path) -> np.ndarray:
        return np.array([self.ev.eval(c) if not isinstance(c, float) else c for c in path.codes])

    def _drive_paths(self) -> None:
        """Move each driven body's target to where its path is (a little ahead)."""
        t = self.time
        # the weld damps the body towards the target's (zero) velocity, so in steady motion
        # the body trails by about 2 time constants × speed: aim that far ahead
        lead = 2 * drive_time_constant(self.model.opt.timestep)
        for path in self._paths:
            values = self._path_values(path)
            if path.at >= 0 and t > path.at + 1e-12:
                path.rate = (values - path.values) / (t - path.at)
            path.values, path.at = values, t
            ahead = values + path.rate * lead
            self.data.mocap_pos[path.mocap_id] = path.p0 + ahead[:3]
            self.data.mocap_quat[path.mocap_id] = matrix_to_quat(turn_matrix(ahead[3:]) @ path.r0)

    def _start_paths(self) -> None:
        """Put each driven body where its path starts, already moving at the path's speed."""
        m, d = self.model, self.data
        h = 1e-4
        try:
            preview = ScenePreview(self.scene)
        except (FormulaError, SceneError):
            preview = None
        for path in self._paths:
            b = path.body
            rate = np.zeros(6)
            if preview is not None:
                try:
                    texts = [*b.path, *b.path_turn]
                    v0 = np.array([preview.value(x, "path", 0.0) for x in texts])
                    v1 = np.array([preview.value(x, "path", h) for x in texts])
                    rate = (v1 - v0) / h
                except (FormulaError, SceneError):
                    pass
            path.rate = rate
            adr = m.jnt_qposadr[m.body_jntadr[self._body_index[b.id]]]
            dof = m.jnt_dofadr[m.body_jntadr[self._body_index[b.id]]]
            r_start = turn_matrix(path.values[3:]) @ path.r0
            d.qpos[adr : adr + 3] = path.p0 + path.values[:3]
            d.qpos[adr + 3 : adr + 7] = matrix_to_quat(r_start)
            d.qvel[dof : dof + 3] = rate[:3]
            if b.drive_rotation:
                # angular velocity from how the turn changes over a short time
                spin = turn_matrix(path.values[3:] + rate[3:] * h) @ turn_matrix(path.values[3:]).T
                w = np.array([spin[2, 1] - spin[1, 2], spin[0, 2] - spin[2, 0],
                              spin[1, 0] - spin[0, 1]]) / (2 * h)
                d.qvel[dof + 3 : dof + 6] = r_start.T @ w  # free joints spin in body axes

    def drive_force(self, body_id: str) -> tuple[np.ndarray, np.ndarray]:
        """(force, moment) the path applies to a driven body, world axes (zeros otherwise)."""
        path = next((p for p in self._paths if p.body.id == body_id), None)
        if path is None:
            return np.zeros(3), np.zeros(3)
        if self._readouts_at != self.time:
            self._readouts = self._compute_readouts()
        return path.force, path.torque

    # ---- rules

    def _compile_rules(self) -> None:
        sc, ev = self.scene, self.ev
        self._rule_state = {r.id: {"count": 0.0, "last": -1.0, "prev": False} for r in sc.rules}
        simulated = {c.attachment.id for c in self._constraints}
        self._rules = []
        for r in sc.rules:
            if not r.enabled:
                continue
            cond = ev.compile(r.condition, f"{r.name} condition")
            actions = []
            for act in r.actions:
                item = sc.item(act.target) if act.kind != "pause" else None
                label = f"{r.name}: {ACTION_LABELS.get(act.kind, act.kind)}"
                code = None
                if act.kind == "pause":
                    pass
                elif item is None:
                    raise SceneError(f"{label} has nothing chosen to act on")
                elif act.kind == "set":
                    if getattr(item, "kind", "") != "parameter":
                        raise SceneError(f"{label}: {item.name} is not a parameter")
                    code = ev.compile(act.value, f"{r.name} set {item.name}")
                elif act.kind in ("on", "off"):
                    ok = isinstance(item, Load) or (isinstance(item, Attachment)
                                                    and item.kind in ("pin", "slider")
                                                    and item.motor != "none")
                    if not ok:
                        raise SceneError(f"{label}: {item.name} is not a load or a motor")
                elif act.kind == "break":
                    if isinstance(item, Coupling):
                        pass
                    elif not isinstance(item, Attachment):
                        raise SceneError(f"{label}: {item.name} is not an attachment")
                    elif item.id not in simulated:
                        continue  # both ends fixed: nothing to break
                elif act.kind == "fire":
                    if not (isinstance(item, Load) and item.kind == "impulse"):
                        raise SceneError(f"{label}: {item.name} is not an impulse")
                else:
                    raise SceneError(f"{label}: unknown action")
                actions.append((act, item, code))
            self._rules.append((r, cond, actions))

    def _check_rules(self) -> None:
        """Fire every rule whose condition has just become true."""
        fired_set = False
        for r, cond, actions in self._rules:
            state = self._rule_state[r.id]
            now = bool(self.ev.eval(cond))
            rising = now and not state["prev"]
            state["prev"] = now
            if not rising or (state["count"] and not r.repeat):
                continue
            state["count"] += 1
            state["last"] = self.time
            done = []
            for act, item, code in actions:
                done.append(self._do(act, item, code))
                fired_set |= act.kind == "set"
            self.events.append((self.time, r.name, "; ".join(done) or "nothing to do"))
        if fired_set:  # formulas that use a parameter a rule just set
            for name, code in self._var_order:
                self.ev.ns[name] = self.ev.eval(code)

    def _do(self, act, item, code) -> str:
        if act.kind == "set":
            value = self.ev.eval(code)
            self.set_parameter(item.name, value)
            return f"{item.name} = {value:.4g}"
        if act.kind in ("on", "off"):
            on = act.kind == "on"
            if isinstance(item, Load):
                self._load_on[item.id] = on
                return f"{item.name} {'on' if on else 'off'}"
            self._motor_on[item.id] = on
            return f"{item.name} motor {'on' if on else 'off'}"
        if act.kind == "break":
            self.break_attachment(item.id)
            return f"broke {item.name}"
        if act.kind == "fire":
            self._pending_impulses.add(item.id)
            return f"fired {item.name}"
        self.pause_requested = True
        return "paused"

    def joint_spring(self, attachment_id: str) -> float:
        """What a joint's own spring and damper push with now: N·m (pin) or N (slider),
        positive along the axis."""
        c = next((c for c in self._constraints if c.attachment.id == attachment_id), None)
        if c is None or c.slide_dof < 0 or not c.attachment.sprung():
            return 0.0
        m, d = self.model, self.data
        stretch = d.qpos[c.slide_qadr] - m.qpos_spring[c.slide_qadr]
        return float(-m.jnt_stiffness[c.joint_id] * stretch
                     - m.dof_damping[c.slide_dof] * d.qvel[c.slide_dof])

    def _coupling_reading(self, coupling_id: str, q: str) -> float:
        if q == "broken":
            return float(coupling_id in self.broken)
        if self._readouts_at != self.time:
            self._readouts = self._compute_readouts()
        load_a, load_b = self._coupling_loads[coupling_id]
        return load_a if q == "load_a" else load_b

    def coupling_loads(self, coupling_id: str) -> tuple[float, float]:
        """What a coupling applies to its joints: (on A, on B), N·m for a pin, N for a slider."""
        if self._readouts_at != self.time:
            self._readouts = self._compute_readouts()
        return self._coupling_loads.get(coupling_id, (0.0, 0.0))

    def break_attachment(self, attachment_id: str) -> None:
        """Make an attachment (or a coupling) stop holding anything, from now on."""
        eq = next((eq for cp, eq in self._couplings if cp.id == attachment_id), None)
        if eq is not None:
            if attachment_id not in self.broken:
                self.broken.add(attachment_id)
                self.data.eq_active[eq] = 0
            return
        c = next((c for c in self._constraints if c.attachment.id == attachment_id), None)
        if c is None or attachment_id in self.broken:
            return
        self.broken.add(attachment_id)
        m, d = self.model, self.data
        for eq in c.eq_ids:  # pin, weld, rod
            d.eq_active[eq] = 0
        if c.tendon_id >= 0:  # spring, rope (and the rod's tendon)
            m.tendon_stiffness[c.tendon_id] = 0.0
            m.tendon_damping[c.tendon_id] = 0.0
            m.tendon_limited[c.tendon_id] = 0
        self._motor_on[attachment_id] = False

    def _load_reading(self, load_id: str, q: str) -> float:
        if q == "on":
            return float(self._load_on[load_id])
        return self._load_values.get(load_id, 0.0)

    def _value(self, a: Attachment, name: str) -> float:
        code = self._driven.get((a.id, name))
        return self.ev.eval(code) if code is not None else float(getattr(a, name))

    def is_driven(self, attachment_id: str, name: str) -> bool:
        return (attachment_id, name) in self._driven

    def variables(self) -> dict[str, float]:
        """Every variable's value now."""
        return {v.name: float(self.ev.ns[v.name]) for v in self.scene.variables}

    def set_parameter(self, name: str, value: float) -> None:
        """Change a parameter while running; formulas use it from the next step."""
        v = next((v for v in self.scene.variables if v.name == name), None)
        if v is None or v.kind != "parameter":
            raise KeyError(f"no parameter called '{name}'")
        v.value = float(value)
        self.ev.ns[name] = float(value)

    def mass(self, body_id: str) -> float:
        """A body's mass now (kg): it may follow a formula."""
        return self._mass_now[body_id]

    def _body_reading(self, body_id: str, q: str) -> float:
        if q == "mass":
            return self._mass_now[body_id]
        pos, rot = self.body_pose(body_id)
        if q in ("x", "y", "z"):
            return float(pos["xyz".index(q)])
        if q in ("rx", "ry", "rz"):
            return float(matrix_to_euler_xyz(rot)["xyz".index(q[1])])
        if q == "drag":
            return self.air_drag(body_id)[0]
        if q in ("drive_F", "drive_M"):
            force, torque = self.drive_force(body_id)
            return float(np.linalg.norm(force if q == "drive_F" else torque))
        vel = self._velocity(body_id) if self._is_moving(body_id) else np.zeros(6)
        if q == "speed":
            return float(np.linalg.norm(vel[3:]))
        if q in ("vx", "vy", "vz"):
            return float(vel[3 + "xyz".index(q[1])])
        return float(vel["xyz".index(q[1])])  # wx, wy, wz

    def _attachment_reading(self, attachment_id: str, q: str) -> float:
        if q == "broken":
            return float(attachment_id in self.broken)
        if q == "motor_on":
            return float(self._motor_on.get(attachment_id, False))
        c = next((c for c in self._constraints if c.attachment.id == attachment_id), None)
        if c is None:
            return 0.0  # not simulated (both ends fixed)
        if c.attachment.kind == "slider" and q in ("position", "speed"):
            return float(self.data.qpos[c.slide_qadr] if q == "position"
                         else self.data.qvel[c.slide_dof])
        if q == "spring":
            return self.joint_spring(attachment_id)
        if q == "angle":
            return math.degrees(self._pin_angles.get(attachment_id, 0.0))
        if q == "speed":
            return self._pin_speed(c)
        if q == "L0":
            return c.start_distance
        if q in ("limit", "at_limit") and self._readouts_at != self.time:
            return self._stop_reading(c, q)
        if self._readouts_at == self.time:
            r = self._readouts[attachment_id]
        else:  # mid-frame (a formula or rule): just this one, kept for this instant
            key = (self.time, attachment_id)
            if self._one_readout[0] != key:
                self._one_readout = (key, self._compute_readouts(only=attachment_id)[attachment_id])
            r = self._one_readout[1]
        if q in ("Fx", "Fy", "Fz"):
            return float(r.force["xyz".index(q[1])])
        if q in ("Mx", "My", "Mz"):
            return float(r.torque["xyz".index(q[1])])
        return {"F": float(np.linalg.norm(r.force)), "M": float(np.linalg.norm(r.torque)),
                "torque": self._motor_values.get(attachment_id, (0.0, 0.0))[0],
                "force": self._motor_values.get(attachment_id, (0.0, 0.0))[0],
                "tension": r.tension, "length": r.length, "limit": r.limit_force,
                "at_limit": float(r.at_limit)}[q]

    def _relative_rotation(self, c: _Constraint) -> np.ndarray:
        """Body1's orientation in body2's frame."""
        r1 = self.body_pose(c.body1)[1]
        r2 = self.body_pose(c.body2)[1] if c.body2 is not None else np.eye(3)
        return r2.T @ r1

    def _stop_reading(self, c: _Constraint, q: str) -> float:
        """A joint's end-stop push or at_limit, from its own limit rows only (a rule
        watching a stop asks every step; the full readout works out every force)."""
        a, d, m = c.attachment, self.data, self.model
        if c.joint_id < 0 or not a.limited() or d.nl == 0:
            return 0.0  # no stop is touched anywhere (MuJoCo counts the limit rows)
        n = d.nefc
        rows = np.flatnonzero((d.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
                              & (d.efc_id[:n] == c.joint_id))
        total = float(d.efc_force[rows].sum()) if len(rows) else 0.0
        if q == "at_limit":
            return float(len(rows) > 0 and total > 1e-9)
        lo, hi = m.jnt_range[c.joint_id]
        return total if d.qpos[c.slide_qadr] < 0.5 * (lo + hi) else -total

    def _relative_quat(self, c: _Constraint) -> tuple[float, float, float, float]:
        """Body1's orientation in body2's frame, as a quaternion (w, x, y, z)."""
        d = self.data
        w1, x1, y1, z1 = d.xquat[self._body_index[c.body1]].tolist()
        if c.body2 is None:
            return w1, x1, y1, z1
        w2, x2, y2, z2 = d.xquat[self._body_index[c.body2]].tolist()
        x2, y2, z2 = -x2, -y2, -z2  # conj(q2) ⊗ q1
        return (w2 * w1 - x2 * x1 - y2 * y1 - z2 * z1,
                w2 * x1 + x2 * w1 + y2 * z1 - z2 * y1,
                w2 * y1 - x2 * z1 + y2 * w1 + z2 * x1,
                w2 * z1 + x2 * y1 - y2 * x1 + z2 * w1)

    def _update_pin_angle(self, c: _Constraint) -> None:
        # the turn since the start, delta = rel ⊗ conj(rel0), in body2's frame; its angle
        # about the axis: sin = 2w (v·axis), cos = w² - |v|² (atan2 ignores the scale)
        (a, b, cc, dd), (ax, ay, az) = self._pin_quat[c.attachment.id]
        w1, x1, y1, z1 = self._relative_quat(c)
        w = w1 * a - x1 * b - y1 * cc - z1 * dd
        x = w1 * b + x1 * a + y1 * dd - z1 * cc
        y = w1 * cc - x1 * dd + y1 * a + z1 * b
        z = w1 * dd + x1 * cc - y1 * b + z1 * a
        raw = math.atan2(2 * w * (x * ax + y * ay + z * az), w * w - (x * x + y * y + z * z))
        prev = self._pin_angles[c.attachment.id]
        step = (raw - prev + math.pi) % (2 * math.pi) - math.pi
        self._pin_angles[c.attachment.id] = prev + step

    def _pin_speed(self, c: _Constraint) -> float:
        """Body1's turning speed relative to body2 about the pin axis (rad/s)."""
        _, rot = self.body_pose(c.body1)
        axis = rot @ c.axis1
        return float((self._velocity(c.body1)[:3] - self._velocity(c.body2)[:3]) @ axis)

    def _update_formulas(self) -> None:
        self.ev.set_time(self.time)
        for c in self._constraints:
            if c.attachment.kind == "pin":
                self._update_pin_angle(c)
        for name, code in self._var_order:
            self.ev.ns[name] = self.ev.eval(code)

    def _set_lengths(self) -> None:
        """Move spring rest lengths, rope and rod lengths, and joint springs' rest angles
        and positions, that follow formulas."""
        m = self.model
        for c in self._constraints:
            a = c.attachment
            if a.sprung() and c.slide_qadr >= 0 and (a.id, "joint_rest") in self._driven:
                scale = 1.0 if a.kind == "slider" else math.pi / 180
                m.qpos_spring[c.slide_qadr] = self._value(a, "joint_rest") * scale
                continue
            field_name = "rest_length" if a.kind == "spring" else "length"
            if (a.id, field_name) not in self._driven or a.id in self.broken:
                continue
            length = max(self._value(a, field_name), 1e-6)
            c.length = length
            if a.kind == "spring":
                m.tendon_lengthspring[c.tendon_id] = (length, length)
            elif a.kind == "rope":
                m.tendon_range[c.tendon_id] = (0.0, length)
            else:  # rod: MuJoCo holds (length - length at the start)
                m.eq_data[c.eq_ids[0], 0] = length - c.start_distance

    def _start_masses(self) -> None:
        """Build with each mass formula's value at the start, where it can be worked out
        before simulating (readings count as 0 then; the first step sets the true value)."""
        bodies = [b for b in self.scene.bodies if has_mass_formula(b)]
        if not bodies:
            return
        try:
            preview = ScenePreview(self.scene)
            for b in bodies:
                mass = preview.value(b.mass_formula, f"{b.name} mass")
                if mass > 0 and math.isfinite(mass):
                    b.mass = mass
        except FormulaError as exc:
            raise SceneError(str(exc)) from None

    def _set_masses(self) -> None:
        """Set the mass of each body that follows a formula, its inertia with it (only
        when it has changed: MuJoCo then has to work out its constants again)."""
        if not self._masses:
            return
        m = self.model
        changed = False
        for b, i, code, m0, inertia0 in self._masses:
            mass = self.ev.eval(code)
            if not (mass > 0 and math.isfinite(mass)):
                raise FormulaError(f"{b.name} mass: it has to stay above 0 kg, but is "
                                   f"{mass:g} kg at t = {self.time:.4g} s")
            self._mass_now[b.id] = mass
            if mass != m.body_mass[i]:
                m.body_mass[i] = mass
                m.body_inertia[i] = inertia0 * (mass / m0)  # same shape: scales with it
                self._drag_mass[self._drag_row[b.id]] = mass
                changed = True
        if changed:
            self._refresh_constants()

    def _refresh_constants(self) -> None:
        """Work out again what MuJoCo derives from the masses when it builds the model:
        its mass matrix of free bodies (dof_M0) and how stiff its constraints are. Without
        this a new mass would not move the body any differently."""
        if self._const_data is None:  # mj_setConst moves the state it is given
            self._const_data = mujoco.MjData(self.model)
        mujoco.mj_setConst(self.model, self._const_data)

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
        try:
            for _ in range(n):
                self._apply_forces()
                mujoco.mj_step(self.model, self.data)
                if self.pause_requested:  # a rule asked to pause: stop at this step
                    break
            # Recompute velocities and constraint forces for the state we have now,
            # so readouts and samples belong to the current time.
            self._apply_forces(peek=True)
        except FormulaError as exc:
            raise SceneError(str(exc)) from None
        mujoco.mj_forward(self.model, self.data)
        self._readouts = self._compute_readouts()

    def _add_force(self, body_id: str, force, point) -> None:
        i = self._body_index[body_id]
        self.data.xfrc_applied[i, :3] += force
        self.data.xfrc_applied[i, 3:] += cross3(np.asarray(point) - self.data.xipos[i], force)

    def _add_torque(self, body_id: str | None, torque) -> None:
        if self._is_moving(body_id):
            self.data.xfrc_applied[self._body_index[body_id], 3:] += torque

    def _apply_forces(self, peek: bool = False) -> None:
        """Fill xfrc_applied for the current state. With peek, impulses are left alone."""
        d, t = self.data, self.time
        d.xfrc_applied[:] = 0
        dt = self.model.opt.timestep
        self._update_formulas()
        if not peek:
            self._check_rules()
        self._set_lengths()
        self._set_masses()
        self._drive_paths()

        for ld, signal in self._loads:
            pos, rot = self.body_pose(ld.body)
            if not self._load_on[ld.id]:
                self._pending_impulses.discard(ld.id)
                self._load_values[ld.id] = 0.0
                self._load_vectors[ld.id] = np.zeros(3)
                continue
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

        self._apply_drag(dt)

        for c in self._constraints:
            if c.slide_dof >= 0:
                d.qfrc_applied[c.slide_dof] = 0.0
        for c in self._constraints:
            a = c.attachment
            if a.kind == "slider" and a.motor != "none":
                self._slider_motor(c)
                continue
            if a.kind != "pin" or a.motor == "none":
                continue
            _, rot = self.body_pose(c.body1)
            axis = rot @ c.axis1
            rel = self._pin_speed(c)
            stalled, target = False, None
            if not self._motor_on.get(a.id, True):
                self._motor_values[a.id] = (0.0, rel)
                self._motor_state[a.id] = (False, None)
                continue
            if a.motor in ("speed", "angle"):
                cap = abs(self._value(a, "motor_torque"))
                if a.motor == "speed":
                    target = self._value(a, "motor_speed")
                    want = a.motor_gain * (target - rel)
                else:  # a servo: spring towards the target angle, damped
                    target = self._value(a, "motor_angle")
                    error = math.radians(target) - self._pin_angles[a.id]
                    want = a.servo_stiffness * error - a.servo_damping * rel
                torque = max(-cap, min(cap, want))
                stalled = abs(want) > cap * 1.0001
            else:
                torque = self._value(a, "motor_torque")
            self._motor_values[a.id] = (torque, rel)
            self._motor_state[a.id] = (stalled, target)
            # on the bodies, where the speed and angle are measured (on the nearly massless
            # carriage the feedback would overshoot every step)
            self._add_torque(c.body1, torque * axis)
            self._add_torque(c.body2, -torque * axis)

    def _slider_motor(self, c: _Constraint) -> None:
        """A linear motor: a force along the slide between the two bodies."""
        a, d = c.attachment, self.data
        rel = float(d.qvel[c.slide_dof])
        stalled, target = False, None
        if not self._motor_on.get(a.id, True):
            self._motor_values[a.id] = (0.0, rel)
            self._motor_state[a.id] = (False, None)
            return
        if a.motor in ("speed", "position"):
            cap = abs(self._value(a, "motor_torque"))
            if a.motor == "speed":
                target = self._value(a, "motor_speed")
                want = a.motor_gain * (target - rel)
            else:  # a servo: spring towards the target position, damped
                target = self._value(a, "motor_position")
                error = target - float(d.qpos[c.slide_qadr])
                want = a.servo_stiffness * error - a.servo_damping * rel
            force = max(-cap, min(cap, want))
            stalled = abs(want) > cap * 1.0001
        else:
            force = self._value(a, "motor_torque")
        self._motor_values[a.id] = (force, rel)
        self._motor_state[a.id] = (stalled, target)
        # on the carriage's joint: the reaction falls on body A (or the ground) by itself
        d.qfrc_applied[c.slide_dof] = force

    def air_drag(self, body_id: str) -> tuple[float, float, float]:
        """(drag force magnitude in N, drag coefficient, exposed area in m²) right now."""
        k = self._drag_row.get(body_id)
        if k is None:
            return 0.0, 0.0, 0.0
        force, cd, area = self._drag_now[k]
        return float(force), float(cd), float(area)

    def _setup_drag(self) -> None:
        """Every moving body's drag, as arrays: the same sums as DragModel, worked out for
        all bodies at once each step."""
        bodies = self._moving
        n = len(bodies)
        self._drag_idx = np.array([self._body_index[b.id] for b in bodies], int)
        self._drag_root = self.model.body_rootid[self._drag_idx]
        self._drag_row = {b.id: k for k, b in enumerate(bodies)}
        self._drag_now = np.zeros((n, 3))  # |F|, Cd, A
        self._drag_mass = np.array([b.mass for b in bodies], float)
        kinds = [self._drag_models[b.id].kind for b in bodies]
        self._drag_kind = np.array([("box", "cylinder", "sphere").index(k) for k in kinds])
        self._drag_faces = np.zeros((n, 3))
        self._drag_face_cda = np.zeros((n, 3))
        self._drag_cyl = np.zeros((n, 4))  # end, side, Cd end, Cd side
        self._drag_sphere = np.zeros((n, 2))  # area, Cd
        self._drag_fixed = np.full(n, np.nan)  # Cd when not worked out from the shape
        self._drag_mesh = []  # (row, model): meshes use their own silhouette
        for k, b in enumerate(bodies):
            m = self._drag_models[b.id]
            if m.kind == "box":
                self._drag_faces[k], self._drag_face_cda[k] = m.faces, m.face_cda
            elif m.kind == "cylinder":
                self._drag_cyl[k] = (m.end, m.side, m.cd_end, m.cd_side)
            else:
                self._drag_sphere[k] = (m.area0, m.cd0)
            if m.fixed_cd is not None:
                self._drag_fixed[k] = m.fixed_cd
            if m.silhouette is not None:
                self._drag_mesh.append((k, m))
        # per body: [[box face areas], [their Cd·A]] and [sphere area, its Cd·A]
        self._drag_box = np.stack([self._drag_faces, self._drag_face_cda], axis=1)
        self._drag_round = np.column_stack([self._drag_sphere[:, 0],
                                            self._drag_sphere[:, 0] * self._drag_sphere[:, 1]])
        self._drag_has_cyl = bool((self._drag_kind == 1).any())
        self._drag_has_fixed = bool(np.isfinite(self._drag_fixed).any())

    def _apply_drag(self, dt: float) -> None:
        """Air drag F = -½ ρ Cd A |v| v (and the extra damping) on every moving body."""
        if not len(self._drag_idx):
            return
        d, s = self.data, self.scene.settings
        idx = self._drag_idx
        cvel = d.cvel[idx]  # a copy (fancy indexing): v below may be changed in place
        w = cvel[:, :3]
        # velocity of each body's origin: cvel is about its tree's centre of mass
        # (v + ω × r, all three components at once: np.cross is slow on small arrays)
        r = d.xpos[idx]
        r -= d.subtree_com[self._drag_root]
        v = cvel[:, 3:]
        v += w[:, _YZX] * r[:, _ZXY] - w[:, _ZXY] * r[:, _YZX]
        if s.linear_drag or s.angular_drag:
            d.xfrc_applied[idx, :3] -= s.linear_drag * v
            d.xfrc_applied[idx, 3:] -= s.angular_drag * w
        speed = np.sqrt(np.einsum("ij,ij->i", v, v))
        moving = speed > 1e-9
        if moving.all():
            flow = v / speed[:, None]
        else:
            flow = np.where(moving[:, None], v / np.where(moving, speed, 1.0)[:, None],
                            np.array([0.0, 0.0, -1.0]))
        rot = d.xmat[idx].reshape(-1, 3, 3)
        u = np.abs(np.einsum("nji,nj->ni", rot, flow))  # in each body's frame, as turned now
        u /= np.sqrt(np.einsum("ij,ij->i", u, u))[:, None]
        # each body's coefficients are zero for the shapes it isn't, so the sums below
        # are exactly its own shape's values
        # boxes' area and Cd·A in one product, plus spheres' (constant) ones
        both = np.einsum("nkj,nj->nk", self._drag_box, u)
        both += self._drag_round
        area, cda = both[:, 0], both[:, 1]
        if self._drag_has_cyl:
            cos = u[:, 2]
            sin = np.sqrt(np.maximum(0.0, 1 - cos * cos))
            end, side = self._drag_cyl[:, 0] * cos, self._drag_cyl[:, 1] * sin
            area += end + side
            cda += end * self._drag_cyl[:, 2] + side * self._drag_cyl[:, 3]
        for k, m in self._drag_mesh:
            area[k] = float(0.5 * np.abs(m.silhouette @ u[k]).sum())
        cd = cda / area
        if self._drag_has_fixed:
            cd = np.where(np.isnan(self._drag_fixed), cd, self._drag_fixed)
        rho = s.air_density
        force = np.zeros(len(idx))
        if rho > 0:
            force = 0.5 * rho * cd * area * speed * speed
            # never more than stops the body within one step (keeps huge Cd values stable)
            force = np.minimum(force, self._drag_mass * speed / dt)
            d.xfrc_applied[idx, :3] -= (force * moving)[:, None] * flow
        self._drag_now[:, 0], self._drag_now[:, 1], self._drag_now[:, 2] = force, cd, area

    # ---- results

    def readouts(self) -> dict[str, Readout]:
        return self._readouts

    def _compute_readouts(self, only: str | None = None) -> dict[str, Readout]:
        """Every attachment's readout now; or, with ``only``, just that one (what a
        formula reading one attachment needs every step, without working out the rest)."""
        d, m = self.data, self.model
        # constraint rows by what they belong to, from plain lists (reading numpy arrays
        # one element at a time is slow) and skipping contacts, often most of the rows
        types = d.efc_type[: d.nefc]
        ids = d.efc_id[: d.nefc].tolist()
        groups = []
        for kind in (mujoco.mjtConstraint.mjCNSTR_EQUALITY,
                     mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON,
                     mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT):
            rows: dict[int, list[int]] = {}
            for i in np.flatnonzero(types == kind).tolist():
                rows.setdefault(ids[i], []).append(i)
            groups.append(rows)
        eq_rows, limit_rows, stop_rows = groups  # stop rows: joint id -> active end stops

        jac = None
        out: dict[str, Readout] = {}
        for c in self._constraints:
            a = c.attachment
            if only is not None and a.id != only:
                continue
            r = Readout(np.zeros(3), np.zeros(3), np.zeros(3), on_body=c.body1,
                        broken=a.id in self.broken)
            if a.kind in ("pin", "weld", "slider", "ball"):
                pos, rot = self.body_pose(c.body1)
                r.point = pos + rot @ c.anchor1
                r.axis = rot @ c.axis1
                if a.kind == "slider":
                    # the rail point on body2 (or the world) and the carriage on it
                    rail = (self.body_pose(c.body2)[0] + self.body_pose(c.body2)[1] @ c.anchor2
                            if c.body2 is not None else c.anchor2.copy())
                    r.point = d.xpos[c.carriage].copy()
                    r.ends = (rail, r.point.copy())
                    r.position = float(d.qpos[c.slide_qadr])
                rows = [i for eq in c.eq_ids for i in eq_rows.get(eq, [])]
                if rows:
                    if jac is None:
                        jac = self._constraint_jacobian()
                    # generalized force on body1's free joint: [force (world), torque (local)]
                    dof = m.jnt_dofadr[m.body_jntadr[self._body_index[c.body1]]]
                    gen = jac[rows, dof : dof + 6].T @ d.efc_force[rows]
                    r.force = gen[:3].copy()
                    # moment about the anchor (the free joint's torque acts about the body origin)
                    r.torque = rot @ gen[3:] + cross3(pos - r.point, r.force)
                r.motor_torque, r.motor_speed = self._motor_values.get(a.id, (0.0, 0.0))
                r.stalled, r.target = self._motor_state.get(a.id, (False, None))
                r.angle = math.degrees(self._pin_angles.get(a.id, 0.0))
                if a.kind == "slider":
                    r.angle = 0.0
                if c.joint_id >= 0 and a.limited():
                    rows = stop_rows.get(c.joint_id, [])
                    total = float(sum(d.efc_force[i] for i in rows))
                    # a stop pushes away from itself: + at the low stop, - at the high one
                    lo, hi = m.jnt_range[c.joint_id]
                    low = d.qpos[c.slide_qadr] < 0.5 * (lo + hi)
                    r.limit_force = total if low else -total
                    r.at_limit = bool(rows) and total > 1e-9
            else:
                tid = c.tendon_id
                r.length = float(d.ten_length[tid])
                adr = m.tendon_adr[tid]
                ends = (d.site_xpos[m.wrap_objid[adr]].copy(), d.site_xpos[m.wrap_objid[adr + 1]].copy())
                r.ends = ends
                r.point = (ends[0] + ends[1]) / 2
                if r.broken:
                    r.tension = 0.0
                elif a.kind == "spring":
                    r.tension = a.stiffness * (r.length - c.length) + a.damping * float(
                        d.ten_velocity[tid]
                    )
                elif a.kind == "rope":
                    r.tension = float(sum(d.efc_force[i] for i in limit_rows.get(tid, [])))
                else:
                    r.tension = -float(sum(d.efc_force[i] for i in eq_rows.get(c.eq_ids[0], [])))
            out[a.id] = r
        if only is not None:
            return out
        for cp, eq in self._couplings:
            # joint B gets +f along its coordinate, joint A gets -ratio·f (N·m or N)
            f = float(sum(d.efc_force[i] for i in eq_rows.get(eq, [])))
            self._coupling_loads[cp.id] = (-float(cp.ratio) * f, f)
        for path in self._paths:
            rows = eq_rows.get(path.eq_id, [])
            path.force, path.torque = np.zeros(3), np.zeros(3)
            if rows:
                if jac is None:
                    jac = self._constraint_jacobian()
                dof = m.jnt_dofadr[m.body_jntadr[self._body_index[path.body.id]]]
                gen = jac[rows, dof : dof + 6].T @ d.efc_force[rows]
                rot = d.xmat[self._body_index[path.body.id]].reshape(3, 3)
                path.force, path.torque = gen[:3].copy(), rot @ gen[3:]
        self._readouts_at = self.time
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

    def channels(self) -> list[tuple[str, str]]:
        """(name, unit) of every recorded quantity, in the order of :meth:`sample`."""
        return [(name, unit) for name, unit, _, _ in self._channel_table()]

    def channel_groups(self) -> list[tuple[str, str]]:
        """(owner, section) of every channel, for sorting them in the Plots panel: the
        owner is a body, attachment, coupling or load name (or "Variables"), the section
        is e.g. "Position" or "" for a channel that sits directly under its owner."""
        return [(owner, section) for _, _, owner, section in self._channel_table()]

    def _channel_table(self) -> list[tuple[str, str, str, str]]:
        """(name, unit, owner, section) of every channel, in the order of :meth:`sample`."""
        out = [("t", "s", "", "")]

        def add(owner: str, section: str, *pairs: tuple[str, str]) -> None:
            out.extend((f"{owner} {k}", u, owner, section) for k, u in pairs)

        for b in self._moving:
            n = b.name
            add(n, "Position", ("x", "m"), ("y", "m"), ("z", "m"))
            add(n, "Rotation", ("rx", "°"), ("ry", "°"), ("rz", "°"))
            add(n, "Velocity", ("vx", "m/s"), ("vy", "m/s"), ("vz", "m/s"), ("speed", "m/s"))
            add(n, "Angular velocity", ("wx", "rad/s"), ("wy", "rad/s"), ("wz", "rad/s"))
            add(n, "Forces", ("drag", "N"))
            if has_mass_formula(b):
                add(n, "Mass", ("mass", "kg"))
            if is_driven(b):
                add(n, "Forces", ("drive |F|", "N"), ("drive |M|", "N·m"))
        for c in self._constraints:
            a = c.attachment
            n = a.name
            if a.kind in ("pin", "weld", "slider", "ball"):
                add(n, "Forces", *((k, "N") for k in ("Fx", "Fy", "Fz", "|F|")), ("|M|", "N·m"))
                if a.kind == "pin":
                    add(n, "Motion", ("angle", "°"))
                if a.limited():
                    add(n, "Forces", ("stop", "N" if a.kind == "slider" else "N·m"))
                if a.sprung():
                    add(n, "Forces", ("spring", "N" if a.kind == "slider" else "N·m"))
                if a.kind == "slider":
                    add(n, "Motion", ("position", "m"))
                    if a.motor != "none":
                        add(n, "Motor", ("motor force", "N"), ("motor speed", "m/s"))
                if a.motor != "none" and a.kind == "pin":
                    add(n, "Motor", ("motor torque", "N·m"), ("motor speed", "rad/s"))
            else:
                add(n, "", ("tension", "N"), ("length", "m"))
        for cp, _ in self._couplings:
            for side, jid in (("A", cp.joint_a), ("B", cp.joint_b)):
                unit = "N" if self.scene.item(jid).kind == "slider" else "N·m"
                add(cp.name, "", (f"load on {side}", unit))
        units = {"force": "N", "torque": "N·m", "impulse": "N·s"}
        for ld, _ in self._loads:
            add(ld.name, "", ("value", units[ld.kind]))
        out += [(v.name, v.unit, "Variables", "") for v in self.scene.variables]
        return out

    def channel_names(self) -> list[str]:
        return [n for n, _ in self.channels()]

    def channel_units(self) -> list[str]:
        return [u for _, u in self.channels()]

    def sample(self) -> list[float]:
        row = [self.time]
        for b in self._moving:
            pos, rot = self.body_pose(b.id)
            vel = self._velocity(b.id)
            row += [*pos, *matrix_to_euler_xyz(rot), *vel[3:], float(np.linalg.norm(vel[3:])),
                    *vel[:3], self.air_drag(b.id)[0]]
            if has_mass_formula(b):
                row.append(self._mass_now[b.id])
            if is_driven(b):
                force, torque = self.drive_force(b.id)
                row += [float(np.linalg.norm(force)), float(np.linalg.norm(torque))]
        for c in self._constraints:
            a, r = c.attachment, self._readouts[c.attachment.id]
            if a.kind in ("pin", "weld", "slider", "ball"):
                row += [*r.force, float(np.linalg.norm(r.force)), float(np.linalg.norm(r.torque))]
                if a.kind == "pin":
                    row.append(r.angle)
                if a.limited():
                    row.append(r.limit_force)
                if a.sprung():
                    row.append(self.joint_spring(a.id))
                if a.kind == "slider":
                    row.append(r.position)
                    if a.motor != "none":
                        row += [r.motor_torque, r.motor_speed]
                if a.motor != "none" and a.kind == "pin":
                    row += [r.motor_torque, r.motor_speed]
            else:
                row += [r.tension, r.length]
        for cp, _ in self._couplings:
            row += list(self._coupling_loads[cp.id])
        row += [self._load_values.get(ld.id, 0.0) for ld, _ in self._loads]
        row += list(self.variables().values())
        return [float(v) for v in row]


class Recorder:
    """Keeps sampled channels in memory and writes them to CSV."""

    def __init__(self, names: list[str], units: list[str] | None = None):
        self.names = names
        self.units = units or [""] * len(names)
        self.rows: list[list[float]] = []
        # the same rows in an array that grows by doubling, so plotting a long run doesn't
        # convert the whole recording again every few frames
        self._array = np.empty((256, len(names)))

    def unit(self, name: str) -> str:
        return self.units[self.names.index(name)]

    def add(self, row: list[float]) -> None:
        n = len(self.rows)
        if n == len(self._array):
            grown = np.empty((2 * n, self._array.shape[1]))
            grown[:n] = self._array
            self._array = grown
        self._array[n] = row
        self.rows.append(row)

    def array(self) -> np.ndarray:
        """Every row so far, as an array (a view: don't keep it past the next add)."""
        return self._array[: len(self.rows)]

    def column(self, name: str) -> np.ndarray:
        return self.array()[:, self.names.index(name)].copy()

    def save_csv(self, path: str | Path) -> None:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            # units in brackets, so a spreadsheet (or this app's table import) shows them
            w.writerow([f"{n} [{u}]" if u else n for n, u in zip(self.names, self.units,
                                                                  strict=True)])
            w.writerows(self.rows)
