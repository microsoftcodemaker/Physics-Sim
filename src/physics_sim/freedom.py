"""Which ways each body can move, and whether a drive would fight an attachment.

Every attachment that holds something exactly (pin, weld, rod) is a set of
equations on the bodies' velocities: one row each in MuJoCo's constraint Jacobian.
A *drive* that sets a motion outright (a pin motor in speed or angle mode, a rod
whose length follows a formula, or a body driven along a path) adds rows: one for a
motor or rod, six for a driven body (three if only its position is driven). The
drive is allowed when all of its rows add something new: when the rank of the
stacked rows goes up by the drive's own rank. Otherwise the attachments (or another
drive) already decide some of that motion and the drive would fight them.

Ropes only pull, and springs and plain forces only push, so none of them can
conflict with anything; they are left out. The check is made at the pose the scene
starts in; a mechanism that locks up later (a rope going taut, links lining up)
makes the motor stall at its torque limit instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from physics_sim.expressions import is_formula
from physics_sim.scene import Body, Scene

HARD_MOTOR_MODES = ("speed", "angle", "position")


@dataclass
class BodyFreedom:
    free: int = 6  # independent ways the body can move (0 to 6)
    slides: int = 3  # of those, directions its centre can travel in
    turns: int = 3  # axes it can turn about
    held_by: list[str] = field(default_factory=list)  # names of what holds it
    driven_by: list[str] = field(default_factory=list)  # names of drives that move it
    fixed: bool = False
    left: int = 6  # ways still free once the drives are counted

    def summary(self) -> str:
        if self.fixed:
            return "Fixed in place"
        held = " · held by " + ", ".join(self.held_by) if self.held_by else ""
        if self.driven_by:  # what the drives leave is what matters
            left = f"{self.left} of 6 ways left free" if self.left else "nothing left free"
            return f"Driven by {', '.join(self.driven_by)}: {left}{held}"
        if self.free == 6:
            return "Free: all 6 ways"
        if self.free == 0:
            return "Held still" + held
        text = f"{self.free} of 6 ways"
        if self.slides + self.turns == self.free:
            parts = []
            if self.slides:
                parts.append(f"slides {self.slides}")
            if self.turns:
                parts.append(f"turns about {self.turns} axis" + ("es" if self.turns > 1 else ""))
            text += " (" + ", ".join(parts) + ")"
        return text + held


@dataclass
class Freedom:
    bodies: dict[str, BodyFreedom] = field(default_factory=dict)
    # pin id -> None when a speed or angle motor may drive it, else why not
    drivable: dict[str, str | None] = field(default_factory=dict)
    # drive (attachment id) -> message, for drives the scene has that cannot work
    conflicts: dict[str, str] = field(default_factory=dict)


def _rank(rows: np.ndarray) -> int:
    if rows.size == 0:
        return 0
    s = np.linalg.svd(rows, compute_uv=False)
    return int(np.sum(s > max(1e-9, 1e-7 * s[0])))


def _nullspace(rows: np.ndarray, nv: int) -> np.ndarray:
    if rows.size == 0:
        return np.eye(nv)
    _, s, vt = np.linalg.svd(rows)
    k = int(np.sum(s > max(1e-9, 1e-7 * s[0])))
    return vt[k:].T


def _stack(blocks) -> np.ndarray:
    blocks = [b for b in blocks if b.size]
    return np.vstack(blocks) if blocks else np.zeros((0, 0))


def analyse(scene: Scene) -> Freedom:
    """Build the scene's model and analyse it (for the editor)."""
    from physics_sim.simulation import (
        SceneError,
        attach_slider,
        build_mjcf,
        coupled_joints,
        eq_names,
        has_carriage,
    )

    xml, constraints = build_mjcf(scene)
    try:
        model = mujoco.MjModel.from_xml_string(xml)
    except ValueError as exc:
        raise SceneError(f"MuJoCo rejected the scene: {exc}") from exc
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    coupled = coupled_joints(scene)
    for c in constraints:
        a = c.attachment
        c.eq_ids = [model.equality(n).id for n in eq_names(a, coupled)]
        if has_carriage(a, coupled):
            attach_slider(model, c)
        if a.kind in ("spring", "rope", "rod"):
            c.tendon_id = model.tendon(f"t_{a.id}").id
    return analyse_model(scene, model, data, constraints)


def analyse_model(scene: Scene, model, data, constraints) -> Freedom:
    """Analyse a built model at its current pose (``mj_forward`` must have run)."""
    nv = model.nv
    out = Freedom()
    body_index = {b.id: model.body(f"b_{b.id}").id for b in scene.bodies}

    def dofs(body_id):
        b = scene.body(body_id)
        if b is None or b.fixed:
            return None
        i = body_index[body_id]
        start = model.jnt_dofadr[model.body_jntadr[i]]
        return slice(start, start + 6)

    # rows of the constraint Jacobian for every equality, by equality id
    jac = np.zeros((data.nefc, nv))
    if data.nefc:
        if mujoco.mj_isSparse(model):
            mujoco.mju_sparse2dense(jac, data.efc_J, data.efc_J_rownnz, data.efc_J_rowadr,
                                    data.efc_J_colind)
        else:
            jac = np.asarray(data.efc_J).reshape(-1)[: data.nefc * nv].reshape(data.nefc, nv)
    eq_rows: dict[int, list[int]] = {}
    for i in range(data.nefc):
        if data.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_EQUALITY:
            eq_rows.setdefault(int(data.efc_id[i]), []).append(i)

    # what holds things exactly: attachment name -> rows
    holds: dict[str, np.ndarray] = {}
    # (item id, label, rows): driven bodies first, as the supports everything else rests on
    drives: list[tuple[str, str, np.ndarray]] = []
    pin_rows: dict[str, np.ndarray] = {}
    for b in scene.bodies:
        if b.driven and not b.fixed:
            eq = model.equality(f"d_{b.id}").id
            rows = eq_rows.get(eq, [])
            if rows:
                drives.append((b.id, f"{b.name}'s path", jac[rows].copy()))
    for c in constraints:
        a = c.attachment
        if a.kind in ("pin", "weld", "slider", "ball") or (a.kind == "rod"
                                                   and not is_formula(a.length)):
            rows = [r for eq in c.eq_ids for r in eq_rows.get(eq, [])]
            holds[a.name] = jac[rows] if rows else np.zeros((0, nv))
        if a.kind == "pin":
            row = np.zeros(nv)
            r1 = data.xmat[body_index[c.body1]].reshape(3, 3)
            axis = r1 @ c.axis1
            d1 = dofs(c.body1)  # free joints turn in their own axes
            row[d1.start + 3 : d1.stop] = c.axis1
            d2 = dofs(c.body2)
            if d2 is not None:
                r2 = data.xmat[body_index[c.body2]].reshape(3, 3)
                row[d2.start + 3 : d2.stop] -= r2.T @ axis
            pin_rows[a.id] = row
            if a.motor in HARD_MOTOR_MODES:
                label = a.name if a.name.lower().endswith("motor") else f"{a.name} motor"
                drives.append((a.id, label, row[None]))
        elif a.kind == "slider":
            # the slide is the carriage joint's own coordinate: a drive sets it outright
            row = np.zeros(nv)
            row[c.slide_dof] = 1.0
            pin_rows[a.id] = row
            if a.motor in HARD_MOTOR_MODES:
                label = a.name if a.name.lower().endswith("motor") else f"{a.name} motor"
                drives.append((a.id, label, row[None]))
        elif a.kind == "rod" and is_formula(a.length):
            # the rod's own equality row is d(length)/d(motion): exactly the drive's row
            rows = [r for eq in c.eq_ids for r in eq_rows.get(eq, [])]
            if rows:
                drives.append((a.id, f"{a.name} length", jac[rows[:1]].copy()))

    # keys: attachment names for what holds, ("drive", label) for drives
    def free_for(rows, base) -> bool:
        """Whether every motion the rows set is left free by base."""
        return _rank(_stack([base, rows])) - _rank(base) == _rank(rows)

    def blockers(rows, held: dict) -> list:
        """Names whose removal (one at a time) would free the rows' motion."""
        return [name for name in held
                if free_for(rows, _stack([v for k, v in held.items() if k != name]))]

    def check(rows, held, own: str = "") -> str | None:
        if free_for(rows, _stack(list(held.values()))):
            return None
        names = [n for n in blockers(rows, held) if n != own]
        driving = [n[1] for n in names if isinstance(n, tuple)]
        holding = [n for n in names if not isinstance(n, tuple)]
        if driving:  # the root cause, from where the user stands
            return "driven by " + ", ".join(driving)
        if holding:
            return "held by " + ", ".join(holding)
        return "held by the other attachments together"

    held = dict(holds)
    accepted: dict[str, np.ndarray] = {}  # drive label -> row
    names = {c.attachment.id: c.attachment.name for c in constraints}
    for aid, label, rows in drives:
        why = check(rows, held, names.get(aid, ""))
        if why is None:
            held["drive", label] = rows
            accepted[label] = rows
        elif isinstance(scene.item(aid), Body):
            out.conflicts[aid] = (
                f"{label} cannot move it: some of that motion is already {why}. Remove what "
                "holds it" + (", or turn off Drive rotation if only its turning is held."
                              if scene.item(aid).drive_rotation else ".")
            )
        else:
            name = names[aid]
            kind = scene.item(aid).kind
            what = ("length change" if label == f"{name} length" else
                    "slide" if kind == "slider" else "turn")
            out.conflicts[aid] = (
                f"{label} cannot drive: that {what} is already {why}. "
                + ("Switch the other motor to torque mode, or use torque mode here."
                   if why.startswith("driven") else
                   "Use torque mode, or remove what holds it." if what == "turn" else
                   "Use force mode, or remove what holds it." if what == "slide"
                   else f"Give {name} a fixed length, or remove what holds it.")
            )
    # couplings: one row each, checked after the motors, so a coupling between two joints
    # that are both driven already is the one refused
    for cp in scene.couplings:
        rows = eq_rows.get(model.equality(f"g_{cp.id}").id, [])
        if not rows:
            continue
        row = jac[rows].copy()
        ja, jb = scene.item(cp.joint_a), scene.item(cp.joint_b)
        why = check(row, held)
        if why is None:
            # it must not lock the mechanism: each joint must still be able to move under
            # the attachments and the coupling (motors aside)
            plain = _stack([*(v for k, v in held.items() if not isinstance(k, tuple)), row])
            stuck = [j.name for j in (ja, jb) if j.id in pin_rows
                     and not free_for(pin_rows[j.id][None], plain)]
            if stuck:
                why = "locked: " + " and ".join(stuck) + " could no longer move"
        if why is None:
            held[cp.name] = row
            holds[cp.name] = row
        elif why.startswith("locked"):
            out.conflicts[cp.id] = (
                f"{cp.name} would lock the mechanism: {why[len('locked: '):]}. Check the "
                "ratio and which joints it links, or remove it.")
        else:
            out.conflicts[cp.id] = (
                f"{cp.name} cannot couple {ja.name} and {jb.name}: that motion is already "
                f"{why}. " + ("Switch one of the motors to torque or force mode, or remove "
                              "the coupling." if why.startswith("driven") else
                              "Remove the coupling, or what holds those joints."))
    for aid, row in pin_rows.items():
        if aid in out.conflicts:
            out.drivable[aid] = out.conflicts[aid]
            continue
        label = next((lbl for a2, lbl, _ in drives if a2 == aid), None)
        others = {k: v for k, v in held.items() if k != ("drive", label)}
        why = check(row[None], others, names[aid])
        what = "slide" if scene.item(aid).kind == "slider" else "turn"
        out.drivable[aid] = None if why is None else f"This {what} is already {why}."

    # each body's freedom under the attachments, then with the drives
    static = _stack(list(holds.values()))
    every = _stack(list(held.values()))
    n_static = _nullspace(static, nv)
    n_every = _nullspace(every, nv)
    touches: dict[str, list[str]] = {}
    for c in constraints:
        if c.attachment.name in holds:
            for bid in (c.body1, c.body2):
                if bid:
                    touches.setdefault(bid, []).append(c.attachment.name)
    for b in scene.bodies:
        d = dofs(b.id)
        if d is None:
            out.bodies[b.id] = BodyFreedom(0, 0, 0, fixed=True)
            continue
        block = n_static[d]
        bf = BodyFreedom(_rank(block), _rank(block[:3]), _rank(block[3:]))
        if bf.free < 6:
            bf.held_by = sorted(set(touches.get(b.id, [])))
        bf.left = _rank(n_every[d])
        if bf.left < bf.free:
            for label, row in accepted.items():
                if _rank(_nullspace(_stack([static, row]), nv)[d]) < bf.free:
                    bf.driven_by.append(label)
        out.bodies[b.id] = bf
    return out
