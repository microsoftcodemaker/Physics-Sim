"""Compound bodies: several bodies grouped into one rigid body."""

from __future__ import annotations

import math

import numpy as np
import pytest

from physics_sim.freedom import analyse
from physics_sim.scene import Scene, snap_point, snap_points
from physics_sim.simulation import Simulation


def run(sim: Simulation, seconds: float) -> None:
    sim.step(round(seconds / sim.model.opt.timestep))


def dumbbell(d=0.3, m=2.0, r=0.05, ground=False):
    s = Scene()
    s.settings.ground = ground
    s.settings.air_density = 0.0
    a = s.add_body("sphere", position=[-d, 0, 1], mass=m)
    b = s.add_body("sphere", position=[d, 0, 1], mass=m)
    a.size[0] = b.size[0] = r
    return s, a, b


def test_mass_and_inertia_are_combined_exactly():
    s, a, b = dumbbell()
    g, note = s.group([a.id, b.id])
    assert note == "" and g.position == pytest.approx([0, 0, 1]) and g.mass == 4.0
    i_end = 2 * (2 / 5 * 2.0 * 0.05**2)
    i_side = i_end + 2 * 2.0 * 0.3**2
    assert np.diag(g.inertia_tensor()) == pytest.approx([i_end, i_side, i_side])
    sim = Simulation(s)
    m = sim.model
    i = m.body(f"b_{g.id}").id
    assert m.body_mass[i] == pytest.approx(4.0)
    assert np.sort(m.body_inertia[i]) == pytest.approx(np.sort([i_end, i_side, i_side]))


def test_a_grouped_body_spins_at_torque_over_inertia():
    s, a, b = dumbbell()
    s.settings.gravity = [0.0, 0.0, 0.0]
    g, _ = s.group([a.id, b.id])
    s.add_load("torque", g.id, magnitude="0.2", direction=[0, 0, 1])
    sim = Simulation(s)
    run(sim, 1.0)
    i_side = 2 * (2 / 5 * 2.0 * 0.05**2) + 2 * 2.0 * 0.3**2
    assert sim.ev.ns["Group1"].wz == pytest.approx(0.2 / i_side, rel=1e-3)


def test_a_grouped_compound_pendulum_swings_at_its_period():
    """Pinned at one ball's centre: T = 2π √(I_pivot / (m g d)) for small swings."""
    s, a, b = dumbbell()
    pin = s.add_attachment("pin", body_a=None, point_a=[-0.3, 0, 1], body_b=a.id,
                           axis=[0, 1, 0])
    g, _ = s.group([a.id, b.id])
    assert pin.body_b == g.id and pin.point_b == pytest.approx([-0.3, 0, 0])
    g.rotation = [0.0, 85.0, 0.0]  # nearly hanging: 5° from straight down
    g.position = list(np.array([-0.3, 0, 1]) + g.matrix() @ [0.3, 0, 0])
    sim = Simulation(s)
    angles = []
    for _ in range(3000):
        sim.step(1)
        angles.append(sim.readouts()[pin.id].angle)
    a_ = np.array(angles) - np.mean(angles)
    ups = np.where((a_[:-1] < 0) & (a_[1:] >= 0))[0]
    period = np.diff(ups).mean() * sim.model.opt.timestep
    i_pivot = 2 * (2 / 5 * 2.0 * 0.05**2) + 2.0 * 0.6**2
    small = 2 * math.pi * math.sqrt(i_pivot / (4.0 * 9.81 * 0.3))
    assert period == pytest.approx(small, rel=3e-3)  # 5° adds 0.05 %


def test_attachments_between_parts_go_and_loads_move_onto_the_group():
    s, a, b = dumbbell()
    s.add_attachment("rod", body_a=a.id, body_b=b.id)
    force = s.add_load("force", b.id, point=[0.05, 0, 0], direction=[0, 0, 1])
    g, note = s.group([a.id, b.id])
    assert "Rod1" in note and s.attachments == []
    assert force.body == g.id and force.point == pytest.approx([0.35, 0, 0])


def test_ungroup_puts_the_parts_where_the_group_is_now():
    s, a, b = dumbbell()
    s.add_attachment("pin", body_a=None, point_a=[0.3, 0, 1], body_b=b.id, axis=[0, 1, 0])
    g, _ = s.group([a.id, b.id])
    g.position = [1.0, 2.0, 3.0]
    g.rotation = [0.0, 0.0, 90.0]
    parts = s.ungroup(g.id)
    assert [p.name for p in parts] == ["Sphere1", "Sphere2"]
    assert parts[0].position == pytest.approx([1.0, 1.7, 3.0])
    assert parts[1].position == pytest.approx([1.0, 2.3, 3.0])
    pin = s.attachments[0]
    assert pin.body_b == parts[1].id and pin.point_b == pytest.approx([0, 0, 0], abs=1e-12)


def test_the_conflict_check_sees_one_body():
    s, a, b = dumbbell()
    g, _ = s.group([a.id, b.id])
    assert analyse(s).bodies[g.id].free == 6
    s.add_attachment("pin", body_a=None, point_a=[-0.3, 0, 1], body_b=g.id, axis=[0, 1, 0])
    assert analyse(s).bodies[g.id].free == 1


def test_groups_snap_to_their_parts_points():
    s = Scene()
    a = s.add_body("box", position=[0, 0, 0.5], size=[0.2, 0.2, 1.0], mass=1.0)
    b = s.add_body("box", position=[0, 0, 1.1], size=[0.4, 0.4, 0.2], mass=1.0)
    g, _ = s.group([a.id, b.id])
    names = dict(snap_points(g))
    assert "Box2: top face centre" in names and "Centre" in names
    assert g.to_world(snap_point(g, "Box2: top face centre")) == pytest.approx([0, 0, 1.2])


def test_refused_groups():
    s = Scene()
    a = s.add_body("box")
    b = s.add_body("box", fixed=True)
    assert s.group([a.id])[0] is None
    assert "all fixed" in s.group([a.id, b.id])[1]
    b.fixed, b.driven = False, True
    assert "path" in s.group([a.id, b.id])[1]


def test_groups_save_and_load_and_fall_onto_the_ground(tmp_path):
    s, a, b = dumbbell(ground=True)
    s.group([a.id, b.id])
    path = tmp_path / "group.json"
    s.save(path)
    loaded = Scene.load(path)
    g2 = loaded.bodies[0]
    assert g2.is_group and len(g2.parts) == 2 and g2.parts[1].position == pytest.approx(
        [0.3, 0, 0])
    sim = Simulation(loaded)
    run(sim, 1.0)
    assert sim.body_pose(g2.id)[0][2] == pytest.approx(0.05, abs=2e-3)  # resting on its balls
