"""Contact materials: bounce (restitution), rolling friction and friction for pairs."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from physics_sim.scene import Scene
from physics_sim.simulation import Simulation, bounce_damping, build_mjcf


def drop_apex(e: float, height: float = 1.0, mass: float = 1.0) -> float:
    """Drop a ball from height (bottom above the ground); the top of its first bounce."""
    s = Scene()
    s.settings.air_density = 0.0
    r = 0.05
    b = s.add_body("sphere", position=[0, 0, height + r], mass=mass)
    b.size[0], b.restitution = r, e
    sim = Simulation(s)
    hit, apex = False, 0.0
    for _ in range(round(4 * math.sqrt(height) / sim.model.opt.timestep)):
        sim.step(1)
        z = sim.body_pose(b.id)[0][2] - r
        vz = sim._velocity(b.id)[5]
        hit = hit or z < 1e-3
        if hit and vz > 0:
            apex = max(apex, z)
        if hit and apex > 0 and vz < 0:
            break
    return apex


@pytest.mark.parametrize("e", [0.3, 0.5, 0.8, 0.95])
@pytest.mark.parametrize("height", [0.2, 1.0, 3.0])
def test_a_ball_bounces_to_e_squared_of_its_drop(e, height):
    # stated tolerance: restitution within ±0.04 (±0.02 from e = 0.5 up), drops of 0.2–3 m
    measured = math.sqrt(drop_apex(e, height) / height)
    assert measured == pytest.approx(e, abs=0.04 if e < 0.5 else 0.02)


def test_bounce_does_not_depend_on_mass():
    assert drop_apex(0.6, mass=0.1) == pytest.approx(drop_apex(0.6, mass=20.0), rel=1e-3)


def test_the_damping_calibration_is_monotonic():
    zetas = [bounce_damping(e) for e in (0.1, 0.3, 0.5, 0.7, 0.9, 0.99)]
    assert all(a > b for a, b in itertools.pairwise(zetas))


def test_no_bounce_keeps_the_usual_contact():
    s = Scene()
    s.add_body("box")
    assert "<pair" not in build_mjcf(s)[0]


def test_rolling_friction_slows_a_rolling_ball_at_mu_g_over_1_4_r():
    s = Scene()
    s.settings.air_density = 0.0
    r, mu_r = 0.1, 0.01
    b = s.add_body("sphere", position=[0, 0, r], mass=1.0)
    b.size[0], b.rolling_friction = r, mu_r
    sim = Simulation(s)
    sim.data.qvel[0], sim.data.qvel[4] = 1.0, 1.0 / r  # rolling at 1 m/s
    speeds = []
    for _ in range(500):
        sim.step(1)
        speeds.append(sim._velocity(b.id)[3])
    decel = np.polyfit(np.arange(500) * sim.model.opt.timestep, speeds, 1)[0]
    # solid sphere: (I + m r²) α = -μr m g, so a = -μr g / (1.4 r)
    assert decel == pytest.approx(-mu_r * 9.81 / (1.4 * r), rel=0.01)


def incline(mu_block, angle=20.0, pair=None):
    """A block on a fixed plank tilted by angle; returns how far it slid in 1 s."""
    s = Scene()
    s.settings.air_density = 0.0
    th = math.radians(angle)
    plank = s.add_body("box", position=[0, 0, 0.5], size=[3.0, 1.0, 0.1], fixed=True)
    plank.rotation = [0.0, -angle, 0.0]
    plank.friction = 0.8
    n = plank.matrix()[:, 2]  # the plank's top face normal
    assert th > 0
    block = s.add_body("box", position=list(np.array([0, 0, 0.5]) + 0.151 * n),
                       size=[0.2, 0.2, 0.2], mass=1.0)
    block.rotation = [0.0, -angle, 0.0]
    block.friction = mu_block
    if pair is not None:
        s.settings.pair_friction.append([block.id, plank.id, pair])
    sim = Simulation(s)
    start = sim.body_pose(block.id)[0]
    sim.step(1000)
    return float(np.linalg.norm(sim.body_pose(block.id)[0] - start))


def test_friction_is_the_larger_of_the_two_unless_a_pair_sets_it():
    th = math.radians(20)
    # the plank's 0.8 holds it (tan 20° = 0.36): it only settles and creeps a millimetre or two
    assert incline(0.1) < 5e-3
    slid = incline(0.1, pair=0.1)
    assert slid == pytest.approx(0.5 * 9.81 * (math.sin(th) - 0.1 * math.cos(th)), rel=0.02)


def test_a_bouncy_body_keeps_the_larger_friction():
    s = Scene()
    s.settings.air_density = 0.0
    b = s.add_body("box")
    b.restitution, b.friction = 0.5, 0.1
    xml = build_mjcf(s)[0]
    assert 'friction="0.8 0.8' in xml  # the ground's 0.8, not the body's 0.1


def test_pairs_go_with_their_bodies_and_save(tmp_path):
    s = Scene()
    a = s.add_body("box")
    b = s.add_body("sphere")
    b.restitution, b.rolling_friction = 0.7, 0.002
    s.settings.pair_friction.append([a.id, b.id, 0.3])
    path = tmp_path / "materials.json"
    s.save(path)
    loaded = Scene.load(path)
    assert loaded.settings.pair_friction == [[a.id, b.id, 0.3]]
    assert (loaded.bodies[1].restitution, loaded.bodies[1].rolling_friction) == (0.7, 0.002)
    loaded.remove(b.id)
    assert loaded.settings.pair_friction == []
