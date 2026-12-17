"""Contact validation: textbook results for friction, rolling, tipping, stacking, bouncing.

The tolerances here are the ones stated in the README, set a little above the errors
measured when they were written (in brackets after each).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from physics_sim.scene import Scene, euler_xyz_to_matrix, matrix_to_euler_xyz
from physics_sim.simulation import Simulation

G = 9.81


def on_incline(angle: float, shape: str, size, mu: float, mass: float = 1.0):
    """A body resting on a fixed plank tilted by angle (°) about y, sloping down +x."""
    s = Scene()
    s.settings.air_density = 0.0
    s.settings.ground = False
    plank = s.add_body("box", position=[0, 0, 0], size=[6.0, 2.0, 0.1], fixed=True)
    plank.rotation = [0.0, -angle, 0.0]
    plank.friction = mu
    n = plank.matrix()[:, 2]
    b = s.add_body(shape, mass=mass)
    b.size, b.friction = list(size), mu
    if shape == "box":
        b.rotation, half = [0.0, -angle, 0.0], size[2] / 2
    else:
        half = size[0]
        if shape == "cylinder":  # axis across the slope, so it rolls down it
            turn = plank.matrix() @ euler_xyz_to_matrix([90.0, 0.0, 0.0])
            b.rotation = [float(v) for v in matrix_to_euler_xyz(turn)]
    b.position = [float(v) for v in (0.05 + half + 1e-4) * n]
    return s, b


def moved(s: Scene, b, seconds: float = 1.0) -> tuple[float, float]:
    """(distance travelled, tilt in °) after some time."""
    sim = Simulation(s)
    p0, r0 = sim.body_pose(b.id)
    sim.step(round(seconds / sim.model.opt.timestep))
    p1, r1 = sim.body_pose(b.id)
    tilt = math.degrees(math.acos(float(np.clip(r0[:, 2] @ r1[:, 2], -1.0, 1.0))))
    return float(np.linalg.norm(p1 - p0)), tilt


@pytest.mark.parametrize("angle, mu", [(35, 0.5), (30, 0.2), (45, 0.8)])
def test_a_block_slides_at_g_sin_minus_mu_cos_above_the_friction_angle(angle, mu):
    th = math.radians(angle)
    dist, tilt = moved(*on_incline(angle, "box", [0.2, 0.2, 0.2], mu))
    expected = 0.5 * G * (math.sin(th) - mu * math.cos(th))
    assert dist == pytest.approx(expected, rel=5e-3)  # (≤ 0.23 %)
    # friction acts at the base, below the centre of mass, so the block leans onto its front
    # edge a little in the soft contact (≤ 1.5°)
    assert tilt < 2.0


@pytest.mark.parametrize("angle, mu", [(20, 0.5), (25, 0.6)])
def test_a_block_holds_below_the_friction_angle(angle, mu):
    assert math.tan(math.radians(angle)) < mu
    dist, _ = moved(*on_incline(angle, "box", [0.2, 0.2, 0.2], mu))
    assert dist < 3e-3  # settles and creeps a little: soft contact (1.2 mm)


@pytest.mark.parametrize("shape, size, k", [("sphere", [0.1, 0.0, 0.0], 5 / 7),
                                            ("cylinder", [0.1, 0.2, 0.0], 2 / 3)])
def test_rolling_down_an_incline_without_slipping(shape, size, k):
    """Solid sphere: a = 5/7 g sinθ; solid cylinder: a = 2/3 g sinθ."""
    dist, _ = moved(*on_incline(20, shape, size, 1.0))
    assert dist == pytest.approx(0.5 * k * G * math.sin(math.radians(20)), rel=2e-3)  # (0.05 %)


@pytest.mark.parametrize("angle, falls", [(10.5, False), (12.0, True)])
def test_a_tall_block_tips_past_tan_w_over_h(angle, falls):
    """w/h = 0.2 tips at 11.31° (high friction, so it can't slide first)."""
    dist, tilt = moved(*on_incline(angle, "box", [0.1, 0.1, 0.5], 0.8), seconds=2.0)
    if falls:
        assert tilt > 80
    else:
        assert tilt < 0.5 and dist < 3e-3


@pytest.mark.parametrize("angle, slides", [(15.0, False), (20.0, True)])
def test_a_flat_block_slides_rather_than_tips(angle, slides):
    """w/h = 4 never tips; μ = 0.3 slides past 16.7°."""
    dist, tilt = moved(*on_incline(angle, "box", [0.4, 0.4, 0.1], 0.3), seconds=2.0)
    assert tilt < 0.5
    assert (dist > 0.5) == slides and (dist < 3e-3) == (not slides)


def test_a_stack_stays_standing():
    s = Scene()
    s.settings.air_density = 0.0
    boxes = [s.add_body("box", position=[0, 0, 0.1 + 0.2001 * k], size=[0.2, 0.2, 0.2])
             for k in range(6)]
    sim = Simulation(s)
    p0 = sim.body_pose(boxes[-1].id)[0]
    sim.step(5000)
    p1, r1 = sim.body_pose(boxes[-1].id)
    assert np.linalg.norm((p1 - p0)[:2]) < 1e-6  # (0)
    assert -6e-3 < (p1 - p0)[2] < 0  # each of 6 contacts settles about 0.5 mm (3.2 mm)
    assert np.abs(r1 - np.eye(3)).max() < 1e-6


def test_bounce_heights_follow_e_squared():
    """Summary of tests/test_materials.py: e = 0.5 from 1 m bounces to 0.25 m."""
    s = Scene()
    s.settings.air_density = 0.0
    b = s.add_body("sphere", position=[0, 0, 1.05], mass=1.0)
    b.size[0], b.restitution = 0.05, 0.5
    sim = Simulation(s)
    hit, apex = False, 0.0
    for _ in range(2500):
        sim.step(1)
        z = sim.body_pose(b.id)[0][2] - 0.05
        hit = hit or z < 1e-3
        if hit and sim._velocity(b.id)[5] > 0:
            apex = max(apex, z)
    assert math.sqrt(apex) == pytest.approx(0.5, abs=0.02)  # (0.008)


def test_rolling_friction_stops_a_ball():
    """μr = 0.005 m on a 0.1 m ball rolling at 1 m/s stops in v²/(2 μr g/(1.4 r)) = 1.43 m."""
    s = Scene()
    s.settings.air_density = 0.0
    b = s.add_body("sphere", position=[0, 0, 0.1], mass=1.0)
    b.size[0], b.rolling_friction = 0.1, 0.005
    sim = Simulation(s)
    sim.data.qvel[0], sim.data.qvel[4] = 1.0, 10.0
    sim.step(5000)
    stop = sim.body_pose(b.id)[0][0]
    # rolling friction is soft at low speed, so it creeps a little before stopping (1.5 %)
    assert stop == pytest.approx(1.0 / (2 * 0.005 * G / 0.14), rel=0.025)
    assert abs(sim._velocity(b.id)[3]) < 1e-3
