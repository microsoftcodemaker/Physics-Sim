"""Ball joints against hand calculations, and how they fit the other systems."""

from __future__ import annotations

import math

import numpy as np
import pytest

from physics_sim.freedom import analyse
from physics_sim.scene import Action, Scene
from physics_sim.simulation import Recorder, SceneError, Simulation


def run(sim: Simulation, seconds: float) -> None:
    sim.step(round(seconds / sim.model.opt.timestep))


def pendulum(length=0.5, mass=1.0):
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    bob = s.add_body("sphere", position=[length, 0, 1], mass=mass)
    bob.size[0] = 0.02
    ball = s.add_attachment("ball", body_a=None, point_a=[0, 0, 1], body_b=bob.id)
    return s, bob, ball


def test_a_ball_joint_pendulum_swings_through_the_bottom_at_sqrt_2gl():
    s, bob, ball = pendulum()
    sim = Simulation(s)
    best = (0.0, None)
    for _ in range(600):
        sim.step(1)
        v = float(np.linalg.norm(sim._velocity(bob.id)[3:]))
        if v > best[0]:
            best = (v, sim.readouts()[ball.id].force.copy())
    v, force = best
    assert v == pytest.approx(math.sqrt(2 * 9.81 * 0.5), rel=2e-3)
    # at the bottom the joint pulls up with m g + m v²/L = 3 m g; and carries no moment
    assert np.linalg.norm(force) == pytest.approx(3 * 9.81, rel=5e-3)
    assert np.linalg.norm(sim.readouts()[ball.id].torque) < 1e-6
    assert sim.body_pose(bob.id)[0] @ [0, 1, 0] == pytest.approx(0.0, abs=1e-9)


def test_a_conical_pendulum_keeps_its_cone():
    """Started at the right speed it circles at a steady angle: v² = g L sinθ tanθ."""
    s, bob, ball = pendulum(length=1.0)
    th = math.radians(30)
    bob.position = [math.sin(th), 0.0, 1 - math.cos(th)]
    v = math.sqrt(9.81 * math.sin(th) * math.tan(th))
    s.add_load("impulse", bob.id, magnitude=str(bob.mass * v), direction=[0, 1, 0],
               fire_time=0.0)
    sim = Simulation(s)
    heights, forces = [], []
    for _ in range(40):
        run(sim, 0.05)
        heights.append(sim.body_pose(bob.id)[0][2])
        forces.append(np.linalg.norm(sim.readouts()[ball.id].force))
    assert np.ptp(heights) < 5e-3 and np.mean(heights) == pytest.approx(1 - math.cos(th), abs=3e-3)
    assert np.mean(forces) == pytest.approx(bob.mass * 9.81 / math.cos(th), rel=1e-2)


def test_a_ball_joint_at_the_centre_lets_the_body_spin_every_way():
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    s.settings.gravity = [0.0, 0.0, 0.0]
    b = s.add_body("box", position=[0, 0, 1], size=[0.2, 0.2, 0.2], mass=6.0)
    s.add_attachment("ball", body_a=None, point_a=[0, 0, 1], body_b=b.id)
    s.add_load("torque", b.id, magnitude="0.04", direction=[1, 1, 0])
    sim = Simulation(s)
    run(sim, 0.5)
    inertia = 6.0 * (0.2**2 + 0.2**2) / 12  # 0.04 kg·m²
    w = sim._velocity(b.id)[:3]
    assert np.linalg.norm(w) == pytest.approx(0.04 / inertia * 0.5, rel=5e-3)
    assert sim.body_pose(b.id)[0] == pytest.approx([0, 0, 1], abs=1e-6)


def test_conflict_check_for_ball_joints():
    s, bob, _ = pendulum()
    f = analyse(s).bodies[bob.id]
    assert f.free == 3 and f.held_by == ["Ball1"]
    # a speed motor turning it about the joint is allowed: the ball doesn't hold turns
    s.add_attachment("pin", body_a=None, point_a=[0, 0, 1], body_b=bob.id, axis=[0, 0, 1],
                     motor="speed", motor_speed=1.0)
    assert not analyse(s).conflicts
    s.attachments.pop()
    # a path moving the joint's centre is refused
    bob.driven, bob.drive_rotation = True, False
    bob.path = ["0.1*t", 0.0, 0.0]
    with pytest.raises(SceneError, match="path cannot move it: some of that motion is already "
                                         "held by Ball1"):
        Simulation(s)


def test_rules_break_a_ball_joint_and_it_is_recorded(tmp_path):
    s, _, ball = pendulum()
    s.add_rule(name="Snap", condition="Ball1.F > 20", actions=[Action("break", ball.id)])
    sim = Simulation(s)
    rec = Recorder(sim.channel_names(), sim.channel_units())
    run(sim, 1.0)
    rec.add(sim.sample())
    assert [e[1] for e in sim.events] == ["Snap"] and sim.readouts()[ball.id].broken
    assert rec.unit("Ball1 |F|") == "N"
    path = tmp_path / "ball.json"
    s.save(path)
    assert Scene.load(path).attachments[0].kind == "ball"
