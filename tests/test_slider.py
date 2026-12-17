"""Slider (prismatic) joints against hand calculations, and how they fit the other systems."""

from __future__ import annotations

import math

import numpy as np
import pytest

from physics_sim.freedom import analyse
from physics_sim.scene import Action, Scene
from physics_sim.simulation import Recorder, SceneError, Simulation


def run(sim: Simulation, seconds: float) -> None:
    sim.step(round(seconds / sim.model.opt.timestep))


def floating(mass=2.0, gravity=True):
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    if not gravity:
        s.settings.gravity = [0.0, 0.0, 0.0]
    b = s.add_body("box", position=[0, 0, 1], mass=mass)
    return s, b


def test_a_slider_on_an_incline_accelerates_at_g_sin_theta():
    s, b = floating()
    th = math.radians(30)
    sl = s.add_attachment("slider", body_a=None, point_a=[0, 0, 1], body_b=b.id,
                          axis=[math.cos(th), 0, -math.sin(th)])
    sim = Simulation(s)
    run(sim, 1.0)
    r = sim.readouts()[sl.id]
    # stated tolerance: the hidden carriage adds 0.1 % inertia along the slide (see
    # CARRIAGE_MASS), and time stepping adds dt/t = 0.1 % to the distance
    assert r.position == pytest.approx(0.5 * 9.81 * math.sin(th), rel=2.5e-3)
    assert sim.ev.ns["Slider1"].speed == pytest.approx(9.81 * math.sin(th), rel=1.5e-3)
    # the rail pushes square to the slide with m g cos(theta), and nothing turns
    assert np.linalg.norm(r.force) == pytest.approx(2 * 9.81 * math.cos(th), rel=1e-3)
    assert np.abs(sim.body_pose(b.id)[1] - np.eye(3)).max() < 1e-6


def test_a_horizontal_slider_holds_the_body_up_and_square():
    s, b = floating()
    sl = s.add_attachment("slider", body_a=None, point_a=[0, 0, 1], body_b=b.id, axis=[1, 0, 0])
    s.add_load("torque", b.id, magnitude="5", direction=[0, 1, 0])  # tries to tip it
    sim = Simulation(s)
    run(sim, 1.0)
    pos, rot = sim.body_pose(b.id)
    # stiff, not rigid: joints in this app give way by about a millimetre under load
    assert pos == pytest.approx([0, 0, 1], abs=1e-3)
    assert np.abs(rot - np.eye(3)).max() < 1e-3
    r = sim.readouts()[sl.id]
    assert r.force[2] == pytest.approx(2 * 9.81, rel=1e-3)
    assert np.linalg.norm(r.torque) == pytest.approx(5.0, rel=1e-3)


def test_linear_motor_modes():
    s, b = floating(mass=4.0, gravity=False)
    sl = s.add_attachment("slider", body_a=None, point_a=[0, 0, 1], body_b=b.id, axis=[1, 0, 0],
                          motor="force", motor_torque=8.0)
    sim = Simulation(s)
    run(sim, 1.0)
    assert sim.readouts()[sl.id].position == pytest.approx(0.5 * 2.0, rel=2e-3)  # a = F/m
    sl.motor, sl.motor_speed, sl.motor_gain, sl.motor_torque = "speed", 0.5, 200.0, 100.0
    sim = Simulation(s)
    run(sim, 1.0)
    assert sim.ev.ns["Slider1"].speed == pytest.approx(0.5, rel=1e-3)
    sl.motor, sl.motor_position = "position", "0.25*step(t, 0.5)"
    sim = Simulation(s)
    run(sim, 3.0)
    r = sim.readouts()[sl.id]
    assert r.position == pytest.approx(0.25, abs=1e-3) and r.target == pytest.approx(0.25)


def test_a_position_servo_stalls_at_its_force_limit():
    s, b = floating(mass=2.0)
    sl = s.add_attachment("slider", body_a=None, point_a=[0, 0, 1], body_b=b.id, axis=[0, 0, 1],
                          motor="position", motor_position=0.5, motor_torque=10.0)
    sim = Simulation(s)
    run(sim, 1.0)
    r = sim.readouts()[sl.id]
    assert r.stalled and r.motor_torque == pytest.approx(10.0)
    assert r.position < 0  # 10 N can't hold up 19.6 N


def test_body_to_body_slider_pushes_both_apart():
    """An internal motor force: momentum stays zero, each body moving at F t / m."""
    s, a = floating(mass=3.0, gravity=False)
    b = s.add_body("box", position=[0.5, 0, 1], mass=1.0)
    s.add_attachment("slider", body_a=a.id, point_a=[0.25, 0, 0], body_b=b.id, axis=[1, 0, 0],
                     motor="force", motor_torque=6.0)
    sim = Simulation(s)
    run(sim, 1.0)
    va, vb = sim.ev.ns["Box1"].vx, sim.ev.ns["Box2"].vx
    assert 3.0 * va + 1.0 * vb == pytest.approx(0.0, abs=0.02)
    assert vb == pytest.approx(6.0, rel=0.01) and va == pytest.approx(-2.0, rel=0.01)
    assert sim.ev.ns["Slider1"].position == pytest.approx(0.5 * 8.0, rel=0.01)  # relative: F/μ


def test_conflict_check_for_sliders():
    s, b = floating()
    sl = s.add_attachment("slider", body_a=None, point_a=[0, 0, 1], body_b=b.id, axis=[1, 0, 0],
                          motor="position", motor_position=0.2)
    free = analyse(s)
    assert not free.conflicts and free.drivable[sl.id] is None
    sl.motor = "none"
    f = analyse(s).bodies[b.id]
    assert (f.free, f.slides, f.turns) == (1, 1, 0) and f.held_by == ["Slider1"]
    sl.motor = "position"
    s.add_attachment("weld", body_a=None, point_a=[0, 0, 1], body_b=b.id)
    with pytest.raises(SceneError, match="Slider1 motor cannot drive: that slide is already "
                                         "held by Weld1"):
        Simulation(s)
    sl.motor = "force"  # a push never conflicts
    Simulation(s)


def test_second_drive_on_a_slid_body_is_refused():
    s, b = floating()
    s.add_attachment("slider", body_a=None, point_a=[0, 0, 1], body_b=b.id, axis=[1, 0, 0],
                     motor="speed", motor_speed=0.1)
    b.driven = True
    b.path = ["0.1*t", 0.0, 0.0]
    with pytest.raises(SceneError, match="Box1's path cannot move it"):
        Simulation(s)


def test_rules_switch_and_break_a_slider():
    s, b = floating(mass=1.0)
    sl = s.add_attachment("slider", body_a=None, point_a=[0, 0, 1], body_b=b.id, axis=[1, 0, 0],
                          motor="force", motor_torque=2.0, motor_on=False)
    s.add_rule(name="Go", condition="t > 0.5", actions=[Action("on", sl.id)])
    s.add_rule(name="Drop", condition="Slider1.position > 0.25", actions=[Action("break", sl.id)])
    sim = Simulation(s)
    run(sim, 0.5)
    assert sim.ev.ns["Slider1"].position == pytest.approx(0.0, abs=1e-6)
    run(sim, 1.5)
    assert [e[1] for e in sim.events] == ["Go", "Drop"]
    assert sim.events[1][0] == pytest.approx(1.0, abs=0.01)  # x = ½ (2 N / 1 kg) t²
    assert sim.readouts()[sl.id].broken and sim.body_pose(b.id)[0][2] < 0


def test_slider_channels_readings_and_save(tmp_path):
    s, b = floating()
    s.add_attachment("slider", body_a=None, point_a=[0, 0, 1], body_b=b.id, axis=[0, 1, 0],
                     motor="speed", motor_speed="0.2")
    sim = Simulation(s)
    rec = Recorder(sim.channel_names(), sim.channel_units())
    run(sim, 0.5)
    rec.add(sim.sample())
    assert rec.unit("Slider1 position") == "m" and rec.unit("Slider1 motor force") == "N"
    assert rec.column("Slider1 motor speed")[-1] == pytest.approx(0.2, rel=0.01)
    assert sim.ev.ns["Slider1"].force == pytest.approx(sim.readouts()[s.attachments[0].id]
                                                       .motor_torque)
    path = tmp_path / "slider.json"
    s.save(path)
    a = Scene.load(path).attachments[0]
    assert a.kind == "slider" and a.motor_speed == "0.2" and a.axis == [0, 1, 0]
