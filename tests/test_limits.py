"""End stops on pins and sliders against hand calculations."""

from __future__ import annotations

import math

import pytest

from physics_sim.freedom import analyse
from physics_sim.scene import Action, Scene
from physics_sim.simulation import Recorder, SceneError, Simulation


def run(sim: Simulation, seconds: float) -> None:
    sim.step(round(seconds / sim.model.opt.timestep))


def arm(**pin_kw):
    """A 1 kg, 0.5 m arm hinged at one end to the ground, starting level."""
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    b = s.add_body("box", position=[0.25, 0, 1], size=[0.5, 0.05, 0.05], mass=1.0)
    pin = s.add_attachment("pin", body_a=None, point_a=[0, 0, 1], body_b=b.id, axis=[0, 1, 0],
                           **pin_kw)
    return s, b, pin


def test_a_pin_stops_at_its_max_angle_and_reports_the_stop_torque():
    s, _, pin = arm(limit_hi=30.0)  # + about y turns the arm down
    sim = Simulation(s)
    run(sim, 3.0)
    r = sim.readouts()[pin.id]
    assert r.angle == pytest.approx(30.0, abs=0.2)
    # the stop holds the weight's moment about the pivot: m g (L/2) cos 30°
    assert -r.limit_force == pytest.approx(9.81 * 0.25 * math.cos(math.radians(30)), rel=5e-3)
    assert r.at_limit and sim.ev.ns["Pin1"].at_limit == 1.0


def test_stops_only_push_at_the_end():
    s, _, pin = arm(limit_lo=-10.0, limit_hi=60.0)
    sim = Simulation(s)
    run(sim, 0.1)  # falling, between the stops
    r = sim.readouts()[pin.id]
    assert 0 < r.angle < 60 and not r.at_limit and r.limit_force == 0.0
    # a stop only on the other side changes nothing about the fall
    free_s, _, free_pin = arm()
    low_s, _, low_pin = arm(limit_lo=-10.0)
    a, b = Simulation(free_s), Simulation(low_s)
    run(a, 0.3)
    run(b, 0.3)
    assert b.readouts()[low_pin.id].angle == pytest.approx(a.readouts()[free_pin.id].angle,
                                                          rel=2e-3)


def test_a_slider_stops_at_its_travel_and_holds_the_weight_component():
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    b = s.add_body("box", position=[0, 0, 1], mass=2.0)
    th = math.radians(30)
    sl = s.add_attachment("slider", body_a=None, point_a=[0, 0, 1], body_b=b.id,
                          axis=[math.cos(th), 0, -math.sin(th)], limit_lo=-0.1, limit_hi=0.2)
    sim = Simulation(s)
    run(sim, 1.0)
    r = sim.readouts()[sl.id]
    assert r.position == pytest.approx(0.2, abs=1e-3)
    assert r.limit_force == pytest.approx(-2 * 9.81 * math.sin(th), rel=5e-3)
    assert r.at_limit


def test_a_slider_motor_pushing_into_its_stop_is_held_there():
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    s.settings.gravity = [0.0, 0.0, 0.0]
    b = s.add_body("box", position=[0, 0, 1], mass=1.0)
    sl = s.add_attachment("slider", body_a=None, point_a=[0, 0, 1], body_b=b.id, axis=[1, 0, 0],
                          motor="force", motor_torque=-15.0, limit_lo=-0.05)
    sim = Simulation(s)
    run(sim, 1.0)
    r = sim.readouts()[sl.id]
    assert r.position == pytest.approx(-0.05, abs=1e-3) and r.limit_force == pytest.approx(15.0,
                                                                                        rel=1e-3)


def test_the_conflict_check_ignores_stops():
    s, b, pin = arm(limit_lo=-45.0, limit_hi=45.0, motor="speed", motor_speed=1.0)
    free = analyse(s)
    assert not free.conflicts and free.drivable[pin.id] is None
    assert free.bodies[b.id].left == 0  # the motor decides the one freedom the pin leaves
    pin.motor = "none"
    assert analyse(s).bodies[b.id].free == 1
    pin.motor = "speed"
    s.add_attachment("weld", body_a=None, point_a=[0, 0, 1], body_b=b.id)
    with pytest.raises(SceneError, match="Pin1 motor cannot drive: that turn is already held "
                                         "by Weld1"):
        Simulation(s)


def test_a_rule_can_watch_for_the_stop(tmp_path):
    s, _, pin = arm(limit_hi=45.0)
    s.add_rule(name="Hit", condition="Pin1.at_limit > 0.5", actions=[Action("pause")])
    sim = Simulation(s)
    rec = Recorder(sim.channel_names(), sim.channel_units())
    while not sim.pause_requested and sim.time < 2:
        sim.step(5)
        rec.add(sim.sample())
    assert sim.events and sim.events[0][1] == "Hit"
    assert sim.readouts()[pin.id].angle == pytest.approx(45.0, abs=1.0)
    assert rec.unit("Pin1 stop") == "N·m"
    path = tmp_path / "limits.json"
    s.save(path)
    loaded = Scene.load(path).attachments[0]
    assert loaded.limit_hi == 45.0 and loaded.limit_lo is None
