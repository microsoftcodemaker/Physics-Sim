"""Rules: when a condition becomes true, do something."""

from __future__ import annotations

import pytest

from physics_sim.scene import Action, Scene
from physics_sim.simulation import SceneError, Simulation


def run(sim: Simulation, seconds: float) -> None:
    sim.step(round(seconds / sim.model.opt.timestep))


def hanging_box(mass=2.0):
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    b = s.add_body("box", position=[0, 0, 1], mass=mass)
    rope = s.add_attachment("rope", body_a=None, point_a=[0, 0, 2], body_b=b.id,
                            point_b=[0, 0, 0.1])
    return s, b, rope


def test_a_rope_snaps_at_a_load_limit_and_the_run_pauses_there():
    s, b, rope = hanging_box()
    s.add_load("force", b.id, magnitude="10*t", direction=[0, 0, -1])
    s.add_rule(name="Snap", condition="Rope1.tension > 40",
               actions=[Action("break", rope.id), Action("pause")])
    sim = Simulation(s)
    run(sim, 5.0)
    # 2 kg × 9.81 + 10 t passes 40 N at t ≈ 2.04 s; the run stops right there
    assert sim.pause_requested
    assert sim.time == pytest.approx(2.04, abs=0.01)
    assert sim.events == [(pytest.approx(2.04, abs=0.01), "Snap", "broke Rope1; paused")]
    sim.pause_requested = False
    run(sim, 0.5)
    r = sim.readouts()[rope.id]
    assert r.broken and r.tension == 0.0
    assert sim.body_pose(b.id)[0][2] < 0.5  # falling
    assert sim.ev.ns["Rope1"].broken == 1.0 and sim.ev.ns["Snap"].count == 1.0


def test_breaking_a_weld_and_a_pin_lets_go():
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    b = s.add_body("box", position=[0, 0, 1])
    c = s.add_body("box", position=[2, 0, 1])
    weld = s.add_attachment("weld", body_a=None, point_a=[0, 0, 1], body_b=b.id)
    pin = s.add_attachment("pin", body_a=None, point_a=[2, 0, 1], body_b=c.id, axis=[0, 1, 0])
    s.add_rule(condition="t > 0.5", actions=[Action("break", weld.id), Action("break", pin.id)])
    sim = Simulation(s)
    run(sim, 0.4)
    assert sim.body_pose(b.id)[0][2] == pytest.approx(1.0, abs=1e-3)
    run(sim, 0.6)
    # free fall for ~0.5 s: about 1.2 m
    assert sim.body_pose(b.id)[0][2] == pytest.approx(1 - 0.5 * 9.81 * 0.5**2, abs=0.03)
    assert sim.body_pose(c.id)[0][2] < 0
    assert sim.readouts()[weld.id].broken and not any(sim.readouts()[weld.id].force)


def test_rules_switch_loads_and_motors():
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    s.settings.gravity = [0.0, 0.0, 0.0]
    b = s.add_body("box", position=[0, 0, 1], mass=1.0)
    push = s.add_load("force", b.id, magnitude="2", direction=[1, 0, 0], enabled=False)
    bar = s.add_body("box", position=[3, 0, 1])
    pin = s.add_attachment("pin", body_a=None, point_a=[3, 0, 1], body_b=bar.id, axis=[0, 0, 1],
                           motor="speed", motor_speed=1.0, motor_torque=50.0, motor_gain=50.0,
                           motor_on=False)
    s.add_rule(name="Go", condition="t > 1",
               actions=[Action("on", push.id), Action("on", pin.id)])
    s.add_rule(name="Stop", condition="Box1.vx > 1",
               actions=[Action("off", push.id), Action("off", pin.id)])
    sim = Simulation(s)
    run(sim, 1.0)
    assert sim.ev.ns["Box1"].vx == pytest.approx(0.0, abs=1e-9)
    assert sim.readouts()[pin.id].motor_speed == pytest.approx(0.0, abs=1e-9)
    run(sim, 1.0)  # pushed at 2 m/s² from t = 1 until vx passes 1 m/s, at t ≈ 1.5
    assert [e[1] for e in sim.events] == ["Go", "Stop"]
    assert sim.events[1][0] == pytest.approx(1.5, abs=0.01)
    assert sim.ev.ns["Box1"].vx == pytest.approx(1.0, abs=0.01)
    assert sim.ev.ns["Force1"].on == 0.0 and sim.ev.ns["Pin1"].motor_on == 0.0


def test_set_a_parameter_every_time_a_condition_turns_true():
    """A bang-bang thermostat-style loop: a rule flips the push each time x crosses 0."""
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    s.settings.gravity = [0.0, 0.0, 0.0]
    b = s.add_body("box", position=[0, 0, 1], mass=1.0)
    p = s.add_variable("parameter", name="push", value=1.0)
    s.add_load("force", b.id, magnitude="push", direction=[1, 0, 0])
    s.add_rule(name="Flip", condition="Box1.x * push > 0.1", repeat=True,
               actions=[Action("set", p.id, "-push")])
    sim = Simulation(s)
    run(sim, 6.0)
    flips = [e for e in sim.events if e[1] == "Flip"]
    assert len(flips) >= 2
    assert abs(sim.body_pose(b.id)[0][0]) < 0.5  # it stays near the middle
    assert sim.ev.ns["Flip"].count == len(flips)
    assert s.variables[0].value == 1.0  # the scene itself is unchanged


def test_a_once_rule_fires_once_and_rules_can_fire_impulses():
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    s.settings.gravity = [0.0, 0.0, 0.0]
    b = s.add_body("box", position=[0, 0, 1], mass=2.0)
    kick = s.add_load("impulse", b.id, magnitude="4", direction=[0, 1, 0])
    s.add_rule(name="Kick", condition="t > 0.2 and t < 0.25 or t > 0.5",
               actions=[Action("fire", kick.id)])
    sim = Simulation(s)
    run(sim, 1.0)
    assert len(sim.events) == 1
    assert sim.ev.ns["Box1"].vy == pytest.approx(2.0, rel=0.01)  # 4 N·s / 2 kg
    assert sim.ev.ns["Kick"].last == pytest.approx(0.201, abs=0.002)


def test_disabled_rules_never_fire():
    s, _, rope = hanging_box()
    s.add_rule(condition="t > 0.1", actions=[Action("break", rope.id)], enabled=False)
    sim = Simulation(s)
    run(sim, 0.5)
    assert not sim.events and not sim.broken


def test_rule_mistakes_are_explained():
    s, _b, rope = hanging_box()
    r = s.add_rule(condition="Rope1.stretch > 1", actions=[Action("break", rope.id)])
    with pytest.raises(SceneError, match="no reading 'stretch'"):
        Simulation(s)
    r.condition = "t > 1"
    r.actions = [Action("set", rope.id, "1")]
    with pytest.raises(SceneError, match="not a parameter"):
        Simulation(s)
    r.actions = [Action("break", "")]
    with pytest.raises(SceneError, match="nothing chosen"):
        Simulation(s)


def test_removing_an_item_removes_actions_on_it_and_rules_save(tmp_path):
    s, _b, rope = hanging_box()
    s.add_rule(condition="t > 1", actions=[Action("break", rope.id), Action("pause")])
    path = tmp_path / "rules.json"
    s.save(path)
    loaded = Scene.load(path)
    assert loaded.rules[0].actions[0] == Action("break", rope.id)
    loaded.remove(rope.id)
    assert loaded.rules[0].actions == [Action("pause")]
