"""Variables, formulas, drives and the conflict check."""

from __future__ import annotations

import math

import numpy as np
import pytest

from physics_sim.expressions import Evaluator, FormulaError, ident, order_formulas
from physics_sim.freedom import analyse
from physics_sim.scene import Scene
from physics_sim.simulation import Recorder, SceneError, Simulation


def run(sim: Simulation, seconds: float) -> None:
    sim.step(round(seconds / sim.model.opt.timestep))


def evaluate(text: str, seconds: float, dt: float = 0.001, **names) -> float:
    """Evaluate a formula every step for some seconds; return the last value."""
    ev = Evaluator(dt)
    for k, v in names.items():
        ev.add_variable(k, v)
    code = ev.compile(text, "test")
    value = 0.0
    for i in range(round(seconds / dt) + 1):
        ev.set_time(i * dt)
        value = ev.eval(code)
    return value


# ------------------------------------------------------------------ formulas


def test_memory_helpers():
    assert evaluate("integral(2)", 1.5) == pytest.approx(3.0, rel=1e-3)
    assert evaluate("derivative(3*t*t)", 2.0) == pytest.approx(12.0, rel=1e-3)
    assert evaluate("prev(t)", 1.0) == pytest.approx(0.999)
    assert evaluate("delay(t, 0.25)", 1.0) == pytest.approx(0.75, abs=2e-3)
    # a first-order filter reaches 1 - e^-1 of a step after one time constant
    assert evaluate("smooth(step(t, 0.001), 0.5)", 0.501) == pytest.approx(1 - math.exp(-1),
                                                                   abs=0.01)
    assert evaluate("latch(t > 0.2, t > 0.6)", 0.4) == 1.0
    assert evaluate("latch(t > 0.2, t > 0.6)", 0.8) == 0.0


def test_each_helper_call_keeps_its_own_memory():
    assert evaluate("integral(1) + integral(2)", 1.0) == pytest.approx(3.0, rel=1e-3)


def test_evaluating_twice_in_one_step_does_not_count_twice():
    ev = Evaluator()
    code = ev.compile("integral(1)", "x")
    for i in range(1001):
        ev.set_time(i * 0.001)
        ev.eval(code)
        value = ev.eval(code)
    assert value == pytest.approx(1.0, rel=1e-3)


def test_formula_mistakes_are_explained():
    ev = Evaluator()
    ev.add_variable("gain", 2.0)
    with pytest.raises(FormulaError, match="unknown name 'gian'"):
        ev.compile("gian * 2", "f")
    with pytest.raises(FormulaError, match="not a formula"):
        ev.compile("2 *", "f")
    with pytest.raises(FormulaError, match="only readings"):
        ev.compile("gain.real", "f")
    with pytest.raises(FormulaError, match="built-in"):
        ev.add_variable("sin")
    with pytest.raises(FormulaError, match="not a usable"):
        ev.add_variable("2fast")
    with pytest.raises(FormulaError, match="cannot work it out"):
        ev.eval(ev.compile("1 / (t - t)", "f"))


def test_names_with_spaces_become_underscores():
    assert ident("Hoist rope") == "Hoist_rope"
    assert ident("3rd arm") == "_3rd_arm"


def test_formulas_are_ordered_and_loops_are_caught():
    ev = Evaluator()
    for name in ("a", "b", "c"):
        ev.add_variable(name, formula=True)
    assert order_formulas(ev, {"c": "b + 1", "b": "a * 2", "a": "t"}) == ["a", "b", "c"]
    with pytest.raises(FormulaError, match="loop: a → b → a"):
        order_formulas(ev, {"a": "b + 1", "b": "a"})
    # prev() uses the value from the step before, which breaks the loop
    assert order_formulas(ev, {"a": "prev(b) + 1", "b": "a"}) == ["a", "b"]


# --------------------------------------------------------- in the simulation


def floating_box(**kw):
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    s.settings.gravity = [0.0, 0.0, 0.0]
    return s, s.add_body("box", position=[0, 0, 1], **kw)


def test_parameter_drives_a_load_and_can_change_while_running():
    s, b = floating_box(mass=2.0)
    s.add_variable("parameter", name="push", value=4.0)
    s.add_load("force", b.id, magnitude="push", direction=[1, 0, 0])
    sim = Simulation(s)
    run(sim, 1.0)
    vx = sim.ev.ns["Box1"].vx
    assert vx == pytest.approx(2.0, rel=0.01)  # a = 4 N / 2 kg for 1 s
    sim.set_parameter("push", 0.0)
    run(sim, 1.0)
    assert sim.ev.ns["Box1"].vx == pytest.approx(vx, rel=0.01)
    with pytest.raises(KeyError):
        sim.set_parameter("nope", 1.0)


def test_feedback_through_a_formula_variable_holds_a_position():
    s, b = floating_box(mass=1.0)
    s.add_variable("parameter", name="target", value=0.5)
    s.add_variable("formula", name="error", formula="target - Box1.x")
    s.add_load("force", b.id, magnitude="40*error - 12*Box1.vx", direction=[1, 0, 0])
    sim = Simulation(s)
    run(sim, 4.0)
    assert sim.body_pose(b.id)[0][0] == pytest.approx(0.5, abs=0.005)
    assert sim.variables()["error"] == pytest.approx(0.0, abs=0.005)


def pinned_bar(motor="angle", **kw):
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    bar = s.add_body("box", position=[0.5, 0, 1], size=[1.0, 0.1, 0.1], mass=1.0)
    pin = s.add_attachment("pin", body_a=None, point_a=[0, 0, 1], body_b=bar.id,
                           point_b=[-0.5, 0, 0], axis=[0, 0, 1], motor=motor, **kw)
    return s, bar, pin


def test_servo_turns_to_an_angle_given_by_a_formula():
    s, bar, pin = pinned_bar(motor_angle="30 + 60*step(t, 2)", motor_torque=50.0)
    sim = Simulation(s)
    run(sim, 1.9)
    assert sim.readouts()[pin.id].angle == pytest.approx(30.0, abs=0.5)
    run(sim, 2.0)
    r = sim.readouts()[pin.id]
    assert r.angle == pytest.approx(90.0, abs=0.5)
    assert r.target == pytest.approx(90.0)
    _, rot = sim.body_pose(bar.id)
    assert math.degrees(math.atan2(rot[1, 0], rot[0, 0])) == pytest.approx(90.0, abs=0.5)
    assert sim.ev.ns["Pin1"].angle == pytest.approx(90.0, abs=0.5)


def test_pin_angle_keeps_counting_past_a_full_turn():
    s, _, pin = pinned_bar(motor="speed", motor_speed=2 * math.pi, motor_torque=100.0,
                           motor_gain=50.0)
    sim = Simulation(s)
    run(sim, 1.5)
    assert sim.readouts()[pin.id].angle > 400


def test_servo_stalls_at_its_torque_limit():
    s, _, pin = pinned_bar(motor_angle=90.0, motor_torque=0.5)
    s.settings.gravity = [0.0, -9.81, 0.0]  # gravity pulls against the turn
    sim = Simulation(s)
    run(sim, 2.0)
    r = sim.readouts()[pin.id]
    assert r.stalled and abs(r.motor_torque) == pytest.approx(0.5)
    assert r.angle < 0  # it sags instead of reaching 90°


def test_rope_length_formula_is_a_winch():
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    b = s.add_body("box", position=[0, 0, 1], mass=2.0)
    rope = s.add_attachment("rope", body_a=None, point_a=[0, 0, 3], body_b=b.id,
                            point_b=[0, 0, 0.1], length="Rope1.L0 - 0.5*ramp(t, 0.5, 1.5)")
    sim = Simulation(s)
    run(sim, 0.4)
    assert sim.readouts()[rope.id].length == pytest.approx(1.9, abs=0.01)
    run(sim, 2.0)
    assert sim.readouts()[rope.id].length == pytest.approx(1.4, abs=0.01)
    assert sim.readouts()[rope.id].tension == pytest.approx(2 * 9.81, rel=0.03)


def test_rod_and_spring_lengths_follow_formulas():
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    s.settings.gravity = [0.0, 0.0, 0.0]
    b = s.add_body("box", position=[1, 0, 1])
    c = s.add_body("box", position=[-1, 0, 1])
    rod = s.add_attachment("rod", body_a=None, point_a=[0, 0, 1], body_b=b.id,
                           point_b=[0, 0, 0], length="1 + 0.5*smoothstep(t, 0, 1)")
    spring = s.add_attachment("spring", body_a=None, point_a=[0, 0, 1], body_b=c.id,
                              point_b=[0, 0, 0], stiffness=200.0, damping=20.0,
                              rest_length="2")
    sim = Simulation(s)
    run(sim, 3.0)
    assert sim.readouts()[rod.id].length == pytest.approx(1.5, abs=0.002)
    assert sim.readouts()[spring.id].length == pytest.approx(2.0, abs=0.01)


def test_bad_formulas_stop_the_scene_with_a_message():
    s, b = floating_box()
    s.add_load("force", b.id, magnitude="Box1.colour")
    with pytest.raises(SceneError, match="no reading 'colour'"):
        Simulation(s)
    s.loads[0].magnitude = "1"
    s.add_variable("formula", name="a", formula="b")
    s.add_variable("formula", name="b", formula="a")
    with pytest.raises(SceneError, match="loop"):
        Simulation(s)


def test_variables_are_recorded_and_saved(tmp_path):
    s, _, _pin = pinned_bar(motor_angle="target")
    s.add_variable("parameter", name="target", value=20.0, unit="°")
    sim = Simulation(s)
    rec = Recorder(sim.channel_names(), sim.channel_units())
    run(sim, 1.0)
    rec.add(sim.sample())
    assert rec.unit("target") == "°" and rec.column("target")[-1] == 20.0
    assert rec.column("Pin1 angle")[-1] == pytest.approx(20.0, abs=0.5)
    path = tmp_path / "scene.json"
    s.save(path)
    loaded = Scene.load(path)
    assert loaded.variables[0].name == "target" and loaded.variables[0].unit == "°"
    assert loaded.attachments[0].motor_angle == "target"


# ------------------------------------------------------------ conflict check


def test_free_pinned_and_welded_bodies():
    s, b = floating_box()
    assert analyse(s).bodies[b.id].free == 6
    pin = s.add_attachment("pin", body_a=None, point_a=[0, 0, 1], body_b=b.id,
                           point_b=[0, 0, 0], axis=[0, 0, 1])
    f = analyse(s).bodies[b.id]
    assert (f.free, f.slides, f.turns) == (1, 0, 1)
    assert f.held_by == ["Pin1"]
    assert analyse(s).drivable[pin.id] is None
    s.add_attachment("weld", body_a=None, point_a=[0, 0, 1], body_b=b.id, point_b=[0, 0, 0])
    free = analyse(s)
    assert free.bodies[b.id].free == 0
    assert "Weld1" in free.drivable[pin.id]


def test_a_servo_fighting_a_weld_is_refused():
    s, bar, pin = pinned_bar(motor_angle=30.0)
    s.add_attachment("weld", body_a=None, point_a=[1, 0, 1], body_b=bar.id, point_b=[0.5, 0, 0])
    with pytest.raises(SceneError, match="Pin1 motor cannot drive.*held by Weld1"):
        Simulation(s)
    pin.motor = "torque"  # a push never conflicts
    Simulation(s)


def test_ropes_and_springs_never_block_a_drive():
    s, bar, _pin = pinned_bar(motor_angle=30.0)
    s.add_attachment("rope", body_a=None, point_a=[1, 0, 2], body_b=bar.id, point_b=[0.5, 0, 0])
    s.add_attachment("spring", body_a=None, point_a=[1, 1, 1], body_b=bar.id,
                     point_b=[0.5, 0, 0])
    assert not analyse(s).conflicts
    Simulation(s)


def test_off_centre_rod_leaves_five_ways_to_move():
    s, b = floating_box()
    s.add_attachment("rod", body_a=None, point_a=[1, 0, 2], body_b=b.id, point_b=[0.1, 0, 0])
    assert analyse(s).bodies[b.id].free == 5


def test_second_motor_on_a_four_bar_is_refused():
    s = Scene.load("examples/four_bar.json")
    free = analyse(s)
    assert {f.free for f in free.bodies.values() if not f.fixed} == {1}
    rocker = next(a for a in s.attachments if a.name == "Rocker pivot")
    assert "driven by Drive motor" in free.drivable[rocker.id]
    rocker.motor = "angle"
    with pytest.raises(SceneError, match="Rocker pivot motor cannot drive"):
        Simulation(s)


def test_a_rod_length_drive_cannot_fight_a_weld():
    s, b = floating_box()
    rod = s.add_attachment("rod", body_a=None, point_a=[0, 0, 2], body_b=b.id,
                           point_b=[0, 0, 0], length="1 + 0.1*t")
    assert not analyse(s).conflicts
    s.add_attachment("weld", body_a=None, point_a=[0, 0, 1], body_b=b.id, point_b=[0, 0, 0])
    assert "Rod1 length cannot drive" in analyse(s).conflicts[rod.id]


def test_drive_rows_match_motion_the_simulation_allows():
    """A servo the check allows does reach its target on a pinned-and-roped bar."""
    s, bar, pin = pinned_bar(motor_angle=45.0, motor_torque=20.0)
    s.add_attachment("rope", body_a=None, point_a=[0.5, 0, 3], body_b=bar.id,
                     point_b=[0.5, 0, 0], length=2.5)  # slack enough to let it turn
    sim = Simulation(s)
    run(sim, 3.0)
    assert sim.readouts()[pin.id].angle == pytest.approx(45.0, abs=1.0)
    assert np.isfinite(sim.data.qpos).all()
