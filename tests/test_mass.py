"""Masses that follow formulas (variables, time, readings), checked against hand
calculations."""

from __future__ import annotations

import json
import math

import pytest

from physics_sim.expressions import READINGS
from physics_sim.scene import Action, Scene
from physics_sim.simulation import SceneError, ScenePreview, Simulation


def run(sim: Simulation, seconds: float) -> None:
    sim.step(round(seconds / sim.model.opt.timestep))


def empty_space() -> Scene:
    s = Scene()
    s.settings.ground = False
    s.settings.gravity = [0.0, 0.0, 0.0]
    s.settings.air_density = 0.0
    return s


def test_a_body_gaining_mass_under_a_steady_push():
    """m = m0 + k t pushed by F, the mass joining at the body's speed: m dv/dt = F, so
    v(t) = (F/k) ln(1 + k t / m0). F = 10 N, m0 = 2 kg, k = 1 kg/s: v(2 s) = 10 ln 2."""
    s = empty_space()
    s.add_variable(name="m0", value=2.0)
    b = s.add_body("box", position=[0, 0, 1])
    b.mass_formula = "m0 + 1*t"
    s.add_load("force", b.id, magnitude="10", direction=[1, 0, 0])
    sim = Simulation(s)
    assert sim.model.body_mass[sim._body_index[b.id]] == pytest.approx(2.0)  # built at t = 0
    run(sim, 2.0)
    v = sim._velocity(b.id)[3]
    assert v == pytest.approx(10 * math.log(2), rel=2e-3)  # 6.93 m/s (fixed 2 kg: 10 m/s)
    x = sim.body_pose(b.id)[0][0]
    # x(t) = (F/k)[(m0/k + t) ln(1 + k t/m0) - t] = 10 (4 ln 2 - 2) = 7.726 m
    assert x == pytest.approx(10 * (4 * math.log(2) - 2), rel=3e-3)
    assert sim.mass(b.id) == pytest.approx(4.0, abs=2e-3)
    assert sim.ev.ns["Box1"].mass == pytest.approx(4.0, abs=2e-3)


def test_a_rule_changes_the_load_on_a_spring_through_a_parameter():
    """Hanging on a spring, k = 500 N/m: it sags m g / k. The mass is a parameter a rule
    doubles at t = 1.5 s: the sag goes from 4 × 9.81 / 500 = 78.5 mm to 157 mm."""
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    m_load = s.add_variable(name="m_load", value=4.0)
    b = s.add_body("box", position=[0, 0, 1])
    b.mass_formula = "m_load"
    spring = s.add_attachment("spring", body_a=None, point_a=[0, 0, 2], body_b=b.id,
                              point_b=[0, 0, 0], stiffness=500.0, damping=120.0,
                              rest_length=1.0)
    s.add_rule(condition="t > 1.5", actions=[Action("set", m_load.id, "8")])
    sim = Simulation(s)
    g = 9.81
    run(sim, 1.4)
    assert sim.readouts()[spring.id].tension == pytest.approx(4 * g, rel=2e-3)
    assert 1 - sim.body_pose(b.id)[0][2] == pytest.approx(4 * g / 500, rel=3e-3)
    run(sim, 2.0)
    assert sim.mass(b.id) == 8.0
    assert sim.readouts()[spring.id].tension == pytest.approx(8 * g, rel=2e-3)
    assert 1 - sim.body_pose(b.id)[0][2] == pytest.approx(8 * g / 500, rel=3e-3)


def test_the_inertia_changes_with_the_mass():
    """A 0.1 m sphere turned by 0.02 N·m: I = 2/5 m r² is 0.004 kg·m² at 1 kg, so
    ω(0.5 s) = 2.5 rad/s; then 5 kg (I = 0.02) adds 0.5 rad/s by t = 1 s."""
    s = empty_space()
    b = s.add_body("sphere", position=[0, 0, 1])
    b.size = [0.1, 0.0, 0.0]
    b.mass_formula = "1 + 4*(t >= 0.5)"
    s.add_load("torque", b.id, magnitude="0.02", direction=[0, 0, 1])
    sim = Simulation(s)
    run(sim, 0.5)
    assert sim._velocity(b.id)[2] == pytest.approx(2.5, rel=3e-3)
    run(sim, 0.5)
    assert sim._velocity(b.id)[2] == pytest.approx(3.0, rel=3e-3)
    i = sim._body_index[b.id]
    assert sim.model.body_inertia[i] == pytest.approx([0.02] * 3, rel=1e-6)


def test_a_heavier_body_keeps_its_joints_as_stiff():
    """MuJoCo scales its constraints by the masses it was built with; a body that grows
    tenfold has them worked out again, so a pinned pendulum stays on its pin."""
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    bar = s.add_body("box", position=[0.5, 0, 1], size=[1.0, 0.05, 0.05])
    bar.mass_formula = "1 + 9*min(t, 1)"
    pin = s.add_attachment("pin", body_a=None, point_a=[0, 0, 1], body_b=bar.id,
                           point_b=[-0.5, 0, 0], axis=[0, 1, 0])
    sim = Simulation(s)
    i = sim._body_index[bar.id]
    w0 = float(sim.model.body_invweight0[i, 0])
    run(sim, 1.5)
    assert sim.model.body_invweight0[i, 0] == pytest.approx(w0 / 10, rel=0.05)
    end = sim.body_pose(bar.id)[0] + sim.body_pose(bar.id)[1] @ [-0.5, 0, 0]
    assert end == pytest.approx([0, 0, 1], abs=2e-3)  # still on the pin
    assert sim.readouts()[pin.id].force is not None


def test_mass_is_a_reading_plotted_and_saved():
    s = empty_space()
    s.add_body("box", position=[0, 0, 1], mass=3.0)
    c = s.add_body("box", position=[1, 0, 1])
    c.mass_formula = "2*Box1.mass"  # another body's mass
    s.add_variable("formula", name="total", formula="Box1.mass + Box2.mass")
    assert READINGS["body"]["mass"] == "kg"
    sim = Simulation(s)
    run(sim, 0.1)
    assert sim.mass(c.id) == 6.0 and sim.variables()["total"] == 9.0
    names = sim.channel_names()
    assert "Box2 mass" in names and "Box1 mass" not in names  # only those that change
    assert sim.sample()[names.index("Box2 mass")] == 6.0
    assert len(sim.sample()) == len(names)
    # saved and loaded back; a file from before has fixed masses
    loaded = Scene.from_dict(json.loads(json.dumps(s.to_dict())))
    assert loaded.bodies[1].mass_formula == "2*Box1.mass"
    old = s.to_dict()
    for d in old["bodies"]:
        del d["mass_formula"]
    assert Scene.from_dict(old).bodies[1].mass_formula == ""


def test_the_editor_preview_knows_each_mass():
    s = empty_space()
    s.add_variable(name="m_load", value=4.0)
    b = s.add_body("box", mass=2.5)
    assert ScenePreview(s).value("Box1.mass * 2", "check") == 5.0
    b.mass_formula = "m_load + 1"
    sim = Simulation(s)  # built with the formula's start value
    assert sim.model.body_mass[sim._body_index[b.id]] == pytest.approx(5.0)
    assert sim.scene.bodies[0].mass == 5.0 and b.mass == 2.5  # the editor's scene is kept


def test_a_mass_that_reaches_zero_stops_the_run():
    s = empty_space()
    b = s.add_body("box")
    b.mass_formula = "2.0005 - t"  # 0.5 g at t = 2 s, then below 0
    sim = Simulation(s)
    run(sim, 1.5)
    with pytest.raises(SceneError, match="Box1 mass: it has to stay above 0 kg"):
        run(sim, 1.0)
    b.mass_formula = "2 + nope"
    with pytest.raises(SceneError, match="unknown name 'nope'"):
        Simulation(s)


def test_a_fixed_body_ignores_its_mass_formula_and_grouping_asks_for_a_fixed_mass():
    s = empty_space()
    a = s.add_body("box", fixed=True)
    a.mass_formula = "nope"  # never worked out: a fixed body's mass plays no part
    b = s.add_body("box", position=[1, 0, 0.1])
    c = s.add_body("box", position=[2, 0, 0.1])
    Simulation(s)
    b.mass_formula = "3"
    group, why = s.group([b.id, c.id])
    assert group is None and "fixed mass" in why
    b.mass_formula = ""
    assert s.group([b.id, c.id])[0] is not None
