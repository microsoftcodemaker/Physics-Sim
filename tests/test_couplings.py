"""Couplings (gears, belts, rack and pinion) against hand calculations."""

from __future__ import annotations

import math

import pytest

from physics_sim.freedom import analyse
from physics_sim.scene import Action, Scene
from physics_sim.simulation import Recorder, SceneError, Simulation


def run(sim: Simulation, seconds: float) -> None:
    sim.step(round(seconds / sim.model.opt.timestep))


def gear_pair(r1=0.05, r2=0.1, motor=True):
    """Two discs on vertical pins to the ground, no gravity: a driver and a driven gear."""
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    s.settings.gravity = [0.0, 0.0, 0.0]
    g1 = s.add_body("cylinder", position=[0, 0, 1], mass=1.0)
    g1.size = [r1, 0.02, 0.0]
    g2 = s.add_body("cylinder", position=[r1 + r2, 0, 1], mass=4.0)
    g2.size = [r2, 0.02, 0.0]
    # a light driver (1.25 g·m²) needs a gentle gain: gain·dt/inertia must stay below 2
    kw = ({"motor": "speed", "motor_speed": 2.0, "motor_torque": 50.0, "motor_gain": 0.5}
          if motor else {})
    p1 = s.add_attachment("pin", body_a=None, point_a=[0, 0, 1], body_b=g1.id, axis=[0, 0, 1],
                          **kw)
    p2 = s.add_attachment("pin", body_a=None, point_a=[r1 + r2, 0, 1], body_b=g2.id,
                          axis=[0, 0, 1])
    cp = s.add_coupling(p1.id, p2.id, ratio=-r1 / r2)
    return s, p1, p2, cp


def test_a_gear_pair_turns_at_minus_the_ratio():
    s, p1, p2, _ = gear_pair()
    sim = Simulation(s)
    run(sim, 2.0)
    r = sim.readouts()
    assert r[p1.id].angle == pytest.approx(math.degrees(2.0 * 2.0), rel=0.01)
    assert r[p2.id].angle / r[p1.id].angle == pytest.approx(-0.5, rel=1e-4)
    assert sim.ev.ns["Pin2"].speed == pytest.approx(-1.0, rel=1e-3)


def test_a_belt_turns_the_same_way():
    s, p1, p2, cp = gear_pair()
    cp.style, cp.ratio = "belt", 0.25
    sim = Simulation(s)
    run(sim, 1.0)
    r = sim.readouts()
    assert r[p2.id].angle / r[p1.id].angle == pytest.approx(0.25, rel=1e-4)


def test_the_gears_carry_the_torque_that_spins_the_driven_one_up():
    """A torque on the driver accelerates both: τ = (I1 + r² I2) α1; the coupling gives
    the driven gear what turns it, I2·α2 with α2 = -r α1."""
    s, p1, _, cp = gear_pair(motor=False)
    p1.motor, p1.motor_torque = "torque", 0.3
    sim = Simulation(s)
    run(sim, 0.5)
    i1 = 1.0 * 0.05**2 / 2
    i2 = 4.0 * 0.1**2 / 2
    alpha1 = 0.3 / (i1 + 0.25 * i2)
    assert sim.ev.ns["Pin1"].speed == pytest.approx(alpha1 * 0.5, rel=5e-3)
    load_a, load_b = sim.coupling_loads(cp.id)
    assert load_b == pytest.approx(i2 * (-0.5 * alpha1), rel=5e-3)  # turns gear B backwards
    assert load_a == pytest.approx(-cp.ratio * load_b, rel=1e-9)
    assert sim.ev.ns["Gear1"].load_b == pytest.approx(load_b)


def test_rack_and_pinion_moves_r_per_radian():
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    s.settings.gravity = [0.0, 0.0, 0.0]
    pinion = s.add_body("cylinder", position=[0, 0, 1], mass=0.5)
    pinion.size = [0.04, 0.02, 0.0]
    rack = s.add_body("box", position=[0, -0.05, 1], size=[0.6, 0.02, 0.02], mass=1.0)
    p = s.add_attachment("pin", body_a=None, point_a=[0, 0, 1], body_b=pinion.id,
                         axis=[0, 0, 1], motor="speed", motor_speed=1.5, motor_torque=20.0,
                         motor_gain=0.2)
    sl = s.add_attachment("slider", body_a=None, point_a=[0, -0.05, 1], body_b=rack.id,
                          axis=[1, 0, 0])
    cp = s.add_coupling(p.id, sl.id)
    assert cp.style == "rack" and cp.ratio == 0.05
    cp.ratio = 0.04
    sim = Simulation(s)
    run(sim, 1.0)
    turn = math.radians(sim.readouts()[p.id].angle)
    # read through the bodies, within the carriage tolerance (0.1 %)
    assert sim.readouts()[sl.id].position == pytest.approx(0.04 * turn, rel=1e-3)
    rec = Recorder(sim.channel_names(), sim.channel_units())
    rec.add(sim.sample())
    assert rec.unit("Rack1 load on A") == "N·m" and rec.unit("Rack1 load on B") == "N"


def test_conflict_check_for_couplings():
    s, p1, p2, cp = gear_pair()
    free = analyse(s)
    assert not free.conflicts
    assert free.drivable[p2.id] == "This turn is already driven by Pin1 motor."
    p2.motor, p2.motor_speed = "speed", 1.0
    with pytest.raises(SceneError, match="Gear1 cannot couple Pin1 and Pin2: that motion is "
                                         "already driven by Pin1 motor, Pin2 motor"):
        Simulation(s)
    p2.motor = "torque"  # a push never conflicts
    Simulation(s)
    # a second pin on the same axis of the same gear: coupling the two would lock it
    p2.motor = "none"
    p3 = s.add_attachment("pin", body_a=None, point_a=[0, 0, 1], body_b=s.bodies[0].id,
                          axis=[0, 0, 1])
    cp.joint_b = p3.id
    p1.motor = "none"
    with pytest.raises(SceneError, match="Gear1 would lock the mechanism"):
        Simulation(s)


def test_couplings_go_with_their_joints_break_by_rule_and_save(tmp_path):
    s, p1, p2, cp = gear_pair(motor=False)
    p1.motor, p1.motor_torque = "torque", 0.3
    s.add_rule(name="Strip", condition="t > 0.5", actions=[Action("break", cp.id)])
    sim = Simulation(s)
    run(sim, 0.6)
    assert sim.ev.ns["Gear1"].broken == 1.0
    w1, w2 = sim.ev.ns["Pin1"].speed, sim.ev.ns["Pin2"].speed
    run(sim, 0.2)
    # stripped: the driven gear coasts on, the driver speeds up alone at τ / I1
    assert sim.ev.ns["Pin2"].speed == pytest.approx(w2, rel=1e-3)
    i1 = 1.0 * 0.05**2 / 2
    assert sim.ev.ns["Pin1"].speed - w1 == pytest.approx(0.3 / i1 * 0.2, rel=5e-3)
    path = tmp_path / "gears.json"
    s.save(path)
    loaded = Scene.load(path)
    assert loaded.couplings[0].ratio == -0.5 and loaded.couplings[0].joint_a == p1.id
    loaded.remove(p2.id)
    assert loaded.couplings == []
    assert loaded.rules[0].actions == []  # its break action went with it
