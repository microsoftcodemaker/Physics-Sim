"""Springs and dampers in pins and sliders against hand calculations."""

from __future__ import annotations

import math

import numpy as np
import pytest

from physics_sim.freedom import analyse
from physics_sim.scene import Scene
from physics_sim.simulation import Recorder, Simulation


def weightless():
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    s.settings.gravity = [0.0, 0.0, 0.0]
    return s


def trace(sim, reading, steps):
    out = []
    for _ in range(steps):
        sim.step(1)
        out.append(reading())
    return np.array(out)


def crossings(values, level):
    return np.where((values[:-1] < level) & (values[1:] >= level))[0]


def test_a_sprung_slider_oscillates_at_sqrt_k_over_m():
    s = weightless()
    b = s.add_body("box", position=[0, 0, 1], mass=2.0)
    sl = s.add_attachment("slider", body_a=None, point_a=[0, 0, 1], body_b=b.id, axis=[1, 0, 0],
                          joint_stiffness=200.0, joint_rest=0.1)
    sim = Simulation(s)
    x = trace(sim, lambda: sim.readouts()[sl.id].position, 3000)
    period = np.diff(crossings(x, 0.1)).mean() * sim.model.opt.timestep
    # stated tolerance: the slider's carriage adds 0.1 % mass, so 0.05 % on the period
    assert period == pytest.approx(2 * math.pi * math.sqrt(2.0 / 200.0), rel=2e-3)
    assert x.max() == pytest.approx(0.2, abs=1e-3)  # released at 0: swings to twice the rest


def test_a_torsion_spring_swings_at_sqrt_k_over_i():
    s = weightless()
    disc = s.add_body("cylinder", position=[0, 0, 1], mass=2.0)
    disc.size = [0.2, 0.05, 0.0]
    pin = s.add_attachment("pin", body_a=None, point_a=[0, 0, 1], body_b=disc.id,
                           axis=[0, 0, 1], joint_stiffness=0.5, joint_rest=30.0)
    sim = Simulation(s)
    a = trace(sim, lambda: sim.readouts()[pin.id].angle, 4000)
    inertia = 2.0 * 0.2**2 / 2
    period = np.diff(crossings(a, 30.0)).mean() * sim.model.opt.timestep
    assert period == pytest.approx(2 * math.pi * math.sqrt(inertia / 0.5), rel=2e-3)
    assert a.max() == pytest.approx(60.0, abs=0.2)


def test_damping_decays_by_the_log_decrement():
    s = weightless()
    b = s.add_body("box", position=[0, 0, 1], mass=1.0)
    k, c = 100.0, 2.0
    sl = s.add_attachment("slider", body_a=None, point_a=[0, 0, 1], body_b=b.id, axis=[1, 0, 0],
                          joint_stiffness=k, joint_rest=0.05, joint_damping=c)
    sim = Simulation(s)
    x = trace(sim, lambda: sim.readouts()[sl.id].position, 2500) - 0.05
    peaks = [x[i] for i in range(1, len(x) - 1) if x[i] > x[i - 1] and x[i] >= x[i + 1]
             and x[i] > 0]
    zeta = c / (2 * math.sqrt(k * 1.0))
    expected = math.exp(-2 * math.pi * zeta / math.sqrt(1 - zeta**2))
    assert peaks[1] / peaks[0] == pytest.approx(expected, rel=0.01)


def test_a_vertical_slider_sags_by_mg_over_k_and_follows_a_formula_rest():
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    b = s.add_body("box", position=[0, 0, 1], mass=3.0)
    sl = s.add_attachment("slider", body_a=None, point_a=[0, 0, 1], body_b=b.id, axis=[0, 0, 1],
                          joint_stiffness=500.0, joint_damping=60.0,
                          joint_rest="0.2*step(t, 2)")
    sim = Simulation(s)
    sim.step(1900)
    assert sim.readouts()[sl.id].position == pytest.approx(-3.0 * 9.81 / 500.0, rel=2e-3)
    assert sim.ev.ns["Slider1"].spring == pytest.approx(3.0 * 9.81, rel=2e-3)
    sim.step(2000)
    assert sim.readouts()[sl.id].position == pytest.approx(0.2 - 3.0 * 9.81 / 500.0, rel=2e-3)


def test_springs_only_push_so_the_conflict_check_leaves_them_out(tmp_path):
    s = weightless()
    b = s.add_body("box", position=[0, 0, 1], mass=1.0)
    pin = s.add_attachment("pin", body_a=None, point_a=[0, 0, 1], body_b=b.id, axis=[0, 0, 1],
                           joint_stiffness=5.0, joint_damping=0.1, motor="speed",
                           motor_speed=1.0)
    free = analyse(s)
    assert not free.conflicts and free.drivable[pin.id] is None
    pin.motor = "none"
    assert analyse(s).bodies[b.id].free == 1
    sim = Simulation(s)
    rec = Recorder(sim.channel_names(), sim.channel_units())
    sim.step(10)
    rec.add(sim.sample())
    assert rec.unit("Pin1 spring") == "N·m"
    path = tmp_path / "springs.json"
    s.save(path)
    loaded = Scene.load(path).attachments[0]
    assert (loaded.joint_stiffness, loaded.joint_damping) == (5.0, 0.1) and loaded.sprung()
