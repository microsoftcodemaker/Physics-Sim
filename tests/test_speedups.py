"""The faster code paths give the same numbers as the plain formulas they replace."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from physics_sim.scene import DragModel, Scene, cross3, shape_drag
from physics_sim.simulation import Recorder, Simulation


def test_drag_model_matches_shape_drag_in_every_direction():
    rng = np.random.default_rng(7)
    s = Scene()
    bodies = [s.add_body("box", size=[0.1, 0.3, 0.7]), s.add_body("cylinder"),
              s.add_body("sphere"), s.add_body("cylinder")]
    bodies[1].size = [0.05, 0.9, 0.0]  # a long rod
    bodies[3].size = [0.4, 0.05, 0.0]  # a disc
    for b in bodies:
        model = DragModel(b)
        for u in rng.normal(size=(500, 3)):
            assert model(u) == pytest.approx(shape_drag(b.shape, b.size, u), rel=1e-12)


def test_batched_drag_matches_each_body_at_the_same_instant():
    s = Scene.load("examples/four_bar.json")
    s.add_body("cylinder", position=[0, 1, 1.5])
    s.add_body("sphere", position=[1, 1, 2])
    fixed = s.add_body("box", position=[2, 1, 2])
    fixed.auto_drag, fixed.drag_coefficient = False, 1.3
    sim = Simulation(s)
    sim.step(700)
    dt = sim.model.opt.timestep
    sim._apply_drag(dt)
    for b in sim._moving:
        vel = sim._velocity(b.id)[3:]
        rot = sim.data.xmat[sim._body_index[b.id]].reshape(3, 3)
        cd, area = sim._drag_models[b.id](rot.T @ vel)
        speed = float(np.linalg.norm(vel))
        force = min(0.5 * s.settings.air_density * cd * area * speed**2, b.mass * speed / dt)
        assert sim.air_drag(b.id) == pytest.approx((force, cd, area), rel=1e-12)


def test_drag_follows_the_body_as_it_turns():
    """Drag uses the body's rotation as simulated, not as placed in the editor: a plate
    placed flat but turned edge-on to its motion shows its edge's area."""
    s = Scene()
    s.settings.ground = False
    s.settings.gravity = [0.0, 0.0, 0.0]
    plate = s.add_body("box", position=[0, 0, 1], size=[1.0, 1.0, 0.01], mass=1.0)
    sim = Simulation(s)
    i = sim._body_index[plate.id]
    # turn it 90° about x in the simulation only, and move it along z
    sim.data.qpos[3:7] = [math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0]
    sim.data.qvel[:6] = [0, 0, -2.0, 0, 0, 0]
    mujoco.mj_forward(sim.model, sim.data)
    sim._apply_drag(sim.model.opt.timestep)
    assert sim.data.xmat[i].reshape(3, 3)[:, 2] == pytest.approx([0, -1, 0], abs=1e-9)
    assert sim.air_drag(plate.id)[2] == pytest.approx(1.0 * 0.01, rel=1e-9)  # edge-on


def test_quaternion_pin_angles_match_the_matrix_formula():
    sim = Simulation(Scene.load("examples/four_bar.json"))
    for _ in range(300):
        sim.step(7)
        for c in sim._constraints:
            if c.attachment.kind != "pin":
                continue
            sim._update_pin_angle(c)
            q0, axis2 = sim._pin_start[c.attachment.id]
            delta = sim._relative_rotation(c) @ q0.T
            sin = 0.5 * float(np.dot([delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0],
                                      delta[1, 0] - delta[0, 1]], axis2))
            old = math.atan2(sin, 0.5 * (float(np.trace(delta)) - 1.0))
            diff = (sim._pin_angles[c.attachment.id] - old + math.pi) % (2 * math.pi) - math.pi
            assert abs(diff) < 1e-12


def test_recorder_array_is_the_rows():
    rec = Recorder(["t", "x"])
    for k in range(1000):  # past several doublings
        rec.add([k * 0.01, math.sin(k)])
    assert rec.array().shape == (1000, 2)
    assert np.array_equal(rec.array(), np.asarray(rec.rows))
    assert rec.column("x")[3] == math.sin(3)


def test_cross3_is_the_cross_product():
    rng = np.random.default_rng(3)
    for a, b in rng.normal(size=(100, 2, 3)):
        assert cross3(a, b) == pytest.approx(np.cross(a, b), abs=1e-15)
