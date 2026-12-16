"""Bodies driven along a path: shake tables, moving bases, turntables."""

from __future__ import annotations

import math

import numpy as np
import pytest

from physics_sim.freedom import analyse
from physics_sim.scene import Scene
from physics_sim.simulation import Recorder, SceneError, Simulation


def run(sim: Simulation, seconds: float) -> None:
    sim.step(round(seconds / sim.model.opt.timestep))


def shake_table(amplitude=0.05, freq=2.0, top_mass=1.0):
    s = Scene()
    s.settings.air_density = 0.0
    plate = s.add_body("box", position=[0, 0, 0.05], size=[1.0, 1.0, 0.1], mass=20.0)
    plate.name = "Plate"
    plate.driven = True
    plate.path = [f"{amplitude}*sin(2*pi*{freq}*t)", 0.0, 0.0]
    box = s.add_body("box", position=[0, 0, 0.2], mass=top_mass)
    return s, plate, box


def test_a_driven_body_follows_its_path_and_reports_the_force_it_takes():
    s, plate, _ = shake_table()
    sim = Simulation(s)
    errors, forces = [], []
    for _ in range(200):
        sim.step(10)
        x = sim.body_pose(plate.id)[0][0]
        errors.append(x - 0.05 * math.sin(4 * math.pi * sim.time))
        forces.append(sim.drive_force(plate.id)[0])
    forces = np.array(forces)
    assert np.max(np.abs(errors)) < 0.0002
    # peak sideways force = (plate + box) × amplitude × ω²; vertically it holds their weight
    assert np.max(np.abs(forces[:, 0])) == pytest.approx(21 * 0.05 * (4 * math.pi) ** 2, rel=0.03)
    assert np.mean(forces[:, 2]) == pytest.approx(21 * 9.81, rel=0.01)
    assert sim.ev.ns["Plate"].drive_F > 0


def test_friction_carries_a_box_on_a_gentle_shake_table():
    s, plate, box = shake_table(amplitude=0.02, freq=1.0)  # 0.8 m/s² peak, well under μg
    plate.path[0] = "0.02*smoothstep(t, 0, 0.5)*sin(2*pi*t)"  # from rest, like the box
    sim = Simulation(s)
    run(sim, 2.25)
    plate_x = sim.body_pose(plate.id)[0][0]
    assert plate_x == pytest.approx(0.02, abs=1e-3)
    assert sim.body_pose(box.id)[0][0] == pytest.approx(plate_x, abs=1e-3)


def test_a_path_that_starts_moving_starts_without_a_jolt():
    s, plate, _ = shake_table()
    sim = Simulation(s)
    peak = 0.0
    for _ in range(50):
        sim.step(1)
        peak = max(peak, abs(sim.drive_force(plate.id)[0][0]))
    # a body starting at rest would need ~v/dt: thousands of newtons
    assert peak < 200


def test_turn_path_turns_the_body():
    s = Scene()
    s.settings.ground = False
    b = s.add_body("box", position=[0, 0, 1], size=[1.0, 0.1, 0.1])
    b.driven = True
    b.path_turn = [0.0, 0.0, "90*smoothstep(t, 0, 1)"]
    sim = Simulation(s)
    run(sim, 1.5)
    _, rot = sim.body_pose(b.id)
    assert math.degrees(math.atan2(rot[1, 0], rot[0, 0])) == pytest.approx(90.0, abs=0.2)
    assert sim.body_pose(b.id)[0] == pytest.approx([0, 0, 1], abs=1e-3)


def test_position_only_paths_leave_the_body_free_to_turn():
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    b = s.add_body("box", position=[0, 0, 1])
    b.driven, b.drive_rotation = True, False
    b.path = ["0.5*t", 0.0, 0.0]
    s.add_load("torque", b.id, magnitude="0.1", direction=[0, 0, 1])
    sim = Simulation(s)
    run(sim, 1.0)
    assert sim.body_pose(b.id)[0][0] == pytest.approx(0.5, abs=2e-3)
    assert sim.ev.ns["Box1"].wz > 1.0  # the torque spins it


def test_driven_bodies_are_recorded():
    s, _, _ = shake_table()
    sim = Simulation(s)
    rec = Recorder(sim.channel_names(), sim.channel_units())
    run(sim, 0.3)
    rec.add(sim.sample())
    assert rec.unit("Plate drive |F|") == "N" and rec.column("Plate drive |F|")[-1] > 0


def test_paths_that_fight_attachments_are_refused():
    s = Scene()
    s.settings.ground = False
    base = s.add_body("box", position=[0, 0, 1])
    base.driven = True
    base.path = ["0.1*sin(t)", 0.0, 0.0]
    arm = s.add_body("box", position=[0.5, 0, 1])
    s.add_attachment("pin", body_a=base.id, point_a=[0.1, 0, 0], body_b=arm.id,
                     axis=[0, 0, 1], motor="angle", motor_angle=30.0)
    free = analyse(s)
    assert not free.conflicts  # a servo on a moving base is fine
    assert free.bodies[base.id].left == 0 and free.bodies[arm.id].left == 0
    Simulation(s)

    weld = s.add_attachment("weld", body_a=None, point_a=[0, 0, 1], body_b=base.id)
    with pytest.raises(SceneError, match="Box1's path cannot move it.*held by Weld1"):
        Simulation(s)
    s.remove(weld.id)
    # only the position is driven, and a pin at the centre already holds the position
    base.drive_rotation = False
    s.add_attachment("pin", body_a=None, point_a=[0, 0, 1], body_b=base.id, axis=[0, 0, 1])
    with pytest.raises(SceneError, match="held by Pin2"):
        Simulation(s)


def test_a_driven_body_does_not_fight_the_ground():
    s = Scene()
    s.settings.air_density = 0.0
    b = s.add_body("box", position=[0, 0, 0.05], size=[1, 1, 0.1], mass=10.0)
    b.driven = True
    b.path = ["0.2*t", 0.0, 0.0]
    sim = Simulation(s)
    run(sim, 0.5)
    force, _ = sim.drive_force(b.id)
    assert abs(force[0]) < 1.0  # constant speed: no sideways force, no ground friction
    assert force[2] == pytest.approx(10 * 9.81, rel=0.01)


def test_paths_save_and_load(tmp_path):
    s, plate, _ = shake_table()
    plate.path_turn = [0.0, 0.0, "10*t"]
    path = tmp_path / "shake.json"
    s.save(path)
    loaded = Scene.load(path).body(plate.id)
    assert loaded.driven and loaded.path[0] == plate.path[0] and loaded.path_turn[2] == "10*t"
