"""Recorded channels: every one has an owner and a section for the Plots panel's
drop-downs, and bodies record their rotation angles as well as their spin."""

from __future__ import annotations

import math

import pytest

from physics_sim.scene import Scene
from physics_sim.simulation import Simulation


def _scene() -> tuple[Scene, object, object]:
    scene = Scene()
    scene.settings.gravity = [0.0, 0.0, 0.0]
    scene.settings.ground = False
    box = scene.add_body("box", position=[0.0, 0.0, 1.0])
    box.rotation = [10.0, 20.0, 30.0]
    pin = scene.add_attachment("pin", body_a=None, point_a=[0.5, 0.0, 1.0], body_b=box.id,
                               point_b=[0.5, 0.0, 0.0], axis=[0, 0, 1])
    scene.add_variable(name="k", value=2.0)
    return scene, box, pin


def test_every_channel_has_an_owner_and_section():
    scene, box, pin = _scene()
    sim = Simulation(scene)
    names, groups = sim.channel_names(), sim.channel_groups()
    assert len(groups) == len(names) == len(sim.sample())
    by_name = dict(zip(names, groups, strict=True))
    assert by_name["t"] == ("", "")
    assert by_name[f"{box.name} x"] == (box.name, "Position")
    assert by_name[f"{box.name} rz"] == (box.name, "Rotation")
    assert by_name[f"{box.name} speed"] == (box.name, "Velocity")
    assert by_name[f"{box.name} wz"] == (box.name, "Angular velocity")
    assert by_name[f"{box.name} drag"] == (box.name, "Forces")
    assert by_name[f"{pin.name} |F|"] == (pin.name, "Forces")
    assert by_name[f"{pin.name} angle"] == (pin.name, "Motion")
    assert by_name["k"] == ("Variables", "")
    # the section order a body's drop-down shows
    sections = [s for n, (o, s) in zip(names, groups, strict=True) if o == box.name]
    assert list(dict.fromkeys(sections)) == ["Position", "Rotation", "Velocity",
                                             "Angular velocity", "Forces"]


def test_rotation_channels_are_the_bodys_angles():
    """A box placed at (10, 20, 30)° reads those angles back; spun about z at 1 rad/s
    for 0.5 s with nothing else acting, rz grows by 0.5 rad = 28.648°."""
    scene = Scene()
    scene.settings.gravity = [0.0, 0.0, 0.0]
    scene.settings.ground = False
    box = scene.add_body("box", position=[0.0, 0.0, 1.0])
    box.rotation = [10.0, 20.0, 30.0]
    sim = Simulation(scene)
    names, row = sim.channel_names(), sim.sample()
    angles = [row[names.index(f"{box.name} r{a}")] for a in "xyz"]
    # within 1e-6°: MuJoCo stores the pose as a quaternion it normalises
    assert angles == pytest.approx([10.0, 20.0, 30.0], abs=1e-6)

    flat = Scene()
    flat.settings.gravity = [0.0, 0.0, 0.0]
    flat.settings.ground = False
    spun = flat.add_body("box", position=[0.0, 0.0, 1.0])
    sim = Simulation(flat)
    sim.data.qvel[5] = 1.0  # the free joint's angular velocity about z
    while sim.time < 0.5 - 1e-12:
        sim.step(1)
    names, row = sim.channel_names(), sim.sample()
    expected = math.degrees(1.0 * sim.time)
    assert row[names.index(f"{spun.name} rz")] == pytest.approx(expected, rel=1e-6)
    assert row[names.index(f"{spun.name} rz")] == pytest.approx(
        sim._body_reading(spun.id, "rz"), abs=1e-12)
