"""Named snap points on bodies, exact anchors and Snap together."""

from __future__ import annotations

import math

import numpy as np
import pytest

from physics_sim.scene import Scene, snap_name, snap_point, snap_points


def names(b):
    return {n: p for n, p in snap_points(b)}


def test_box_snap_points():
    s = Scene()
    b = s.add_body("box", size=[0.4, 0.2, 0.6])
    pts = names(b)
    assert len(pts) == 27  # centre, 6 faces, 12 edges, 8 corners
    assert list(pts["Centre"]) == [0, 0, 0]
    assert list(pts["Top face centre"]) == [0, 0, 0.3]
    assert list(pts["Bottom face centre"]) == [0, 0, -0.3]
    assert list(pts["Right face centre"]) == [0.2, 0, 0]
    assert list(pts["Front face centre"]) == [0, -0.1, 0]
    assert list(pts["Top front edge middle"]) == [0, -0.1, 0.3]
    assert list(pts["Bottom back left corner"]) == [-0.2, 0.1, -0.3]


def test_cylinder_and_sphere_snap_points():
    s = Scene()
    c = s.add_body("cylinder", size=[0.1, 0.4, 0])
    pts = names(c)
    assert len(pts) == 27  # centre, 2 end centres, 8 on each rim and 8 round the middle
    assert list(pts["Top end centre"]) == [0, 0, 0.2]
    assert pts["Top rim 90°"] == pytest.approx([0, 0.1, 0.2])
    assert pts["Side middle 135°"] == pytest.approx([-0.1 / math.sqrt(2), 0.1 / math.sqrt(2), 0])
    sp = s.add_body("sphere", size=[0.25, 0, 0])
    pts = names(sp)
    assert len(pts) == 7
    assert list(pts["Top pole"]) == [0, 0, 0.25] and list(pts["Front pole"]) == [0, -0.25, 0]


def test_snap_points_follow_rotation_and_scale():
    s = Scene()
    b = s.add_body("box", position=[1.0, 2.0, 0.5], size=[0.4, 0.2, 0.6])
    b.rotation = [30.0, 0.0, 90.0]
    b.size = [0.8, 0.2, 1.2]  # scaled
    top = snap_point(b, "Top face centre")
    assert list(top) == [0, 0, 0.6]
    world = b.to_world(top)
    assert world == pytest.approx(np.array(b.position) + b.matrix() @ [0, 0, 0.6])
    assert snap_name(b, b.to_local(world), tol=1e-9) == "Top face centre"


def test_names_and_custom():
    s = Scene()
    b = s.add_body("box", size=[0.2, 0.2, 0.2])
    assert snap_name(b, [0, 0, 0.1]) == "Top face centre"
    assert snap_name(b, [0.01, 0, 0.1]) == "custom"
    assert snap_name(None, [0, 0, 0]) == "custom"
    assert snap_point(b, "Nowhere") is None


def test_snap_together_meets_exactly_and_keeps_rotation():
    s = Scene()
    a = s.add_body("box", position=[0, 0, 1], size=[0.2, 0.2, 0.2])
    b = s.add_body("box", position=[0.7, -0.3, 1.4], size=[0.5, 0.1, 0.1])
    b.rotation = [10.0, 20.0, 30.0]
    pin = s.add_attachment("pin", body_a=a.id, point_a=list(snap_point(a, "Right face centre")),
                           body_b=b.id, point_b=list(snap_point(b, "Left face centre")))
    rotation = list(b.rotation)
    assert s.snap_together(pin.id) == ""
    gap = s.world_point(a.id, pin.point_a) - b.to_world(pin.point_b)
    assert np.max(np.abs(gap)) < 1e-9
    assert b.rotation == rotation


def test_snap_together_is_refused_for_fixed_driven_and_ground():
    s = Scene()
    a = s.add_body("box", position=[0, 0, 1])
    b = s.add_body("box", position=[1, 0, 1], fixed=True)
    w = s.add_attachment("weld", body_a=a.id, body_b=b.id)
    assert "fixed" in s.snap_together(w.id)
    b.fixed, b.driven = False, True
    assert "path" in s.snap_together(w.id)
    g = s.add_attachment("pin", body_a=a.id, body_b=None)
    assert "ground" in s.snap_together(g.id)
