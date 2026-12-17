"""Imported meshes: units, mass from density, exact inertia, resting, drag, snap points."""

from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv

from physics_sim.mesh import (
    can_decompose,
    is_closed,
    mass_properties,
    mesh_body,
    projected_area,
    read_mesh,
)
from physics_sim.scene import Scene, snap_points
from physics_sim.simulation import Simulation


def block_file(tmp_path, name="block.stl", center=(500.0, 0.0, 0.0)):
    """A 200 × 100 × 300 mm block, off the file's origin."""
    path = tmp_path / name
    pv.Cube(x_length=200, y_length=100, z_length=300, center=center).triangulate().save(path)
    return path


def l_shape(tmp_path):
    """A concave L, 0.1 m thick: a 0.2 × 0.1 bar with a 0.1 × 0.1 block on one end (OBJ)."""
    profile = np.array([[0, 0, 0], [0.2, 0, 0], [0.2, 0, 0.1], [0.1, 0, 0.1], [0.1, 0, 0.2],
                        [0, 0, 0.2]], float)
    face = pv.PolyData(profile, faces=[6, 0, 1, 2, 3, 4, 5])
    solid = face.extrude((0, 0.1, 0), capping=True).triangulate().clean()
    path = tmp_path / "l.obj"
    solid.save(path)
    return path


def test_units_density_and_resting_on_the_ground(tmp_path):
    b = mesh_body(block_file(tmp_path), units="mm", density=1000.0)
    assert b.mass == pytest.approx(0.2 * 0.1 * 0.3 * 1000.0, rel=1e-9)
    assert b.size == pytest.approx([0.2, 0.1, 0.3])
    assert b.position == pytest.approx([0, 0, 0.15])  # its centroid, half its height up
    assert np.asarray(b.mesh_vertices).mean(axis=0) == pytest.approx([0, 0, 0], abs=1e-9)
    b2 = mesh_body(block_file(tmp_path), units="cm", scale=0.1, density=2700.0)
    assert b2.mass == pytest.approx(0.2 * 0.1 * 0.3 * 2700.0, rel=1e-9)  # 200 cm × 0.1


def test_inertia_is_exact_and_matches_mujoco(tmp_path):
    b = mesh_body(block_file(tmp_path), units="mm", density=1000.0)
    m = b.mass
    expected = m / 12 * np.array([0.1**2 + 0.3**2, 0.2**2 + 0.3**2, 0.2**2 + 0.1**2])
    assert np.diag(b.inertia_tensor()) == pytest.approx(expected, rel=1e-9)
    s = Scene()
    s.bodies.append(b)
    sim = Simulation(s)
    i = sim.model.body(f"b_{b.id}").id
    assert sim.model.body_mass[i] == pytest.approx(m)
    assert np.sort(sim.model.body_inertia[i]) == pytest.approx(np.sort(expected), rel=1e-6)


def test_a_concave_mesh_has_the_volume_of_its_material(tmp_path):
    v, f = read_mesh(l_shape(tmp_path))
    assert is_closed(f)
    volume, centroid, _ = mass_properties(v, f)
    assert volume == pytest.approx(3e-3, rel=1e-6)
    assert centroid == pytest.approx([0.25 / 3, 0.05, 0.25 / 3], rel=1e-6)


def test_it_rests_on_the_ground_and_falls_like_any_body(tmp_path):
    s = Scene()
    s.settings.air_density = 0.0
    b = mesh_body(block_file(tmp_path), units="mm")
    b.position[2] += 0.5
    s.bodies.append(b)
    sim = Simulation(s)
    sim.step(2000)
    assert sim.body_pose(b.id)[0] == pytest.approx([0, 0, 0.15], abs=1e-3)


def test_drag_uses_the_silhouette(tmp_path):
    b = mesh_body(block_file(tmp_path), units="mm")
    assert b.drag_local([1, 0, 0])[1] == pytest.approx(0.1 * 0.3, rel=1e-6)
    assert b.drag_local([0, 0, 1])[1] == pytest.approx(0.2 * 0.1, rel=1e-6)
    v = np.asarray(b.mesh_vertices)
    f = np.asarray(b.mesh_faces)
    assert projected_area(v, f, [0, 1, 0]) == pytest.approx(0.2 * 0.3, rel=1e-6)


def test_snap_points_are_its_corners_face_centres_and_centre(tmp_path):
    b = mesh_body(block_file(tmp_path), units="mm")
    pts = dict(snap_points(b))
    assert list(pts["Centre"]) == [0, 0, 0]
    corners = [p for n, p in pts.items() if n.startswith("Corner")]
    assert len(corners) == 8
    assert {tuple(np.round(np.abs(p), 9)) for p in corners} == {(0.1, 0.05, 0.15)}
    # the hull's faces are triangles: their centres lie on the block's faces
    tops = [p for n, p in pts.items() if n.startswith("Face") and abs(p[2] - 0.15) < 1e-9]
    assert len(tops) == 2


def test_meshes_save_and_load_and_cant_be_grouped(tmp_path):
    s = Scene()
    b = mesh_body(block_file(tmp_path), units="mm")
    s.bodies.append(b)
    other = s.add_body("box")
    assert s.group([b.id, other.id])[0] is None
    path = tmp_path / "mesh.json"
    s.save(path)
    loaded = Scene.load(path).bodies[0]
    assert loaded.is_mesh and len(loaded.mesh_faces) == 12
    assert loaded.inertia() == pytest.approx(b.inertia())


@pytest.mark.skipif(not can_decompose(), reason="CoACD is not installed")
def test_a_concave_mesh_can_be_split_into_convex_pieces(tmp_path):
    b = mesh_body(l_shape(tmp_path), split=True)
    assert len(b.mesh_pieces) >= 2
    s = Scene()
    s.bodies.append(b)
    sim = Simulation(s)
    assert sim.model.body_mass[sim.model.body(f"b_{b.id}").id] == pytest.approx(b.mass)
