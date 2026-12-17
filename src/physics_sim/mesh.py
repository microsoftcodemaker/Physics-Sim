"""Triangle meshes for imported bodies (STL, OBJ): reading, mass properties, hulls.

Mass properties come from the closed surface by the divergence theorem (a signed
tetrahedron from the origin to each triangle), so they are exact for any closed mesh,
convex or not. MuJoCo collides with each mesh's convex hull; a concave part can be split
into convex pieces first with CoACD, when it is installed.
"""

from __future__ import annotations

import math

import numpy as np

UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254, "ft": 0.3048}
MAX_SNAP_POINTS = 240  # a mesh offers at most this many named points to snap to


class MeshError(ValueError):
    pass


def read_mesh(path, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (N×3, scaled) and triangles (M×3 indices) from an STL or OBJ file."""
    import pyvista as pv

    try:
        data = pv.read(str(path))
    except Exception as exc:  # noqa: BLE001 - pyvista and VTK raise many kinds
        raise MeshError(f"Can't read {path}: {exc}") from None
    surface = data.extract_surface(algorithm="dataset_surface").triangulate().clean()
    if surface.n_cells == 0:
        raise MeshError(f"{path} has no triangles.")
    faces = surface.faces.reshape(-1, 4)[:, 1:]
    return np.asarray(surface.points, float) * scale, np.asarray(faces, int)


def mass_properties(v: np.ndarray, f: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """(volume, centroid, inertia tensor about the centroid per unit density) of a closed
    triangle mesh with outward-facing triangles."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    det = np.einsum("ij,ij->i", a, np.cross(b, c))  # 6 × signed tetrahedron volumes
    volume = float(det.sum() / 6)
    if abs(volume) < 1e-15:
        raise MeshError("The mesh encloses no volume.")
    centroid = (det[:, None] * (a + b + c)).sum(axis=0) / (24 * volume)
    # second moments ∫ x_i x_j dV over each tetrahedron (origin, a, b, c)
    s = a + b + c
    second = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            term = (s[:, i] * s[:, j] + a[:, i] * a[:, j] + b[:, i] * b[:, j]
                    + c[:, i] * c[:, j])
            second[i, j] = float((det * term).sum() / 120)
    if volume < 0:  # inward-facing triangles: flip the signs
        volume, second = -volume, -second
    second -= volume * np.outer(centroid, centroid)  # about the centroid
    inertia = np.trace(second) * np.eye(3) - second
    return volume, centroid, inertia


def is_closed(f: np.ndarray) -> bool:
    """Whether every edge is shared by exactly two triangles (a watertight surface)."""
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def convex_hull(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The convex hull as a closed triangle mesh, facing outwards."""
    import pyvista as pv

    with pv.vtk_verbosity("off"):  # duplicate points (a sphere's poles) only warn
        hull = (pv.PolyData(np.asarray(v, float)).clean().delaunay_3d()
                .extract_surface(algorithm="dataset_surface").triangulate())
    hv = np.asarray(hull.points, float)
    hf = hull.faces.reshape(-1, 4)[:, 1:].copy()
    centre = hv.mean(axis=0)
    for k, (i, j, l) in enumerate(hf):  # face every triangle away from the middle
        n = np.cross(hv[j] - hv[i], hv[l] - hv[i])
        if n @ (hv[i] - centre) < 0:
            hf[k] = (i, l, j)
    return hv, hf


def projected_area(v: np.ndarray, f: np.ndarray, direction) -> float:
    """Silhouette area seen along a direction: half the sum of |n·u|·area over a closed
    surface (exact for convex shapes, an upper bound otherwise)."""
    u = np.asarray(direction, float)
    u = u / (np.linalg.norm(u) or 1.0)
    n = 0.5 * np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return float(0.5 * np.abs(n @ u).sum())


def can_decompose() -> bool:
    try:
        import coacd  # noqa: F401
    except ImportError:
        return False
    return True


def decompose(v: np.ndarray, f: np.ndarray, threshold: float = 0.05) -> list:
    """Convex pieces [(vertices, faces), ...] by CoACD (approximate convex decomposition)."""
    import coacd

    parts = coacd.run_coacd(coacd.Mesh(np.asarray(v, float), np.asarray(f, int)),
                            threshold=threshold)
    return [(np.asarray(pv, float), np.asarray(pf, int)) for pv, pf in parts]


def mesh_snap_points(v: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Named points on a mesh: its centre (centroid, the body's origin), the corners and
    face centres of its convex hull, at most MAX_SNAP_POINTS in all."""
    hv, hf = convex_hull(v)
    points = [("Centre", np.zeros(3))]
    corners = [(f"Corner {k + 1}", p) for k, p in enumerate(hv)]
    faces = [(f"Face {k + 1} centre", hv[t].mean(axis=0)) for k, t in enumerate(hf)]
    room = MAX_SNAP_POINTS - 1
    for group in (corners, faces):
        take = min(len(group), max(0, room))
        if take < len(group):
            idx = np.linspace(0, len(group) - 1, take).round().astype(int)
            group = [group[i] for i in idx]
        points += group
        room -= len(group)
    return points


def nearest_unit(size: float) -> str:
    """A guess at a file's units from its largest extent: CAD files are often mm."""
    if size > 50:
        return "mm"
    return "m" if size < 5 else "cm"


def box_size(v: np.ndarray) -> list[float]:
    """Size of the box round the mesh, centred on the origin (its centroid)."""
    return [float(2 * x) for x in np.abs(v).max(axis=0)]


def describe(v: np.ndarray, f: np.ndarray) -> str:
    lo, hi = v.min(axis=0), v.max(axis=0)
    dims = " × ".join(f"{x:.3g}" for x in hi - lo)
    return f"{len(f)} triangles, {dims} m"


def radius_of(v: np.ndarray) -> float:
    return float(math.sqrt((v**2).sum(axis=1).max()))


_SNAP_CACHE: dict = {}


def cached_snap_points(key, v) -> list[tuple[str, np.ndarray]]:
    """mesh_snap_points, kept per mesh (hover asks for them on every mouse move)."""
    if key not in _SNAP_CACHE:
        if len(_SNAP_CACHE) > 64:
            _SNAP_CACHE.clear()
        _SNAP_CACHE[key] = mesh_snap_points(np.asarray(v, float))
    return _SNAP_CACHE[key]


def solid_properties(v, f) -> tuple[float, np.ndarray, np.ndarray]:
    """mass_properties of the mesh, or of its convex hull when it isn't closed."""
    v, f = np.asarray(v, float), np.asarray(f, int)
    if not is_closed(f):
        v, f = convex_hull(v)
    return mass_properties(v, f)


def mesh_body(path, units: str = "m", scale: float = 1.0, density: float = 1000.0,
              split: bool = False):
    """A Body from a mesh file: scaled to metres, centred on its centroid, with the mass of
    that density, resting on the ground (z = 0) at the origin."""
    from pathlib import Path

    from physics_sim.scene import Body

    v, f = read_mesh(path, UNITS[units] * scale)
    volume, centroid, _ = solid_properties(v, f)
    v = v - centroid
    pieces = []
    if split:
        pieces = [[pv.tolist(), pf.tolist()] for pv, pf in decompose(v, f)]
    b = Body(name=Path(path).stem or "Mesh", shape="mesh", mass=float(density * volume),
             color="#8A9BA8")
    b.mesh_vertices, b.mesh_faces, b.mesh_pieces = v.tolist(), f.tolist(), pieces
    b.mesh_source = str(path)
    b.size = box_size(v)
    b.position = [0.0, 0.0, b.half_height()]
    return b
