"""Check simulated results against hand calculations."""

import math

import mujoco
import numpy as np
import pytest

from physics_sim.scene import Scene, euler_xyz_to_matrix, matrix_to_euler_xyz, matrix_to_quat
from physics_sim.simulation import Recorder, SceneError, Simulation

G = 9.81


def scene_without_ground(**settings) -> Scene:
    """No ground and no air (hand calculations below assume a vacuum unless they set air)."""
    s = Scene()
    s.settings.ground = False
    s.settings.air_density = 0.0
    for k, v in settings.items():
        setattr(s.settings, k, v)
    return s


def run(sim: Simulation, seconds: float) -> None:
    sim.step(round(seconds / sim.model.opt.timestep))


def period_from_crossings(sim: Simulation, signal, seconds: float) -> float:
    """Average period from upward zero crossings of signal(sim)."""
    crossings, prev = [], signal(sim)
    for _ in range(round(seconds / sim.model.opt.timestep)):
        sim.step()
        cur = signal(sim)
        if prev < 0 <= cur:
            crossings.append(sim.time)
        prev = cur
    return float(np.mean(np.diff(crossings)))


# ----------------------------------------------------------------- scene and math


def test_round_trip(tmp_path):
    s = Scene()
    b = s.add_body("cylinder", rotation=[10.0, 20.0, 30.0])
    s.add_attachment("pin", body_b=b.id, point_a=[0, 0, 1])
    s.add_load("force", b.id, magnitude="5*sin(t)")
    s.save(tmp_path / "scene.json")
    again = Scene.load(tmp_path / "scene.json")
    assert again.to_dict() == s.to_dict()


def test_rotation_helpers_agree_with_mujoco():
    angles = [25.0, -40.0, 70.0]
    r = euler_xyz_to_matrix(angles)
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, matrix_to_quat(r))
    assert np.allclose(m.reshape(3, 3), r)
    assert np.allclose(matrix_to_euler_xyz(r), angles)


def test_remove_body_removes_dependents():
    s = Scene()
    b = s.add_body("box")
    s.add_attachment("rope", body_b=b.id)
    s.add_load("force", b.id)
    s.remove(b.id)
    assert not s.bodies and not s.attachments and not s.loads


def test_bad_expression_is_reported():
    s = scene_without_ground()
    b = s.add_body("box")
    s.add_load("force", b.id, magnitude="10 *")
    with pytest.raises(SceneError, match="Force1"):
        Simulation(s)


# -------------------------------------------------------------------- dynamics


def test_free_fall():
    s = scene_without_ground()
    s.add_body("sphere", position=[0, 0, 10])
    sim = Simulation(s)
    run(sim, 1.0)
    pos, _ = sim.body_pose(s.bodies[0].id)
    assert pos[2] == pytest.approx(10 - 0.5 * G, abs=0.01)


def test_resting_on_ground():
    s = Scene()
    s.add_body("box")
    sim = Simulation(s)
    run(sim, 1.0)
    pos, _ = sim.body_pose(s.bodies[0].id)
    assert pos[2] == pytest.approx(0.1, abs=0.002)


@pytest.mark.parametrize("shape", ["box", "cylinder", "sphere"])
def test_every_shape_rests_on_the_ground(shape):
    s = Scene()
    b = s.add_body(shape)
    sim = Simulation(s)
    run(sim, 1.0)
    assert sim.body_pose(b.id)[0][2] == pytest.approx(b.half_height(), abs=0.002)


def test_bodies_fall_off_the_edge_of_the_ground():
    s = Scene()
    s.settings.ground_size = 2.0
    on = s.add_body("box", position=[0.8, 0, 0.1])
    off = s.add_body("box", position=[1.3, 0, 0.1])
    sim = Simulation(s)
    run(sim, 1.0)
    assert sim.body_pose(on.id)[0][2] == pytest.approx(0.1, abs=0.002)
    assert sim.body_pose(off.id)[0][2] < -2.0


def test_constant_force_on_free_body():
    s = scene_without_ground(gravity=[0, 0, 0])
    b = s.add_body("box", mass=2.0)
    s.add_load("force", b.id, direction=[1, 0, 0], magnitude="10")
    sim = Simulation(s)
    run(sim, 1.0)
    vx = sim.sample()[sim.channel_names().index("Box1 vx")]
    assert vx == pytest.approx(5.0, rel=1e-3)


def test_impulse():
    s = scene_without_ground(gravity=[0, 0, 0])
    b = s.add_body("sphere", mass=1.5)
    s.add_load("impulse", b.id, direction=[0, 1, 0], magnitude="3", fire_time=0.1)
    sim = Simulation(s)
    run(sim, 0.5)
    vy = sim.sample()[sim.channel_names().index("Sphere1 vy")]
    assert vy == pytest.approx(2.0, rel=1e-3)


def test_drag_gives_terminal_velocity():
    s = scene_without_ground(linear_drag=2.0)
    s.add_body("sphere", mass=1.0, position=[0, 0, 100])
    sim = Simulation(s)
    run(sim, 5.0)
    vz = sim.sample()[sim.channel_names().index("Sphere1 vz")]
    assert vz == pytest.approx(-G / 2.0, rel=1e-2)


def test_air_drag_coefficients_from_shape():
    from physics_sim.scene import shape_drag

    cd, area = shape_drag("box", [0.2, 0.2, 0.2], [0, 0, 1])
    assert (cd, area) == pytest.approx((1.05, 0.04))
    # a cube corner first shows its hexagonal silhouette, sqrt(3) faces
    assert shape_drag("box", [0.2, 0.2, 0.2], [1, 1, 1])[1] == pytest.approx(0.04 * math.sqrt(3))
    assert shape_drag("box", [1, 1, 0.001], [0, 0, 1])[0] == pytest.approx(1.17, abs=0.01)
    assert shape_drag("sphere", [0.1], [0, 1, 0]) == pytest.approx((0.47, math.pi * 0.01))
    # a 1 m x 1 m x 0.01 m plate moving at 30° to its face: only the faces that meet the
    # flow count, each by how squarely it meets it (the plate's silhouette)
    u = [0, math.sin(math.radians(30)), math.cos(math.radians(30))]
    cd, area = shape_drag("box", [1.0, 1.0, 0.01], u)
    assert area == pytest.approx(1.0 * math.cos(math.radians(30)) + 0.01 * math.sin(math.radians(30)))
    assert cd == pytest.approx(1.17, abs=0.01)  # nearly all of that is the broad face
    cd_end, a_end = shape_drag("cylinder", [0.05, 1.0], [0, 0, 1])
    cd_side, a_side = shape_drag("cylinder", [0.05, 1.0], [1, 0, 0])
    assert a_end == pytest.approx(math.pi * 0.05**2) and a_side == pytest.approx(0.1)
    # length / diameter = 10
    assert cd_end == pytest.approx(0.99) and cd_side == pytest.approx(0.82)


def test_air_drag_gives_terminal_velocity():
    m, r, rho = 0.1, 0.1, 1.225
    s = scene_without_ground(air_density=rho)
    s.add_body("sphere", mass=m, position=[0, 0, 500])
    sim = Simulation(s)
    run(sim, 8.0)
    vz = sim.sample()[sim.channel_names().index("Sphere1 vz")]
    v_terminal = math.sqrt(2 * m * G / (rho * 0.47 * math.pi * r * r))
    assert vz == pytest.approx(-v_terminal, rel=1e-3)
    force, cd, _area = sim.air_drag(s.bodies[0].id)
    assert force == pytest.approx(m * G, rel=1e-3) and cd == 0.47


def test_drag_coefficient_override():
    m = 0.2
    s = scene_without_ground(air_density=1.225)
    b = s.add_body("box", mass=m, position=[0, 0, 500])
    b.size = [0.3, 0.2, 0.05]  # falls flat: 0.3 x 0.2 face down
    b.auto_drag, b.drag_coefficient = False, 2.0
    sim = Simulation(s)
    run(sim, 8.0)
    vz = sim.sample()[sim.channel_names().index("Box1 vz")]
    assert vz == pytest.approx(-math.sqrt(2 * m * G / (1.225 * 2.0 * 0.06)), rel=1e-3)


# ----------------------------------------------------------------- attachments


def test_simple_pendulum_on_rod_has_textbook_period():
    s = scene_without_ground()
    bob = s.add_body("sphere", mass=1.0, position=[math.sin(0.1), 0, 2 - math.cos(0.1)])
    bob.size[0] = 0.005
    s.add_attachment("rod", body_a=None, point_a=[0, 0, 2], body_b=bob.id)
    sim = Simulation(s)
    period = period_from_crossings(sim, lambda m: m.body_pose(bob.id)[0][0], 6.0)
    assert period == pytest.approx(2 * math.pi * math.sqrt(1.0 / G), rel=0.01)


def test_pinned_bar_has_compound_pendulum_period():
    length = 1.0
    s = scene_without_ground()
    bar = s.add_body("box", mass=2.0, position=[0, 0, 0])
    bar.size = [0.02, 0.02, length]
    bar.position = [0.0, 0.0, -length / 2]
    s.add_attachment("pin", body_a=None, body_b=bar.id, point_a=[0, 0, 0], axis=[0, 1, 0])
    s.bodies[0].rotation = [0, 5, 0]
    s.bodies[0].position = list(s.bodies[0].matrix() @ [0, 0, -length / 2])
    sim = Simulation(s)
    period = period_from_crossings(sim, lambda m: m.body_pose(bar.id)[0][0], 6.0)
    assert period == pytest.approx(2 * math.pi * math.sqrt(2 * length / (3 * G)), rel=0.01)


def test_pin_reaction_holds_up_hanging_body():
    s = scene_without_ground(angular_drag=0.5, linear_drag=1.0)
    bar = s.add_body("box", mass=3.0, position=[0, 0, -0.5])
    bar.size = [0.05, 0.05, 1.0]
    s.add_attachment("pin", body_b=bar.id, point_a=[0, 0, 0])
    sim = Simulation(s)
    run(sim, 2.0)
    r = sim.readouts()[s.attachments[0].id]
    assert r.on_body == bar.id
    assert np.allclose(r.force, [0, 0, 3.0 * G], atol=0.05)


def test_pins_keep_hinge_axis():
    # a door hinged about z must not sag under gravity
    s = scene_without_ground()
    door = s.add_body("box", mass=5.0, position=[0.5, 0, 1])
    door.size = [1.0, 0.04, 2.0]
    s.add_attachment("pin", body_b=door.id, point_a=[0, 0, 1], axis=[0, 0, 1])
    sim = Simulation(s)
    run(sim, 1.0)
    pos, _ = sim.body_pose(door.id)
    assert np.allclose(pos, [0.5, 0, 1], atol=1e-3)
    r = sim.readouts()[s.attachments[0].id]
    assert r.force[2] == pytest.approx(5.0 * G, rel=1e-2)
    # the hinge also carries the door's weight moment, m g x about y
    assert np.allclose(r.torque, [0, -5.0 * G * 0.5, 0], rtol=1e-2, atol=0.05)


def test_spring_static_deflection():
    k, m = 400.0, 2.0
    s = scene_without_ground()
    bob = s.add_body("sphere", mass=m, position=[0, 0, 1.0])
    s.add_attachment(
        "spring", body_a=None, point_a=[0, 0, 2], body_b=bob.id, stiffness=k, damping=20.0,
        rest_length=1.0,
    )
    sim = Simulation(s)
    run(sim, 3.0)
    pos, _ = sim.body_pose(bob.id)
    assert pos[2] == pytest.approx(1.0 - m * G / k, abs=1e-3)
    assert sim.readouts()[s.attachments[0].id].tension == pytest.approx(m * G, rel=1e-2)


def test_rope_carries_weight_and_goes_slack():
    s = scene_without_ground(linear_drag=2.0)
    bob = s.add_body("sphere", mass=1.0, position=[0, 0, 1.0])
    s.add_attachment("rope", body_a=None, point_a=[0, 0, 2], body_b=bob.id)
    s.add_load("impulse", bob.id, direction=[0, 0, 1], magnitude="3", fire_time=1.0)
    sim = Simulation(s)
    run(sim, 0.9)
    rope = s.attachments[0].id
    assert sim.readouts()[rope].tension == pytest.approx(G, rel=1e-2)
    run(sim, 0.15)  # thrown upwards: rope slack
    assert sim.readouts()[rope].tension == pytest.approx(0.0, abs=1e-6)
    assert sim.readouts()[rope].length < 0.95


def test_rod_tension_sign():
    s = scene_without_ground()
    bob = s.add_body("sphere", mass=2.0, position=[0, 0, 1.0])
    s.add_attachment("rod", body_a=None, point_a=[0, 0, 2], body_b=bob.id)
    sim = Simulation(s)
    run(sim, 0.5)
    assert sim.readouts()[s.attachments[0].id].tension == pytest.approx(2.0 * G, rel=1e-2)


def test_cantilever_weld_reaction():
    m, length = 4.0, 1.0
    s = scene_without_ground()
    beam = s.add_body("box", mass=m, position=[length / 2, 0, 1])
    beam.size = [length, 0.05, 0.05]
    s.add_attachment("weld", body_b=beam.id, point_a=[0, 0, 1])
    sim = Simulation(s)
    run(sim, 0.5)
    r = sim.readouts()[s.attachments[0].id]
    assert r.force[2] == pytest.approx(m * G, rel=1e-2)
    assert np.allclose(r.torque, [0, -m * G * length / 2, 0], rtol=1e-2, atol=0.05)


def test_speed_motor_reaches_target():
    s = scene_without_ground()
    wheel = s.add_body("cylinder", mass=1.0, position=[0, 0, 0])
    s.add_attachment(
        "pin", body_b=wheel.id, point_a=[0, 0, 0], axis=[0, 0, 1], motor="speed",
        motor_speed=3.0, motor_torque=5.0, motor_gain=2.0,
    )
    sim = Simulation(s)
    run(sim, 2.0)
    assert sim.readouts()[s.attachments[0].id].motor_speed == pytest.approx(3.0, rel=1e-2)


def test_recorder_csv(tmp_path):
    s = scene_without_ground()
    s.add_body("box")
    sim = Simulation(s)
    rec = Recorder(sim.channel_names(), sim.channel_units())
    for _ in range(3):
        sim.step(10)
        rec.add(sim.sample())
    rec.save_csv(tmp_path / "out.csv")
    lines = (tmp_path / "out.csv").read_text().splitlines()
    assert lines[0].startswith("t [s],Box1 x [m],")
    assert "Box1 vx [m/s]" in lines[0] and "Box1 wx [rad/s]" in lines[0]
    assert len(lines) == 4
    assert rec.column("t")[-1] == pytest.approx(0.03)


def test_many_attachments_and_loads_at_once():
    """Springs in parallel and in series, a rope, a rod, a pin, a weld, two forces on
    one body, a torque and an impulse, all in one scene. After the impulse's swing
    dies away, each part must carry what statics says it should."""
    s = scene_without_ground(linear_drag=1.0, angular_drag=0.5)
    ma, mb, mc, md = 2.0, 1.0, 0.5, 1.5

    # chain: ground -spring- A -rope- B -rod- C, with C pushed up by two forces
    a = s.add_body("box", mass=ma, position=[0, 0, 2.0])
    b = s.add_body("sphere", mass=mb, position=[0, 0, 1.4])
    c = s.add_body("sphere", mass=mc, position=[0, 0, 0.9])
    chain = s.add_attachment("spring", point_a=[0, 0, 3.0], body_b=a.id, point_b=[0, 0, 0.1],
                             stiffness=800.0, damping=40.0)
    rope = s.add_attachment("rope", body_a=a.id, point_a=[0, 0, -0.1], body_b=b.id,
                            point_b=[0, 0, 0.1])
    rod = s.add_attachment("rod", body_a=b.id, point_a=[0, 0, -0.1], body_b=c.id,
                           point_b=[0, 0, 0.1])
    s.add_load("force", c.id, direction=[0, 0, 1], magnitude="1.0")
    s.add_load("force", c.id, direction=[0, 0, 1], magnitude="0.5*(t>1)")
    s.add_load("torque", a.id, direction=[0, 0, 1], magnitude="0.2")
    s.add_load("impulse", c.id, direction=[1, 0, 0], magnitude="0.3", fire_time=0.5)

    # D hangs from two springs side by side
    d = s.add_body("box", mass=md, position=[2.0, 0, 2.0])
    k1, k2 = 300.0, 500.0
    for x, k in ((-0.08, k1), (0.08, k2)):
        s.add_attachment("spring", point_a=[2.0 + x, 0, 3.0], body_b=d.id,
                         point_b=[x, 0, 0.1], stiffness=k, damping=20.0)

    # E pinned at its top end, with F welded to its foot, both pushed sideways by P
    me, mf, length, push = 1.0, 0.5, 1.0, 3.0
    e = s.add_body("box", mass=me, position=[4.0, 0, 2.5])
    e.size = [0.04, 0.04, length]
    f = s.add_body("box", mass=mf, position=[4.0, 0, 2.0])
    f.size = [0.1, 0.1, 0.1]
    pin = s.add_attachment("pin", point_a=[4.0, 0, 3.0], body_b=e.id, axis=[0, 1, 0])
    weld = s.add_attachment("weld", body_a=e.id, point_a=[0, 0, -0.5], body_b=f.id)
    s.add_load("force", f.id, direction=[1, 0, 0], magnitude=str(push))

    sim = Simulation(s)
    run(sim, 20.0)
    assert np.all(np.isfinite(sim.data.qpos))
    out = sim.readouts()
    up = 1.5
    assert out[chain.id].tension == pytest.approx((ma + mb + mc) * G - up, rel=1e-2)
    assert out[rope.id].tension == pytest.approx((mb + mc) * G - up, rel=1e-2)
    assert out[rod.id].tension == pytest.approx(mc * G - up, rel=1e-2)
    # steady spin where the torque balances the angular damping: 0.2 = 0.5 w
    assert sim._velocity(a.id)[2] == pytest.approx(0.4, rel=1e-2)
    # the impulse's swing has died away
    assert np.linalg.norm(sim._velocity(c.id)[3:]) < 1e-3
    # parallel springs: deflection m g / (k1 + k2)
    assert sim.body_pose(d.id)[0][2] == pytest.approx(2.0 - md * G / (k1 + k2), abs=1e-3)
    # pendulum held aside: P L cos(th) = (me L/2 + mf L) g sin(th)
    theta = math.atan2(push, (me / 2 + mf) * G)
    _, rot = sim.body_pose(e.id)
    foot = -rot[:, 2]  # the bar's own z axis points from foot to pin
    assert math.atan2(foot[0], -foot[2]) == pytest.approx(theta, abs=2e-3)
    assert np.allclose(out[pin.id].force, [-push, 0, (me + mf) * G], atol=0.05)
    assert np.allclose(out[weld.id].force[[0, 2]], [-push, mf * G], atol=0.05)


# -------------------------------------------------------------------- examples

EXAMPLES = sorted((__import__("pathlib").Path(__file__).parents[1] / "examples").glob("*.json"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_examples_run_and_hold_together(path):
    s = Scene.load(path)
    sim = Simulation(s)
    run(sim, 3.0)
    assert np.all(np.isfinite(sim.data.qpos))
    for a in s.attachments:
        r = sim.readouts().get(a.id)
        if r is None or a.kind not in ("pin", "weld"):
            continue
        # both sides of each joint still meet at the anchor
        for body_id in (a.body_a, a.body_b):
            b = s.body(body_id)
            if b is None or b.id == r.on_body:
                continue
            pos, rot = sim.body_pose(b.id)
            other = pos + rot @ b.to_local(s.world_point(a.body_a, a.point_a))
            assert np.linalg.norm(other - r.point) < 2e-3, a.name


def test_four_bar_crank_turns_at_motor_speed():
    s = Scene.load(next(p for p in EXAMPLES if p.stem == "four_bar"))
    sim = Simulation(s)
    drive = next(a for a in s.attachments if a.name == "Drive")
    run(sim, 1.0)
    speeds = []
    for _ in range(300):
        sim.step(10)
        speeds.append(sim.readouts()[drive.id].motor_speed)
    # a proportional motor speeds up and slows down as gravity loads change around the cycle
    assert np.mean(speeds) == pytest.approx(3.0, rel=0.05)
