"""Regenerate the scenes in examples/.  Run: python scripts/make_examples.py"""

import math
from pathlib import Path

import numpy as np

from physics_sim.profiles import build_table, parse_table_text
from physics_sim.scene import Action, Body, Scene

OUT = Path(__file__).resolve().parents[1] / "examples"


def bar_between(scene: Scene, name: str, p0, p1, mass=1.0, y=0.0, thick=0.04) -> Body:
    """A thin box lying in the x-z plane from p0 to p1 (given as (x, z))."""
    (x0, z0), (x1, z1) = p0, p1
    length = math.hypot(x1 - x0, z1 - z0)
    b = scene.add_body("box", position=[(x0 + x1) / 2, y, (z0 + z1) / 2], mass=mass)
    b.name = name
    b.size = [length, thick, thick]
    b.rotation = [0.0, math.degrees(math.atan2(-(z1 - z0), x1 - x0)), 0.0]
    return b


def pendulums() -> Scene:
    s = Scene()
    bar = bar_between(s, "Bar", (0, 1.6), (0, 0.6), mass=2.0)
    s.add_attachment("pin", body_a=bar.id, point_a=[0.5, 0, 0], axis=[0, 1, 0]).name = "Pivot"
    bob = s.add_body("sphere", position=[0.8, 0, 0.8], mass=1.0)
    bob.name = "Bob"
    s.add_attachment("rope", body_a=None, point_a=[0.8, 0, 1.6], body_b=bob.id).name = "Rope"
    kick = s.add_load("impulse", bar.id, point=[-0.5, 0, 0], direction=[1, 0, 0],
                      magnitude="4", fire_time=0.2)
    kick.name = "Kick"
    s.add_load("impulse", bob.id, direction=[1, 0, 0], magnitude="2", fire_time=0.2).name = "Push"
    return s


def spring_mass() -> Scene:
    s = Scene()
    s.settings.ground = True
    block = s.add_body("box", position=[0, 0, 0.8], mass=2.0)
    block.name = "Block"
    sp = s.add_attachment("spring", body_a=None, point_a=[0, 0, 1.8], body_b=block.id,
                          point_b=[0, 0, 0.1], stiffness=200.0, damping=2.0, rest_length=0.7)
    sp.name = "Spring"
    # driven near the natural frequency sqrt(k/m) = 10 rad/s
    f = s.add_load("force", block.id, direction=[0, 0, 1], magnitude="5*sin(9.5*t)")
    f.name = "Shaker"
    return s


def cantilever() -> Scene:
    s = Scene()
    wall = s.add_body("box", position=[0, 0, 0.75], fixed=True)
    wall.name = "Wall"
    wall.size = [0.2, 0.6, 1.5]
    wall.color = "#9AA3AD"
    beam = s.add_body("box", position=[0.85, 0, 1.2], mass=5.0)
    beam.name = "Beam"
    beam.size = [1.5, 0.1, 0.1]
    s.add_attachment("weld", body_a=wall.id, point_a=[0.1, 0, 0.45], body_b=beam.id).name = "Root"
    tip = s.add_load("force", beam.id, point=[0.75, 0, 0], direction=[0, 0, -1],
                     magnitude="100*min(t, 1)")
    tip.name = "Tip load"
    return s


def motor_crane() -> Scene:
    s = Scene()
    post = s.add_body("cylinder", position=[0, 0, 0.75], fixed=True)
    post.name = "Post"
    post.size = [0.06, 1.5, 0]
    post.color = "#9AA3AD"
    arm = s.add_body("box", position=[0.5, 0, 1.55], mass=2.0)
    arm.name = "Arm"
    arm.size = [1.0, 0.08, 0.08]
    s.add_attachment("pin", body_a=post.id, point_a=[0, 0, 0.8], body_b=arm.id, axis=[0, 0, 1],
                     motor="speed", motor_speed=2.0, motor_torque=30.0, motor_gain=20.0
                     ).name = "Slew motor"
    ball = s.add_body("sphere", position=[0.95, 0, 0.95], mass=1.0)
    ball.name = "Load"
    ball.size[0] = 0.08
    s.add_attachment("rope", body_a=arm.id, point_a=[0.45, 0, -0.04], body_b=ball.id,
                     point_b=[0, 0, 0.08]).name = "Hoist rope"
    return s


def controlled_crane() -> Scene:
    """The crane, run by variables: drag the slew and hoist sliders while it runs."""
    s = motor_crane()
    slew = next(a for a in s.attachments if a.name == "Slew motor")
    slew.motor, slew.motor_angle, slew.motor_torque = "angle", "slew", 40.0
    slew.servo_stiffness, slew.servo_damping = 80.0, 30.0
    hoist = next(a for a in s.attachments if a.name == "Hoist rope")
    hoist.length = "hoist"
    s.add_variable("parameter", name="slew", value=90.0, lo=-180.0, hi=180.0, unit="°")
    s.add_variable("parameter", name="hoist", value=0.5, lo=0.15, hi=1.2, unit="m")
    s.add_variable("formula", name="slew_error", formula="slew - Slew_motor.angle", unit="°")
    s.add_variable("formula", name="rope_pull", formula="smooth(Hoist_rope.tension, 0.05)",
                   unit="N")
    return s


def rope_load_test() -> Scene:
    """A rope pulled harder and harder until a rule breaks it at its rated load."""
    s = Scene()
    frame = s.add_body("box", position=[0, 0, 2.6], fixed=True)
    frame.name, frame.size, frame.color = "Frame", [1.2, 0.3, 0.2], "#9AA3AD"
    weight = s.add_body("box", position=[0, 0, 1.2], mass=5.0)
    weight.name, weight.size = "Weight", [0.3, 0.3, 0.3]
    rope = s.add_attachment("rope", body_a=frame.id, point_a=[0, 0, -0.1], body_b=weight.id,
                            point_b=[0, 0, 0.15])
    rope.name = "Test rope"
    s.add_variable("parameter", name="rated_load", value=150.0, lo=50.0, hi=400.0, unit="N")
    pull = s.add_load("force", weight.id, magnitude="40*t", direction=[0, 0, -1])
    pull.name = "Pull"
    s.add_rule(name="Rope fails", condition="Test_rope.tension > rated_load",
               actions=[Action("break", rope.id), Action("off", pull.id), Action("pause")])
    return s


def shake_table() -> Scene:
    """A driven table shaking a tall block and a hanging lamp; a rule pauses if it topples."""
    s = Scene()
    s.settings.ground_size = 4.0
    table = s.add_body("box", position=[0, 0, 0.05], size=[1.2, 0.8, 0.1], mass=40.0)
    table.name, table.color = "Table", "#9AA3AD"
    table.driven = True
    table.path = ["amp*smoothstep(t, 0, 1)*sin(2*pi*freq*t)", 0.0, 0.0]
    tower = s.add_body("box", position=[-0.3, 0, 0.5], size=[0.15, 0.15, 0.8], mass=3.0)
    tower.name = "Tower"
    post = s.add_body("box", position=[0.4, 0, 0.6], size=[0.06, 0.06, 1.0], mass=2.0)
    post.name, post.color = "Post", "#5B6670"
    s.add_attachment("weld", body_a=table.id, point_a=[0.4, 0, 0.05], body_b=post.id
                     ).name = "Post base"
    lamp = s.add_body("sphere", position=[0.4, 0, 0.6], mass=0.5)
    lamp.name, lamp.size[0] = "Lamp", 0.06
    s.add_attachment("rope", body_a=post.id, point_a=[0, 0, 0.5], body_b=lamp.id,
                     point_b=[0, 0, 0.06]).name = "Cord"
    s.add_variable("parameter", name="amp", value=0.025, lo=0.0, hi=0.08, unit="m")
    s.add_variable("parameter", name="freq", value=2.0, lo=0.2, hi=5.0, unit="Hz")
    s.add_variable("formula", name="table_accel", unit="m/s²",
                   formula="amp*(2*pi*freq)**2*smoothstep(t, 0, 1)")
    s.add_rule(name="Tower falls", condition="abs(Tower.ry) > 45", actions=[Action("pause")])
    return s


def workshop() -> Scene:
    """A capability demo: a geared rack drive, a servo gantry carrying a swinging compound
    hook, a sprung arm against its end stops, bouncing and rolling balls; live sliders and
    rules on top. Drag "drive" past 2.8 and the Overspeed rule sets it back."""
    s = Scene()
    s.settings.ground_size = 6.0

    # --- a geared rack drive: pinion -> gear (2:1) -> rack, between end stops
    s.add_body("box", position=[-1.05, 0.05, 0.75], size=[1.1, 0.06, 0.9],
               fixed=True).name = "Gear frame"
    s.bodies[-1].color = "#5B6670"
    pinion = s.add_body("cylinder", position=[-1.5, -0.1, 0.9], mass=1.0)
    pinion.name, pinion.size, pinion.rotation = "Pinion", [0.15, 0.04, 0.0], [90.0, 0.0, 0.0]
    pinion.color = "#E4572E"
    gear = s.add_body("cylinder", position=[-1.04, -0.1, 0.9], mass=3.0)
    gear.name, gear.size, gear.rotation = "Gear", [0.3, 0.04, 0.0], [90.0, 0.0, 0.0]
    gear.color = "#F2A541"
    rack = s.add_body("box", position=[-1.04, -0.1, 0.565], size=[1.4, 0.05, 0.05], mass=1.0)
    rack.name, rack.color = "Rack", "#9AA3AD"
    drive = s.add_attachment("pin", body_a=None, point_a=[-1.5, -0.1, 0.9], body_b=pinion.id,
                             axis=[0, 1, 0], motor="speed", motor_speed="drive*cos(0.8*t)",
                             motor_torque=30.0)
    drive.name = "Drive pin"
    gear_pin = s.add_attachment("pin", body_a=None, point_a=[-1.04, -0.1, 0.9], body_b=gear.id,
                                axis=[0, 1, 0])
    gear_pin.name = "Gear pin"
    rack_slide = s.add_attachment("slider", body_a=None, point_a=[-1.04, -0.1, 0.565],
                                  body_b=rack.id, axis=[1, 0, 0], limit_lo=-0.45,
                                  limit_hi=0.45)
    rack_slide.name = "Rack slide"
    s.add_coupling(drive.id, gear_pin.id, ratio=-0.5, style="gear").name = "Mesh"
    s.add_coupling(gear_pin.id, rack_slide.id, ratio=0.3, style="rack").name = "Rack drive"

    # --- a gantry: a servo trolley on a beam, a compound hook swinging on a ball joint
    s.add_body("box", position=[0.2, 0.0, 1.6], size=[2.0, 0.1, 0.1], fixed=True).name = "Beam"
    s.bodies[-1].color = "#5B6670"
    trolley = s.add_body("box", position=[0.2, 0.0, 1.5], size=[0.2, 0.15, 0.1], mass=2.0)
    trolley.name, trolley.color = "Trolley", "#4C78A8"
    slide = s.add_attachment("slider", body_a=s.bodies[-2].id, point_a=[0, 0, -0.05],
                             body_b=trolley.id, point_b=[0, 0, 0.05], axis=[1, 0, 0],
                             motor="position", motor_position="amp*sin(0.6*t)",
                             motor_torque=200.0, limit_lo=-0.8, limit_hi=0.8)
    slide.name = "Trolley slide"
    rod = s.add_body("box", position=[0.2, 0.0, 1.195], size=[0.04, 0.04, 0.5], mass=0.5)
    ball = s.add_body("sphere", position=[0.2, 0.0, 0.865], mass=2.0)
    ball.size[0], ball.color, rod.color = 0.08, "#E45756", "#C49A3A"
    hook, _ = s.group([rod.id, ball.id])
    hook.name = "Hook"
    joint = s.add_attachment("ball", body_a=trolley.id, point_a=[0, 0, -0.05], body_b=hook.id,
                             point_b=list(hook.to_local([0.2, 0.0, 1.45])))
    joint.name = "Hook joint"

    # --- a sprung arm between end stops, kicked by a rule
    s.add_body("box", position=[1.6, 0.0, 0.5], size=[0.1, 0.1, 1.0], fixed=True).name = "Post"
    s.bodies[-1].color = "#5B6670"
    arm = s.add_body("box", position=[1.9, -0.09, 0.95], size=[0.6, 0.06, 0.06], mass=0.5)
    arm.name, arm.color = "Arm", "#54A24B"
    hinge = s.add_attachment("pin", body_a=s.bodies[-2].id, point_a=[0, -0.09, 0.45],
                             body_b=arm.id, point_b=[-0.3, 0, 0], axis=[0, 1, 0],
                             limit_lo=-60.0, limit_hi=30.0, joint_stiffness=8.0,
                             joint_damping=0.3)
    hinge.name = "Arm hinge"
    kick = s.add_load("impulse", arm.id, magnitude="1.2", direction=[0, 0, 1],
                      point=[0.3, 0, 0], fire_time=-1.0)
    kick.name = "Kick"

    # --- three balls of different bounce, and one that rolls to a stop
    for x, e, colour in ((-0.4, 0.9, "#72B7B2"), (0.0, 0.6, "#B279A2"), (0.4, 0.3, "#FF9DA6")):
        b = s.add_body("sphere", position=[x, 1.0, 1.2], mass=0.3)
        b.size[0], b.restitution, b.color = 0.06, e, colour
        b.name = f"Ball e{e:g}".replace(".", "_")
    roller = s.add_body("sphere", position=[-1.6, 1.6, 0.1], mass=1.0)  # its own lane
    roller.name, roller.size[0], roller.rolling_friction = "Roller", 0.1, 0.004
    roller.color = "#4C78A8"
    s.add_load("impulse", roller.id, magnitude="1.5", direction=[1, 0, 0],
               fire_time=0.0).name = "Push"

    # --- live controls
    s.add_variable("parameter", name="drive", value=2.0, lo=0.0, hi=4.0, unit="rad/s")
    s.add_variable("parameter", name="amp", value=0.6, lo=0.0, hi=0.8, unit="m")
    s.add_variable("formula", name="swing", unit="°",
                   formula="degrees(atan2(Hook.x - Trolley.x, Trolley.z - Hook.z))")
    drive_var = s.variables[0]
    s.add_rule(name="Overspeed", condition="abs(Gear_pin.speed) > 1.4", repeat=True,
               actions=[Action("set", drive_var.id, "2")])
    s.add_rule(name="Kick arm", condition="t > 2", actions=[Action("fire", kick.id)])
    s.add_rule(name="Arm at stop", condition="Arm_hinge.at_limit > 0.5", repeat=True,
               actions=[])
    return s


def four_bar() -> Scene:
    s = Scene()
    o2, o4 = np.array([0.0, 1.0]), np.array([1.0, 1.0])
    crank, coupler, rocker = 0.3, 1.0, 0.8
    a = o2 + [0.0, crank]
    # B: intersection of |B - A| = coupler and |B - O4| = rocker, upper solution
    d = np.linalg.norm(o4 - a)
    along = (coupler**2 - rocker**2 + d**2) / (2 * d)
    h = math.sqrt(coupler**2 - along**2)
    u = (o4 - a) / d
    b = a + along * u + h * np.array([-u[1], u[0]])
    c = bar_between(s, "Crank", o2, a, y=0.0)
    cp = bar_between(s, "Coupler", a, b, y=0.05)
    r = bar_between(s, "Rocker", o4, b, y=0.0)
    half = lambda bar: [bar.size[0] / 2, 0, 0]
    neg = lambda bar: [-bar.size[0] / 2, 0, 0]
    s.add_attachment("pin", body_a=c.id, point_a=neg(c), axis=[0, 1, 0], motor="speed",
                     motor_speed=3.0, motor_torque=40.0, motor_gain=10.0).name = "Drive"
    pin_a = s.add_attachment("pin", body_a=c.id, point_a=half(c), body_b=cp.id, axis=[0, 1, 0])
    pin_a.name = "Joint A"
    s.add_attachment("pin", body_a=r.id, point_a=half(r), body_b=cp.id, axis=[0, 1, 0]).name = "Joint B"
    s.add_attachment("pin", body_a=r.id, point_a=neg(r), axis=[0, 1, 0]).name = "Rocker pivot"
    return s


def write_push_profile() -> Path:
    """A sample measured push, as a rig might log it: time in ms and an extra column."""
    path = OUT / "data" / "push_profile.csv"
    path.parent.mkdir(exist_ok=True)
    lines = ["# hand push on a cart, logged at 50 Hz", "time_ms,force_N,handle_angle_deg"]
    for i in range(201):
        t = i * 0.02
        if t < 0.4:
            f = 220 * t  # build up to the break-away push
        elif t < 0.8:
            f = 88 - 70 * (t - 0.4)  # ease off once it moves
        elif t < 2.6:
            f = 60 + 4 * math.sin(2 * math.pi * 1.6 * t)  # walking pace, a little uneven
        elif t < 3.0:
            f = 60 * (3.0 - t) / 0.4  # let go
        else:
            f = 0.0
        lines.append(f"{t * 1000:.0f},{f:.2f},{12 + 3 * math.sin(t):.1f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def cart_push() -> Scene:
    """A cart pushed by a force table imported from examples/data/push_profile.csv."""
    s = Scene()
    s.settings.ground_friction = 0.5
    cart = s.add_body("box", position=[-3.0, 0, 0.1], mass=10.0)
    cart.name = "Cart"
    cart.size = [0.6, 0.4, 0.2]
    cart.friction = 0.5
    path = write_push_profile()
    names, rows = parse_table_text(path.read_text(encoding="utf-8"))
    table = build_table(rows, names.index("time_ms"), [names.index("force_N")], time_scale=1e-3)
    push = s.add_load("force", cart.id, point=[-0.3, 0, 0.05], direction=[1, 0, 0],
                      source="table", table=table, table_name=path.name)
    push.name = "Hand push"
    gust = s.add_load("force", cart.id, direction=[0, 1, 0], magnitude="15*pulse(t, 1.5, 0.3)")
    gust.name = "Side bump"
    return s


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for fn in (pendulums, spring_mass, cantilever, motor_crane, four_bar, cart_push,
               controlled_crane, rope_load_test, shake_table, workshop):
        fn().save(OUT / f"{fn.__name__}.json")
        print("wrote", fn.__name__)


if __name__ == "__main__":
    main()
