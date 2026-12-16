<p align="center"><img src="src/physics_sim/assets/logo.svg" width="96" alt="Physics Sim logo"></p>

# Physics Sim

A 3D rigid-body physics sandbox for engineering-style analysis, written in Python.
Build a scene from boxes, cylinders and spheres, connect them with joints, ropes and
springs, apply loads, run it, and read the forces.

## Goals

**Scene editing**
- Place primitives (box, cylinder, sphere) by dragging them across a ground grid, with
  move and rotate handles and snapping to the grid and to faces.
- A property panel with exact values: position, orientation, size, mass, friction,
  colour, and whether a body is fixed.
- Click a point on a body's surface to choose where an attachment or load acts.
- Save and load scenes as JSON.

**Attachments**
- Pins / hinges: revolute joints between two bodies, or between a body and the world.
- Springs / dampers: adjustable stiffness, damping and rest length.
- Ropes (tension only, go slack) and rods (fixed distance).
- Welds (rigid) and motors (drive a hinge at a set speed or torque).

**Loads**
- Point forces at a chosen point, constant or varying over time.
- Torques.
- Adjustable gravity and optional drag.
- One-off impulses while the simulation runs.

**Results**
- Arrows in the 3D view for applied forces, joint reactions and velocities.
- Live plots of any quantity over time (position, rope tension, reaction force, …).
- CSV export of recorded data.

**Accuracy:** a good approximation from a proven physics engine, in SI units.
Reaction forces carry some solver noise; this is not an exact statics solver.

## Planned stack

| Part | Choice | Why |
| --- | --- | --- |
| Physics | [MuJoCo](https://mujoco.org) | Wheels for current Python on Windows; exposes constraint forces; has hinges, tendons (ropes), springs, welds and actuators built in. |
| GUI | PySide6 (Qt) | Docked panels, property editors, menus. |
| 3D view | PyVista + pyvistaqt | VTK rendering embedded in Qt, picking points on surfaces. |
| Plots | pyqtgraph | Fast live plots inside Qt. |

The editor owns the scene model (`Scene` → bodies, attachments, loads). Pressing
**Run** compiles it into a MuJoCo model; editing again returns to edit mode.

## Setup

Requires Python 3.11 or later.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m physics_sim                       # empty scene
python -m physics_sim examples\four_bar.json # or open one directly
```

## Using it

| To | Do |
| --- | --- |
| Add a body | **+ Box / + Cylinder / + Sphere** in the toolbar |
| Move a body | With **Select (Q)**, drag it (snaps to the grid); **Shift**+drag moves it up and down. Hold **Alt** to stop snapping. |
| Move, rotate, scale with handles | Pick **Move (W)**, **Rotate (E)** or **Scale (R)** in the strip on the left of the view, click a body, then drag a handle: arrows or squares to move along an axis or in a plane, rings to turn in 15° steps (outer ring turns in the view), cubes to stretch along the body's own axis (the centre scales evenly). Scaling carries attached points with the surface and keeps the mass. |
| Rotate 15° | **Shift+R** turns the selected body 15° about z; exact angles in the Properties panel |
| Rest on the ground | **G** |
| See where a tool can go | Pick any attachment or load tool: everything it can be put on flashes, the body under the mouse lights up and a dot marks the exact point. Loads only go on bodies that aren't fixed; after the first click of an attachment, that body (or the ground) stops flashing. **Esc** cancels. |
| Pin / weld | Pick the tool, click the joint point on one body, then click the other body (or the ground). The hinge axis points at you, rounded to the nearest world axis. |
| Spring / rope / rod | Pick the tool, click one end, then the other end |
| Force / torque / impulse | Pick the tool, click a point on a body |
| Edit anything | Select it in the view or the Scene list, change it in Properties |
| Make a load change over time | Select it. **Varies by: expression** takes any formula in `t`; **Shapes** fills in a step, ramp, pulse, sine, square wave, decaying oscillation or frequency sweep. **Varies by: table** uses time points: **Edit table / import CSV…** imports a CSV, TSV or text file (pick the time and value columns; times in ms or minutes are converted), pastes cells from a spreadsheet, or lets you type them. A table can hold one value per row (along Direction) or x, y, z (the whole vector), step or interpolate between points, repeat, and be scaled. A preview under the load shows it over time, with a line at the current simulation time. |
| Run | The bar under the view: **Run/Pause** (Space), **Step** (S), **Reset** (Ctrl+R), speed, the clock, and **Export CSV**. It shows whether you are editing, running or paused, and stays put when the plots are closed. Also in the **Simulate** menu. |
| Control things while running | Open **Variables** (beside the plots, or the button on the simulation bar). A **parameter** is a number with a slider you can drag while running; a **formula** is worked out every step, e.g. `error = target - Arm_pivot.angle`. Any field with an **ƒ** button in Properties (motor speed, torque or angle; spring rest length; rope or rod length) and every load magnitude can use them, along with readings of the simulation such as `Box1.vx` or `Hoist_rope.tension`. **Insert reading** lists every name. Variables are plotted and exported like everything else. The **Controlled crane** example slews its arm and winds its rope from two sliders. |
| React to what happens | **Variables › Rules › + Rule**: **When** a condition becomes true (e.g. `Test_rope.tension > rated_load` or `Box1.x > 2`), do one or more actions in order: **Set parameter** (to a number or formula), **Turn on / Turn off** a load or a pin's motor, **Break** an attachment (it stops holding anything and disappears), **Fire impulse**, **Pause**. A rule fires once, or every time its condition turns from false to true. Firings are listed under **Events** and marked on the plots; formulas can read `Rule1.count` and `Rule1.last`. Loads and motors have **On at start** so a rule can switch them on later. The **Rope load test** example pulls a rope until it fails at its rated load. |
| Move a support along a path | Select a body, tick **Driven: Follow a path**, and give **Move** (m) and **Turn** (°) as numbers or formulas in `t`, measured from where it starts (**Shapes** has shakes, sweeps, ground shaking, smooth moves and turns). The body then goes exactly there, whatever pushes on it, and carries whatever sits on or is attached to it, like a shake table, a moving base or a turntable. Untick **Drive rotation** to drive only its position. It keeps its mass, and the readout, the plots and `Table.drive_F` give the force the path needs. A driven body doesn't touch the ground or fixed bodies: it is the support. The **Shake table** example shakes a tall block and a hanging lamp; drag `amp` and `freq` to find where the block topples. |
| Drive a joint to an angle | Set a pin's **Motor** to **angle**: a servo that turns to the target (a number or formula, in degrees from where the run starts), with a stiffness, damping and torque limit. It reports STALLED when it can't reach the target within its limit. |
| See what a body can still do | Select it: **Can move** counts the independent ways it can move (out of 6) and names what holds or drives it. Speed and angle motor modes are greyed out on a pin whose turn something else already decides, and a scene with a drive that fights an attachment won't run; the message names the culprit. Torque mode, forces, springs and ropes are pushes, so they are always allowed. |
| Ground | Scene settings (click empty space): on or off, its size (a square centred on the origin; bodies past the edge fall off) and its friction. |
| Air drag | On by default: each body gets ½ ρ Cd A v², worked out every step from the direction it is moving. A is the body's silhouette seen along that direction, so only the faces meeting the flow count, each by how squarely it meets it; Cd blends those faces' coefficients by the area each contributes. Untick **Calculate from shape** on a body to type your own Cd. Air density is in the scene settings (0 for a vacuum). |
| Read results | Select an item while running to see its forces; tick quantities in Plots (units in brackets; the y axis shows the unit when every curve shares one); **Ctrl+E** exports CSV with units in the column headers |
| Undo, delete, duplicate | **Ctrl+Z / Ctrl+Y**, **Delete**, **Ctrl+D** |
| Look along an axis | Click **X**, **Y** or **Z** on the axes in the corner (the plain dots are −X, −Y, −Z); the bodies are re-centred. Drag the axes to orbit. **Home** resets the view. |
| Look from underneath | Orbit below the ground: it turns see-through (the grid fades) and clicks reach the bodies above |

**Formulas** use `t` (s), `dt` (the time step), math functions, variables, readings
(`<name>.<quantity>`; spaces in names become `_`), the shapes below, and helpers that remember
earlier steps: `integral(x)`, `derivative(x)`, `prev(x)`, `delay(x, seconds)`,
`smooth(x, seconds)` (a first-order filter) and `latch(on, off)`. A PID controller is one line:
`kp*error + ki*integral(error) + kd*derivative(error)`. Formula variables are worked out in the
order they need each other; a loop is an error unless one of them is wrapped in `prev(...)`.

Load magnitudes are formulas in `t`, for example `100*sin(2*pi*t)` or `50*(t>1)`, and may
use `step(t, t0)`, `ramp(t, t0, t1)`, `smoothstep(t, t0, t1)`, `pulse(t, t0, width)`,
`square(t, period)` and `triangle(t, period)`. A table holds its first value before its first
point and its last value after its last point (or starts again, with **Repeat**). The
**Cart push** example drives a cart with a force logged in `examples\data\push_profile.csv`;
a CSV exported from a run can be imported as a table too.
Arrows: blue loads, purple torques, orange joint reactions (force on the body named in the
readout). With arrow scale 0 they size themselves; the status bar shows the scale.

**Sign conventions.** Pin and weld readouts give the force and moment the joint applies to
the named body, with the moment taken about the joint point. Spring, rope and rod tension is
positive when pulling the ends together (a spring in compression reads negative).

## How it works

`scene.py` holds the editable model and JSON format. `simulation.py` compiles it to MuJoCo:

| Attachment | MuJoCo |
| --- | --- |
| pin | two `connect` constraints on the hinge axis (so closed loops like a four-bar work) |
| weld | `weld` constraint |
| spring | spatial tendon with stiffness, damping and rest length |
| rope | spatial tendon with an upper length limit (pulls only) |
| rod | spatial tendon held at fixed length by a `tendon` equality |

Constraints are made stiffer than MuJoCo's defaults, so joints don't visibly sag. Loads, drag
and motors are applied as external forces each step. Automatic drag coefficients come from
Hoerner's *Fluid-Dynamic Drag* for sharp-edged shapes: 0.47 for a sphere, 1.05 for a cube
face-on (1.17 for a thin plate, less for long blocks end-on), and for cylinders end-on or
side-on by length to diameter, blended by how much each face shows. Joint reactions are computed
from the solver's constraint forces via the constraint Jacobian.

A driven body is welded (or, position only, connected) to an invisible MuJoCo mocap
target that is moved along its path every step. The weld damps the body towards the
target's velocity, which MuJoCo takes as zero, so in steady motion the body would trail by
about two time constants × its speed; the target is aimed that far ahead, which keeps
tracking within hundredths of a millimetre. The body also starts already moving at the
path's speed. The force the path needs comes from the weld's constraint force, as for
joints.

Each step starts by measuring pin angles, then works out formula variables, then checks
rules (an action takes effect in the step its rule fires; Pause stops at that step), then loads,
motors and lengths that use them (spring rest lengths, rope ranges and rod equalities are
changed in the model as it runs). `freedom.py` decides what may be driven: every pin, weld and
fixed-length rod is a set of rows in MuJoCo's constraint Jacobian, and a drive (a speed or
angle motor, or a rod whose length follows a formula) is one more row. The drive is allowed
only if it raises the rank of the stacked rows, that is, if it controls a motion nothing else
already decides; taking out each attachment in turn names the ones in the way. A body's
"Can move" count is the rank of its part of the null space of those rows.

## Checks

```powershell
pytest                             # physics against hand calculations
ruff check src tests scripts
python scripts\check_ui_clipping.py  # opens the app at 3 window sizes; fails on any clipped text
python scripts\check_interaction.py  # clicks and drags in the real window: tools, handles, CSV import
python scripts\make_examples.py      # regenerate examples\*.json
```

The tests compare against textbook results: free fall, terminal velocity (damping and air
drag), drag coefficients and silhouette areas, one scene with springs in series and in
parallel, a rope, a rod, a pin, a weld, several forces, a torque and an impulse at once;
time tables (momentum = area under the force curve, steps, repeats, x/y/z tables, body
frame), CSV parsing (headers, ms times, semicolons, decimal commas, spreadsheet paste);
formulas (memory helpers, ordering, loops, mistakes), feedback through variables, servos,
winches and actuators, and the drive check (pins, welds, ropes, rods, a four-bar); rules
(a rope snapping at its limit, welds and pins letting go into free fall, switching loads and
motors, a bang-bang loop, impulses, mistakes); driven paths (tracking, the force a shake
table needs against m·A·ω² and its weight, friction carrying a box, a jolt-free start,
turns, position-only drives, conflicts with welds and pins, no fight with the ground); simple and
compound pendulum periods, spring static deflection, rope and rod tension, pin and cantilever
weld reactions (force and moment), motor speed, and that every example's joints hold together.

## Not yet

- Snapping to other bodies' faces; local-axis move and rotate handles (they use world axes).
- Air drag acts at each body's centre, with no aerodynamic moment and no spin drag (use
  angular damping), and no wind.
- Restitution (bounciness) and per-pair friction.
- Motors are controllers applied as an external torque; a very high gain or servo stiffness
  on a light body can go unstable (the app stops and says so).
- The drive check is made at the starting pose; a mechanism that locks up later (a rope
  going taut, links lining up) makes a motor stall at its torque limit instead.
- Bodies joined by an attachment that breaks still don't collide with each other (MuJoCo
  fixes which pairs may touch when the scene is built).
- Slider (prismatic) joints and gears.
- Paths are formulas; a path from a table of points (like load tables) is not there yet.
