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
| Move a body | Drag it (snaps to the grid). **Shift**+drag moves it up and down; hold **Alt** to stop snapping. |
| Rotate | **R** turns the selected body 15° about z; exact angles in the Properties panel |
| Rest on the ground | **G** |
| Pin / weld | Pick the tool, click the joint point on one body, then click the other body (or the ground). The hinge axis points at you, rounded to the nearest world axis. |
| Spring / rope / rod | Pick the tool, click one end, then the other end |
| Force / torque / impulse | Pick the tool, click a point on a body |
| Edit anything | Select it in the view or the Scene list, change it in Properties |
| Run | **Space** runs and pauses, **S** steps one frame, **Ctrl+R** stops and returns to editing |
| Read results | Select an item while running to see its forces; tick quantities in Plots; **Ctrl+E** exports CSV |
| Undo, delete, duplicate | **Ctrl+Z / Ctrl+Y**, **Delete**, **Ctrl+D** |
| Look along an axis | Click **X**, **Y** or **Z** on the axes in the corner (the plain dots are −X, −Y, −Z); the bodies are re-centred. Drag the axes to orbit. **Home** resets the view. |
| Look from underneath | Orbit below the ground: it turns see-through (the grid fades) and clicks reach the bodies above |

Load magnitudes are expressions in `t`, for example `100*sin(2*pi*t)` or `50*(t>1)`.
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
and motors are applied as external forces each step. Joint reactions are computed
from the solver's constraint forces via the constraint Jacobian.

## Checks

```powershell
pytest                             # physics against hand calculations
ruff check src tests scripts
python scripts\check_ui_clipping.py  # opens the app at 3 window sizes; fails on any clipped text
python scripts\make_examples.py      # regenerate examples\*.json
```

The tests compare against textbook results: free fall, terminal velocity, simple and
compound pendulum periods, spring static deflection, rope and rod tension, pin and cantilever
weld reactions (force and moment), motor speed, and that every example's joints hold together.

## Not yet

- Move/rotate handles in the view (use drag, **R** and the Properties panel), and snapping
  to other bodies' faces.
- Restitution (bounciness) and per-pair friction.
- Prismatic (slider) joints and gears.
- Motors are a proportional speed controller applied as an external torque; a very high
  gain on a light body can go unstable (the app stops and says so).
