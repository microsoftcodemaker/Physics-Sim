# Physics Sim

A 3D rigid-body physics sandbox for engineering-style analysis, written in Python.
Build a scene from boxes, cylinders and spheres, connect them with joints, ropes and
springs, apply loads, run it, and read the forces.

## Goals

**Scene editing**
- Place primitives (box, cylinder, sphere) by dragging them across a ground grid, with
  move and rotate handles and snapping to the grid and to faces.
- A property panel with exact values: position, orientation, size, mass, material,
  friction, restitution, and whether a body is fixed.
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
python -m physics_sim
```

## Status

Repository skeleton only; nothing is implemented yet.
