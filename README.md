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

## Standalone Windows app

`scripts\build_exe.py` packages the app with PyInstaller so it runs without Python:

```powershell
pip install -e ".[package]"          # PyInstaller, once
python scripts\build_exe.py          # dist\Physics Sim\Physics Sim.exe
python scripts\build_exe.py --zip    # also dist\Physics-Sim-<version>-win64.zip to share
```

It builds a folder, `dist\Physics Sim\`: `Physics Sim.exe` and an `_internal\` folder holding
Python, Qt, VTK, MuJoCo (its DLL and plugins) and the examples. Copy or zip the whole folder;
the exe alone won't start. A folder rather than one self-extracting exe starts in a few
seconds instead of unpacking ~500 MB each time, and it is what MSIX packaging wraps. The exe
gets the app logo as its icon and the version from `pyproject.toml` (as four numbers,
`0.1.0.0`). The build recipe is `packaging\physics_sim.spec`.

After building, the script starts the new exe from an unrelated folder with no Python on the
PATH, opens the workshop demo, runs it for 30 frames, saves `dist\smoke_test.png` and checks
the exe reports back (`--no-test` skips this; `--test-only` checks the last build again). The app does that only when the environment
variable `PHYSICS_SIM_SMOKE_TEST` names a report file.

An installed copy can't write next to its exe, so MuJoCo's warnings (`MUJOCO_LOG.TXT` in the
current folder when run from Python before) go to `%LOCALAPPDATA%\Physics Sim\mujoco_log.txt`.
The app writes nothing else of its own: scenes and CSVs go wherever you save them.

**Towards MSIX / the Microsoft Store (Visual Studio).** Add a *Windows Application Packaging
Project* to a solution, include the whole `dist\Physics Sim\` folder in it (Content, Copy if
newer), and set `Physics Sim.exe` as the entry point (Package.appxmanifest: Executable
`Physics Sim\Physics Sim.exe`, EntryPoint `Windows.FullTrustApplication`, capability
`runFullTrust`). Generate the tile and Store logos with the manifest's Visual Assets → Asset
Generator from `dist\Physics-Sim-logo-1024.png`. Then Publish → Create App Packages
associates it with the app name reserved in Partner Center, which signs the Store upload. The
packaged app needs OpenGL 3.2 (VTK), so it runs on real or virtual GPUs but not in a bare
Windows Sandbox without graphics drivers.

**Licences.** The build copies the licence files of every package in the bundle (found from
PyInstaller's module list), and Python's, into `dist\Physics Sim\licenses\`, with
`THIRD_PARTY_NOTICES.txt` listing each package, its version and licence. PySide6 (Qt) is
LGPL-3.0: it ships as separate DLLs in `_internal\`, which the LGPL allows, but its wheels carry
only a "Qt-Commercial" reference file, not the LGPL text. Before a Store release, put
`LGPL-3.0.txt` and `GPL-3.0.txt` (from gnu.org/licenses) in `packaging\licenses\`: the build
copies that folder into `licenses\extra\`, and an About-box line pointing there would finish it.

## Using it

| To | Do |
| --- | --- |
| Add a body | **+ Box / + Cylinder / + Sphere** in the toolbar |
| Move a body | With **Select (Q)**, drag it (snaps to the grid); **Shift**+drag moves it up and down. Hold **Alt** to stop snapping. |
| Move, rotate, scale with handles | Pick **Move (W)**, **Rotate (E)** or **Scale (R)** in the strip on the left of the view, click a body, then drag a handle: arrows or squares to move along an axis or in a plane, rings to turn in 15° steps (outer ring turns in the view), cubes to stretch along the body's own axis (the centre scales evenly). Scaling carries attached points with the surface and keeps the mass. |
| Rotate 15° | **Shift+R** turns the selected body 15° about z; exact angles in the Properties panel |
| Rest on the ground | **G** |
| See where a tool can go | Pick any attachment or load tool: everything it can be put on flashes, the body under the mouse lights up and a dot marks the exact point. Loads only go on bodies that aren't fixed; after the first click of an attachment, that body (or the ground) stops flashing. **Esc** cancels. |
| Place at exact points | While an attachment or load tool is active, small dots mark each body's named points: a box's face centres, edge middles, corners and centre; a cylinder's end centres, axis centre, 8 points round each rim and 8 round the middle; a sphere's centre and 6 poles. Within 10 px of one the cursor snaps to it and a label names it; the point is stored exactly (a box's top face centre is exactly (0, 0, h/2)). Hold **Alt** to place anywhere on the surface. In Properties each anchor shows its point's name (or "custom") and can be moved to another; **Snap together** moves body B, keeping its rotation, so its point meets body A's (not for fixed or driven bodies). |
| Slider | **Slider** tool: click the point on the rail body (or the ground), then the body that slides. It slides along the axis pointing at you (change **Slide axis** in Properties) and can't turn relative to the rail. Optional linear motor: **speed** (m/s), **force** (N) or **position** (a servo, m from the start), with formula fields, a force limit, stall detection and on/off by rules, like pin motors. Readings: `Slider1.position`, `.speed`, `.force` (motor), `.Fx`…`.M`. |
| Gears, belts, rack and pinion | **Coupling** tool: click a pin or slider (the flashing dots), then the joint it drives. Joint B then moves **ratio** × joint A, both from the start: pin angles in radians, slider travel in metres. Gears mesh the opposite way (ratio −teeth A ÷ teeth B, default −1), a belt the same way (positive), a rack and pinion in m per radian (the pinion's radius, default 0.05). Exact: no backlash or slip. Readings `Gear1.load_a` and `.load_b`: what it applies to each joint (N·m on a pin, N on a slider). A rule can **Break** it (stripped teeth, a snapped belt). The conflict check treats it as one more constraint: a coupling between two joints that are both driven, or one that would lock a mechanism, is refused. |
| Import a mesh | **File → Import mesh (STL, OBJ)…** (Ctrl+I): pick the file, then its **units** (m, cm, mm, in, ft; guessed from its size), a **scale** and a **density**. It becomes a body centred on its centroid, resting on the ground, with the mass of that density and its inertia worked out exactly from the closed surface (the convex hull's if the surface isn't closed). It collides with its convex hull; tick **Split into convex pieces** (needs `pip install coacd`) so a cup or channel can hold things. Air drag uses its own silhouette. Snap points: its centre, and the corners and face centres of its hull (at most 240). Meshes can't be scaled after import or grouped. |
| Workshop demo | **File → Open** `examples\workshop.json`: a pinion turns a gear 2:1 that drives a rack between end stops; a servo trolley carries a compound hook swinging on a ball joint; a sprung arm is kicked by a rule against its stops; three balls bounce with e = 0.9, 0.6, 0.3 and a ball with rolling friction rolls to a stop. Drag `drive` past 2.8 rad/s and the Overspeed rule sets it back. Runs in real time. |
| Compound bodies | **Edit → Group bodies…** (Ctrl+G): tick bodies to join into one rigid body. Its mass and inertia are its parts' added up exactly, about their combined centre of mass (the group's position); it is one MuJoCo body with a shape per part, so attachments, loads, air drag, paths, snap points and the conflict check all treat it as one body. Each part keeps its own friction, bounce and colour. Attachments and loads on a part move onto the group at the same point; attachments between two parts go. **Ungroup** (in Properties, or Ctrl+Shift+G) splits it where it is now, putting each attachment and load on the part nearest it. Air drag uses the box round all its parts. A group can't be scaled: ungroup to resize a part. |
| Contact materials | Per body: **Bounce e** (restitution, 0–0.99: it leaves a contact at e × the speed it hit at, so it bounces to e² of its drop; 0 is the usual dead contact; two bouncy bodies use the average) and **Rolling friction** (m: resists rolling with that × the contact force). In scene settings, **+ Friction for a pair** sets μ between two particular bodies, or a body and the ground, instead of the larger of their own two. |
| Joint springs and damping | On a pin: **Torsion spring** (N·m/rad), **Rest angle** (°, ƒ) and **Joint damping** (N·m·s/rad); on a slider: **Spring** (N/m), **Rest position** (m, ƒ) and damping (N·s/m). It pushes the joint back to its rest from the start: −k (angle − rest) − c × speed. A formula rest moves it while running. Reading `Pin1.spring`. Springs only push, so the conflict check leaves them out. |
| End stops | On a pin, tick **Min angle** / **Max angle** (° from the start); on a slider, **Min travel** / **Max travel** (m). A stop pushes only at the end, like a rope going taut, and the conflict check ignores stops as it ignores ropes. Selected, a pin shows its allowed range as an arc and a slider shows bars across the rail. Readings `Pin1.limit` (N·m, or N for a slider; + away from the low stop) and `Pin1.at_limit` (1 against a stop), usable in rules such as `Pin1.at_limit > 0.5`. |
| Ball joint | **Ball** tool: click the joint's centre on one body (or the ground), then the other body. The bodies stay together at that point and turn every way about it, like a hip or a trailer hitch. No motor. Drawn as a ball in a socket; readings `Ball1.Fx`…`.F`. |
| Pin / weld | Pick the tool, click the joint point on one body, then click the other body (or the ground). The hinge axis points at you, rounded to the nearest world axis. |
| Spring / rope / rod | Pick the tool, click one end, then the other end |
| Force / torque / impulse | Pick the tool, click a point on a body |
| Edit anything | Select it in the view or the Scene list, change it in Properties |
| Make a load change over time | Select it. **Varies by: expression** takes any formula in `t`; **Shapes** fills in a step, ramp, pulse, sine, square wave, decaying oscillation or frequency sweep. **Varies by: table** uses time points: **Edit table / import CSV…** imports a CSV, TSV or text file (pick the time and value columns; times in ms or minutes are converted), pastes cells from a spreadsheet, or lets you type them. A table can hold one value per row (along Direction) or x, y, z (the whole vector), step or interpolate between points, repeat, and be scaled. A preview under the load shows it over time, with a line at the current simulation time. |
| Run | The bar under the view: **Run/Pause** (Space), **Step** (S), **Reset** (Ctrl+R), speed, the clock, and **Export CSV**. It shows whether you are editing, running or paused, and stays put when the plots are closed. Also in the **Simulate** menu. |
| Control things while running | Open **Variables** (beside the plots, or the button on the simulation bar). A **parameter** is a number with a slider you can drag while running; a **formula** is worked out every step, e.g. `error = target - Arm_pivot.angle`. Any field with an **ƒ** button in Properties (a body's mass; motor speed, torque or angle; spring rest length; rope or rod length) and every load magnitude can use them, along with readings of the simulation such as `Box1.vx` or `Hoist_rope.tension`. **Insert reading** lists every name. Variables are plotted and exported like everything else. The **Controlled crane** example slews its arm and winds its rope from two sliders. |
| Let a mass change | Select a body and press **ƒ** beside **Mass**: give a formula in kg, e.g. `m_load` (a parameter, so its slider or a rule's **Set parameter** changes the mass while running), `5 - 0.2*t` (fuel burning) or `2 + integral(flow)` (a filling bucket). It is worked out every step; the inertia changes with it, the shape staying the same. The mass gained or lost moves with the body, so it gives no push of its own (a rocket's thrust is a separate force). Reading `Box1.mass` works for every body; one with a formula also gets a **mass** line in the readout and a plot/CSV channel. Readings count as 0 in the editor, so a mass that uses them is built with its last value and set properly from the first step. A mass that reaches 0 kg stops the run with a message. Bodies whose mass follows a formula can't be grouped. |
| React to what happens | **Variables › Rules › + Rule**: **When** a condition becomes true (e.g. `Test_rope.tension > rated_load` or `Box1.x > 2`), do one or more actions in order: **Set parameter** (to a number or formula), **Turn on / Turn off** a load or a pin's motor, **Break** an attachment (it stops holding anything and disappears), **Fire impulse**, **Pause**. A rule fires once, or every time its condition turns from false to true. Firings are listed under **Events** and marked on the plots; formulas can read `Rule1.count` and `Rule1.last`. Loads and motors have **On at start** so a rule can switch them on later. The **Rope load test** example pulls a rope until it fails at its rated load. |
| Move a support along a path | Select a body, tick **Driven: Follow a path**, and give **Move** (m) and **Turn** (°) as numbers or formulas in `t`, measured from where it starts (**Shapes** has shakes, sweeps, ground shaking, smooth moves and turns). The body then goes exactly there, whatever pushes on it, and carries whatever sits on or is attached to it, like a shake table, a moving base or a turntable. Untick **Drive rotation** to drive only its position. It keeps its mass, and the readout, the plots and `Table.drive_F` give the force the path needs. A driven body doesn't touch the ground or fixed bodies: it is the support. The **Shake table** example shakes a tall block and a hanging lamp; drag `amp` and `freq` to find where the block topples. |
| Drive a joint to an angle | Set a pin's **Motor** to **angle**: a servo that turns to the target (a number or formula, in degrees from where the run starts), with a stiffness, damping and torque limit. It reports STALLED when it can't reach the target within its limit. |
| See what a body can still do | Select it: **Can move** counts the independent ways it can move (out of 6) and names what holds or drives it. Speed and angle motor modes are greyed out on a pin whose turn something else already decides, and a scene with a drive that fights an attachment won't run; the message names the culprit. Torque mode, forces, springs and ropes are pushes, so they are always allowed. |
| Ground | Scene settings (click empty space): on or off, its size (a square centred on the origin; bodies past the edge fall off) and its friction. |
| Air drag | On by default: each body gets ½ ρ Cd A v², worked out every step from the direction it is moving. A is the body's silhouette seen along that direction, so only the faces meeting the flow count, each by how squarely it meets it; Cd blends those faces' coefficients by the area each contributes. Untick **Calculate from shape** on a body to type your own Cd. Air density is in the scene settings (0 for a vacuum). |
| Read results | Select an item while running to see its forces; tick quantities in Plots (units in brackets; the y axis shows the unit when every curve shares one); **Ctrl+E** exports CSV with units in the column headers. Plots sorts the quantities into drop-downs: one per body, joint, coupling or load (and **Variables**), each body split into **Position**, **Rotation** (rx, ry, rz in °), **Velocity**, **Angular velocity**, **Forces** and **Mass**, a joint into **Forces**, **Motion** and **Motor**. A closed drop-down says how many of its quantities are plotted; ones you open stay open between runs. Typing in the filter opens every drop-down holding a match (it searches section names too, so `rotation` lists every angle). |
| Undo, delete, duplicate | **Ctrl+Z / Ctrl+Y**, **Delete**, **Ctrl+D** |
| Move the view | **Left-drag** on empty space orbits; **right-drag** (or middle-drag) pans, with the scene following the cursor; the **wheel** zooms. A right click without dragging does nothing. |
| Look along an axis | Click **X**, **Y** or **Z** on the axes in the corner (the plain dots are −X, −Y, −Z); the bodies are re-centred. Drag the axes to orbit. **Home** resets the view. **F** (View → Centre on selection) centres the view on the selected item and fits it, keeping the direction you look from; with nothing selected it fits every body. |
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
readout). A weld between two bodies shows as a seam ringing the smaller body where it meets the
other; a weld to the ground shows as the engineering fixed-support symbol (a hatched bar) on
the ground under it. Selecting a weld outlines the bodies it locks together and draws a dashed
line between their centres. A pin shows as an axle through both bodies with a disc where it
leaves each and a dot at its anchor; selected, it shows a curved arrow for its positive
(right-handed) turn and the distance from the anchor to each body's centre of mass. A pin is
an exact hinge: it has no shape, the bodies it joins don't collide with each other, and only
where its anchor is on each body matters. With arrow scale 0 they size themselves; the status bar shows the scale.

**Sign conventions.** Pin and weld readouts give the force and moment the joint applies to
the named body, with the moment taken about the joint point. Spring, rope and rod tension is
positive when pulling the ends together (a spring in compression reads negative).

## How it works

`scene.py` holds the editable model and JSON format. `simulation.py` compiles it to MuJoCo:

| Attachment | MuJoCo |
| --- | --- |
| pin | two `connect` constraints on the hinge axis (so closed loops like a four-bar work) |
| ball | one `connect` constraint at the anchor |
| mesh | an inline MuJoCo `<mesh>` asset (`inertia="exact"` for a closed surface) and a mesh geom with the body's mass; MuJoCo collides with its convex hull. Volume, centroid and inertia come from the divergence theorem (a signed tetrahedron per triangle). Convex pieces from CoACD become one geom each, sharing the mass by volume. |
| group | one body with a geom per part (each with its own mass, pose and surface); MuJoCo works out the combined inertia from them, which the tests check against the parallel-axis sum |
| contact materials | A bouncy contact is an explicit MuJoCo `<pair>` (the automatic contact between those two is excluded) with the direct `solref` form (−stiffness −damping, per unit mass), lasting about 20 time steps. A linear spring-damper contact that can only push lets go early, so it bounces higher than the textbook exp(−πζ/√(1−ζ²)); the damping ratio for each e is found by solving that contact once and bisecting. Pair friction uses `<pair>` too. Friction cones are elliptic: MuJoCo's default pyramidal cones made rolling friction 7 % weak. |
| joint spring | MuJoCo's own joint `stiffness`, `springref` and `damping` on the joint's carriage (a sprung pin is built on one); `implicitfast` integrates the damping implicitly, so stiff dampers stay stable. A formula rest sets `qpos_spring` every step. |
| coupling | a MuJoCo `joint` equality between the two joints' carriages: joint B = ratio × joint A. A pin in a coupling is built on a carriage like a pin with end stops. Carriage welds and couplings use a stiffer `solimp` (0.9999), since MuJoCo softens constraints in proportion to how light the bodies are. |
| pin with end stops | like a slider: a hidden carriage on a limited `hinge` joint fixed to body A, body B welded to it, so MuJoCo's own one-sided joint limits act. The carriage gets 0.1 % of B's mass and of B's inertia about the axis (much less and the weld and stop give way). |
| slider | a hidden carriage body on a `slide` joint fixed to body A (or the ground), with body B welded to it. MuJoCo has no slider equality, so this keeps B's free joint (and the conflict check, readouts and drives) as they are; the carriage is 0.1 % of B's mass with its weight cancelled, which makes motion along the slide 0.1 % slow. A lighter carriage would be more exact, but MuJoCo softens a weld to a very light body. |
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
motors, lengths and masses that use them (spring rest lengths, rope ranges and rod equalities are
changed in the model as it runs). A mass that follows a formula is built with its value at the
start and then set in MuJoCo's `body_mass` each step it changes, with `body_inertia` scaled by
the same ratio; `mj_setConst` (on a scratch copy of the state) then works out again what MuJoCo
derives from masses when it builds a model: the mass matrix it keeps for free bodies
(`dof_M0`, without which a new mass wouldn't change the motion at all) and the weights that set
how stiff constraints are. `freedom.py` decides what may be driven: every pin, weld and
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
python scripts\check_interaction.py  # clicks and drags in the real window: tools, handles, CSV import, panning
python scripts\make_examples.py      # regenerate examples\*.json
python scripts\build_exe.py          # the standalone app (see below); also starts and checks it
```

`tests\test_examples.py` loads every scene in `examples\` and runs it for a second, so
scene files stay backwards compatible; `tests\test_snap.py` checks named snap points on each shape (rotated and scaled too) and that Snap together meets within 1e-9 m. The other tests compare against textbook results: free fall, terminal velocity (damping and air
drag), drag coefficients and silhouette areas, one scene with springs in series and in
parallel, a rope, a rod, a pin, a weld, several forces, a torque and an impulse at once;
time tables (momentum = area under the force curve, steps, repeats, x/y/z tables, body
frame), CSV parsing (headers, ms times, semicolons, decimal commas, spreadsheet paste);
formulas (memory helpers, ordering, loops, mistakes), feedback through variables, servos,
winches and actuators, and the drive check (pins, welds, ropes, rods, a four-bar); rules
(a rope snapping at its limit, welds and pins letting go into free fall, switching loads and
motors, a bang-bang loop, impulses, mistakes); imported meshes (units and density giving the mass, inertia exactly the box formula and
MuJoCo's, a concave L's volume and centroid, resting at half its height, drag from its
silhouette, snap points at its corners); compound bodies (mass and inertia against the parallel-axis sum and MuJoCo's own,
spinning at τ/I, a grouped compound pendulum's period, loads and attachments moved on grouping
and back on ungrouping, one body to the conflict check); speed-ups (precomputed and batched drag, quaternion pin angles and the recorder array give
the same numbers as before; drag follows the body's simulated rotation); contact materials (bounce heights e²·h for e = 0.3–0.95 from 0.2, 1 and 3 m,
the same for any mass, rolling friction slowing a ball at μr·g/(1.4 r), friction the larger of
two unless a pair sets it); joint springs (a slider oscillating at 2π√(m/k), a torsion spring at 2π√(I/k),
damping decaying by the log decrement, a vertical slider sagging m·g/k and following a formula
rest); couplings (a gear pair turning at −r, a belt at +r, a rack moving r per radian,
the torque passed to the driven gear against I₂·α₂, a coupling between two driven joints or
one that locks a mechanism refused, stripping by a rule); end stops (an arm held at its max angle by m·g·(L/2)·cosθ, stops
that act only at the end, a slider held on an incline by m·g·sinθ, a motor pushing into a stop,
rules watching `at_limit`); ball joints (a pendulum through the bottom at √(2gL)
with 3mg in the joint, a conical pendulum holding its cone, spinning freely about its centre,
conflicts, rules); sliders (g·sinθ down an incline, holding a body
up and square, force, speed and position motors, stalling, two bodies pushed apart with
momentum kept, conflicts, rules); driven paths (tracking, the force a shake
table needs against m·A·ω² and its weight, friction carrying a box, a jolt-free start,
turns, position-only drives, conflicts with welds and pins, no fight with the ground); masses
that follow formulas (a body gaining mass under a steady push reaching (F/k)·ln(1 + kt/m₀),
a spring's sag m·g/k following a parameter a rule doubles, spin-up at τ/I as I scales with the
mass, a pendulum staying on its pin as its bar grows tenfold, the reading, plot channel and
saving, a mass reaching 0 stopping the run); recorded channels (each in its owner's
drop-down section, the rotation channels reading back a placed body's angles and a body
spun at 1 rad/s reaching 28.648° after 0.5 s); simple and
compound pendulum periods, spring static deflection, rope and rod tension, pin and cantilever
weld reactions (force and moment), motor speed, and that every example's joints hold together.

### Speed

A frame at 60 fps has 16.7 ms. Each frame runs about 17 MuJoCo steps (1 ms each), with the
app's own forces, motors and formulas worked out before every step, then draws once. What
keeps that inside the frame without changing any result:

- Air drag for every body is worked out at once with array arithmetic, from each body's
  drag coefficient and area precomputed as sums over its faces (the same values, checked to
  1e-12 in `tests\test_speedups.py`).
- Pin angles come from body quaternions in plain arithmetic (the same angle as the matrix
  formula, to 1e-12 rad).
- Recordings are kept in an array that grows by doubling, so plotting a long run doesn't
  rebuild it; plots draw about one point per pixel, keeping each pixel's highs and lows.
- A pin's axle is intersected with its bodies once per run; its guides are placed only while
  it is selected; the readout panel measures its text only when a line gets longer.
- Multi-sample anti-aliasing instead of super-sampling (which drew 4× the pixels).
- While running, each frame simulates the wall time since the last one (in the same 1 ms
  steps), so a heavy scene draws fewer frames per second but keeps to real time; "slow"
  shows only when the physics alone can't keep up. The text panels (readout, clock,
  variables, rules) refresh 10 times a second; the 3D view every frame.
- A rule watching an end stop reads only that joint's limit rows, and none at all when
  MuJoCo reports no active limits.
- The axes in the corner turn only when the view turns. VTK's widget re-oriented itself
  before every render, which made VTK rebuild its geometry: 2.5 ms of a 4.5 ms render. A
  render of the workshop now takes 2.0 ms.
- One render per frame: pyvista's own refresh (5 times a second, on top of every frame's
  render) is paused while running, and rebuilding the view (pressing Run, every edit) renders
  once at the end instead of once per object added (45 renders on Run in the workshop, now 4).
- Air drag reads each body's velocity and works out its box areas with fewer, larger array
  operations (bit-for-bit the same results on every example).
- A mass that follows a formula costs nothing in a step where it doesn't change; when it
  changes every step, MuJoCo's constants are worked out again each step (about 0.08 ms on
  the workshop).
- Each recorded frame also stores every body's rotation angles (rx, ry, rz) for the Plots
  panel: about 4 µs a body, once a frame, not every step (0.04 ms a frame on the workshop,
  measured against the version before).

Measured on the four-bar example after a minute's run with three curves plotted: 16.8 ms a
frame with spikes to 36 ms before, 9.3 ms (worst 11.9 ms) after.
The workshop example, running, in runs alternating with the version before the axes and
render changes: 38–40 fps before, 51–54 fps after, both at 100 % of real time.

### Stated tolerances

`tests\test_contact.py` checks contact against textbook results; the tolerances below are
what the tests allow, with the error measured when they were written in brackets.

| Case | Hand result | Tolerance (measured) |
| --- | --- | --- |
| Block sliding down an incline above tan⁻¹μ | ½ g (sinθ − μ cosθ) t² | ±0.5 % (≤ 0.23 %) |
| Block holding below tan⁻¹μ | stays | < 3 mm in 1 s (1.2 mm: soft contact settles and creeps) |
| Sliding block's lean onto its front edge | none | < 2° (≤ 1.5°) |
| Sphere / cylinder rolling down an incline | 5/7 and 2/3 g sinθ | ±0.2 % (≤ 0.05 %) |
| Tall block, w/h = 0.2, high friction | tips past 11.31° | stands at 10.5°, falls at 12° |
| Flat block, w/h = 4, μ = 0.3 | slides past 16.7°, never tips | still at 15°, slides at 20°, tilt < 0.5° |
| Stack of six 0.2 m boxes | stands | no sideways drift; settles < 6 mm (3.2 mm) |
| Bounce with restitution e | e² × drop height | e within ±0.04, ±0.02 from e = 0.5 (≤ 0.03) |
| Ball with rolling friction μr | stops in v² / (2 μr g / 1.4 r) | ±2.5 % (1.5 %: soft at low speed) |
| Slider, pin with stops or in a coupling | exact joint | 0.1 % extra inertia (the hidden carriage), sized from the start mass |
| Mass following a formula, steady push | v = (F/k)·ln(1 + kt/m₀) | ±0.2 % (0.02 %; the mass is set at the start of each 1 ms step) |

## Not yet

- Snapping to other bodies' faces; local-axis move and rotate handles (they use world axes).
- Air drag acts at each body's centre, with no aerodynamic moment and no spin drag (use
  angular damping), and no wind.
- Motors are controllers applied as an external torque; a very high gain or servo stiffness
  on a light body can go unstable (the app stops and says so).
- The drive check is made at the starting pose; a mechanism that locks up later (a rope
  going taut, links lining up) makes a motor stall at its torque limit instead.
- Bodies joined by an attachment that breaks still don't collide with each other (MuJoCo
  fixes which pairs may touch when the scene is built).
- Imported meshes collide with their convex hull unless split with CoACD (not installed
  by default: `pip install coacd`); they can't be resized after import or grouped.
- Measured restitution is within ±0.04 of e (±0.02 from e = 0.5 up) for drops of 0.2–3 m:
  the contact takes a few time steps, and gravity acts during it.
- Paths are formulas; a path from a table of points (like load tables) is not there yet.
