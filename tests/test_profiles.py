"""Loads that change with time: helpers, tables, CSV import, and their effect in a run."""

import math

import numpy as np
import pytest

from physics_sim.profiles import (
    PRESETS,
    TableError,
    build_table,
    check_table,
    parse_table_text,
    pulse,
    ramp,
    smoothstep,
    square,
    step,
    table_value,
    triangle,
)
from physics_sim.scene import Scene
from physics_sim.simulation import LoadSignal, SceneError, Simulation


def free_space() -> Scene:
    s = Scene()
    s.settings.ground = False
    s.settings.gravity = [0.0, 0.0, 0.0]
    s.settings.air_density = 0.0
    return s


def run(sim: Simulation, seconds: float) -> None:
    sim.step(round(seconds / sim.model.opt.timestep))


# ---------------------------------------------------------------------- helpers


def test_helpers():
    assert (step(0.9, 1), step(1.0, 1)) == (0.0, 1.0)
    assert [ramp(t, 1, 3) for t in (0, 2, 5)] == [0.0, 0.5, 1.0]
    assert smoothstep(2, 1, 3) == 0.5 and smoothstep(1.5, 1, 3) < ramp(1.5, 1, 3)
    assert [pulse(t, 1, 0.5) for t in (0.99, 1.0, 1.49, 1.5)] == [0, 1, 1, 0]
    assert [square(t, 2) for t in (0.5, 1.5, 2.5)] == [1, -1, 1]
    assert [triangle(t, 4) for t in (0, 1, 2, 3, 4)] == pytest.approx([0, 1, 0, -1, 0])


@pytest.mark.parametrize(("label", "expr"), PRESETS)
def test_every_preset_evaluates(label, expr):
    s = free_space()
    b = s.add_body("box")
    ld = s.add_load("force", b.id, magnitude=expr)
    signal = LoadSignal(ld)
    for t in np.linspace(0, 12, 50):
        assert math.isfinite(signal(float(t))[1]), label


# ----------------------------------------------------------------------- tables


TABLE = [[0.0, 0.0], [1.0, 10.0], [3.0, 10.0], [4.0, -5.0]]


def test_table_interpolation_hold_and_repeat():
    arr = check_table(TABLE)
    assert table_value(arr, -1.0)[0] == 0.0  # before the first point: first value
    assert table_value(arr, 0.5)[0] == 5.0
    assert table_value(arr, 3.5)[0] == 2.5
    assert table_value(arr, 9.0)[0] == -5.0  # after the last: last value
    assert table_value(arr, 0.5, "step")[0] == 0.0
    assert table_value(arr, 3.99, "step")[0] == 10.0
    assert table_value(arr, 4.5, repeat=True)[0] == 5.0  # plays again from t = 0
    assert table_value(arr, 8.5, repeat=True)[0] == 5.0


def test_bad_tables_are_explained():
    with pytest.raises(TableError, match="empty"):
        check_table([])
    with pytest.raises(TableError, match="row 3"):
        check_table([[0, 1], [1, 1], [1, 2]])
    with pytest.raises(TableError, match="t and x, y, z"):
        check_table([[0, 1, 2]])
    s = free_space()
    b = s.add_body("box")
    s.add_load("force", b.id, source="table", table=[])
    with pytest.raises(SceneError, match="Force1: the table is empty"):
        Simulation(s)


def test_parse_csv_with_header_and_extra_columns():
    text = "# rig log\ntime_ms,force_N,temp\n0,0,20\n500,25,20\n1000,50,21\n\n"
    names, rows = parse_table_text(text)
    assert names == ["time_ms", "force_N", "temp"]
    table = build_table(rows, time_col=0, value_cols=[1], time_scale=1e-3)
    assert table == [[0.0, 0.0], [0.5, 25.0], [1.0, 50.0]]


@pytest.mark.parametrize("text", [
    "t\tF\n0\t1,5\n1\t2,5\n",          # spreadsheet paste, decimal commas
    "t;F\n0;1,5\n1;2,5\n",              # semicolon CSV, decimal commas
    "0 1.5\n1 2.5\n",                   # space separated, no header
])
def test_parse_other_formats(text):
    _, rows = parse_table_text(text)
    assert build_table(rows, 0, [1]) == [[0.0, 1.5], [1.0, 2.5]]


def test_build_table_sorts_and_drops_gaps():
    rows = [[2, 4], [0, 1], [1, math.nan], [1.5, 3]]
    assert build_table(rows, 0, [1]) == [[0, 1], [1.5, 3], [2, 4]]


def test_csv_written_by_the_app_can_be_read_back(tmp_path):
    from physics_sim.simulation import Recorder

    s = free_space()
    b = s.add_body("box")
    s.add_load("force", b.id, magnitude="3*t")
    sim = Simulation(s)
    rec = Recorder(sim.channel_names(), sim.channel_units())
    for _ in range(5):
        sim.step(100)
        rec.add(sim.sample())
    rec.save_csv(tmp_path / "out.csv")
    names, rows = parse_table_text((tmp_path / "out.csv").read_text())
    table = build_table(rows, 0, [names.index("Force1 value [N]")])
    assert table[-1] == pytest.approx([0.5, 1.5])


# ----------------------------------------------------------------- in a run


def test_table_force_gives_its_impulse():
    """Momentum gained = area under the force curve: a 0-10-10-0 N trapezoid over 4 s."""
    s = free_space()
    b = s.add_body("box", mass=2.0)
    s.add_load("force", b.id, direction=[1, 0, 0], source="table",
               table=[[0, 0], [1, 10], [3, 10], [4, 0]])
    sim = Simulation(s)
    run(sim, 5.0)
    vx = sim.sample()[sim.channel_names().index("Box1 vx")]
    assert vx == pytest.approx(30.0 / 2.0, rel=1e-3)


def test_step_table_and_scale():
    s = free_space()
    b = s.add_body("box", mass=1.0)
    s.add_load("force", b.id, direction=[0, 1, 0], source="table", interpolation="step",
               table_scale=2.0, table=[[0, 1], [1, 3], [2, 0]])
    sim = Simulation(s)
    run(sim, 3.0)
    vy = sim.sample()[sim.channel_names().index("Box1 vy")]
    assert vy == pytest.approx(2.0 * (1 * 1 + 3 * 1), rel=1e-3)


def test_vector_table_sets_direction_too():
    s = free_space()
    b = s.add_body("sphere", mass=1.0)
    s.add_load("force", b.id, direction=[1, 0, 0], source="table",
               table=[[0, 0, 4, 0], [10, 0, 4, 0]])
    s.add_load("torque", b.id, source="table", table=[[0, 0, 0, 0.5]])
    sim = Simulation(s)
    run(sim, 1.0)
    names, row = sim.channel_names(), sim.sample()
    assert row[names.index("Sphere1 vy")] == pytest.approx(4.0, rel=1e-3)
    assert row[names.index("Sphere1 vx")] == pytest.approx(0.0, abs=1e-9)
    assert row[names.index("Force1 value")] == pytest.approx(4.0)
    assert row[names.index("Sphere1 wz")] > 0


def test_repeating_table_and_body_frame():
    s = free_space()
    b = s.add_body("box", mass=1.0, rotation=[0, 0, 90])  # body x points along world y
    s.add_load("force", b.id, direction=[1, 0, 0], frame="body", source="table",
               repeat=True, interpolation="step", table=[[0, 1], [0.5, -1], [1, 1]])
    sim = Simulation(s)
    run(sim, 2.0)  # two full +1/-1 cycles: no net momentum
    names, row = sim.channel_names(), sim.sample()
    assert row[names.index("Box1 vy")] == pytest.approx(0.0, abs=1e-2)
    run(sim, 0.5)  # half a cycle more: +1 N for 0.5 s
    row = sim.sample()
    assert row[names.index("Box1 vy")] == pytest.approx(0.5, abs=1e-2)
    assert row[names.index("Box1 vx")] == pytest.approx(0.0, abs=1e-6)


def test_expression_helper_in_a_run():
    s = free_space()
    b = s.add_body("box", mass=1.0)
    s.add_load("force", b.id, direction=[1, 0, 0], magnitude="6*pulse(t, 1, 0.5)")
    sim = Simulation(s)
    run(sim, 2.0)
    assert sim.sample()[sim.channel_names().index("Box1 vx")] == pytest.approx(3.0, rel=1e-2)
