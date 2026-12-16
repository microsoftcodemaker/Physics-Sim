"""Loads that change with time: expression helpers, ready-made shapes, and tables.

A load's size over time comes either from an expression in ``t`` (seconds), which may
use the helpers below, or from a table of points read from CSV or pasted from a
spreadsheet. A table has rows ``[t, value]`` (the value scales the load's direction)
or ``[t, x, y, z]`` (the whole vector, in the load's frame).
"""

from __future__ import annotations

import csv
import math

import numpy as np

INTERPOLATIONS = ("linear", "step")
TIME_UNITS = {"s": 1.0, "ms": 1e-3, "min": 60.0}


class TableError(ValueError):
    """A table or CSV file that cannot be used as a load profile."""


# ------------------------------------------------------------- expression helpers


def step(t: float, t0: float = 0.0) -> float:
    """0 before t0, 1 from t0 on."""
    return 1.0 if t >= t0 else 0.0


def ramp(t: float, t0: float, t1: float) -> float:
    """0 before t0, rising in a straight line to 1 at t1, then 1."""
    if t1 <= t0:
        return step(t, t0)
    return min(1.0, max(0.0, (t - t0) / (t1 - t0)))


def smoothstep(t: float, t0: float, t1: float) -> float:
    """Like ramp, but starting and ending gently (no jerk at either end)."""
    x = ramp(t, t0, t1)
    return x * x * (3 - 2 * x)


def pulse(t: float, t0: float, width: float) -> float:
    """1 from t0 for width seconds, else 0."""
    return 1.0 if t0 <= t < t0 + width else 0.0


def square(t: float, period: float, duty: float = 0.5) -> float:
    """+1 for the first duty fraction of each period, then -1."""
    if period <= 0:
        return 1.0
    return 1.0 if (t % period) < duty * period else -1.0


def triangle(t: float, period: float) -> float:
    """A triangle wave between -1 and +1, starting at 0 and rising."""
    if period <= 0:
        return 0.0
    x = (t / period + 0.25) % 1.0
    return 4 * x - 1 if x < 0.5 else 3 - 4 * x


def clamp(x: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, x))


HELPERS = {
    "step": step, "ramp": ramp, "smoothstep": smoothstep, "pulse": pulse,
    "square": square, "triangle": triangle, "clamp": clamp,
}

# (menu label, expression). The amplitude is 10 so it is easy to change.
PRESETS = (
    ("Constant", "10"),
    ("Switch on at 1 s", "10*step(t, 1)"),
    ("Ramp up over 0–2 s, then hold", "10*ramp(t, 0, 2)"),
    ("Smooth ramp over 0–2 s", "10*smoothstep(t, 0, 2)"),
    ("Pulse 0.2 s long at 1 s", "10*pulse(t, 1, 0.2)"),
    ("Sine, 2 Hz", "10*sin(2*pi*2*t)"),
    ("Square wave, 1 s period", "10*square(t, 1)"),
    ("Triangle wave, 1 s period", "10*triangle(t, 1)"),
    ("Decaying oscillation, 3 Hz", "10*exp(-t)*sin(2*pi*3*t)"),
    ("Sweep 0.5 → 5 Hz over 10 s", "10*sin(2*pi*(0.5*t + 0.225*t**2))"),
    ("On for 2 s, off for 1 s, repeating", "10*(t % 3 < 2)"),
)


# ------------------------------------------------------------------------ tables


def check_table(table) -> np.ndarray:
    """The table as an array, or TableError saying what is wrong with it."""
    if not table:
        raise TableError("the table is empty")
    widths = {len(r) for r in table}
    if len(widths) != 1 or widths.pop() not in (2, 4):
        raise TableError("each row needs t and one value, or t and x, y, z")
    arr = np.asarray(table, float)
    if not np.all(np.isfinite(arr)):
        raise TableError("the table has empty or non-numeric cells")
    bad = np.nonzero(np.diff(arr[:, 0]) <= 0)[0]
    if bad.size:
        i = int(bad[0])
        raise TableError(f"times must increase: row {i + 2} (t = {arr[i + 1, 0]:g}) "
                         f"is not after row {i + 1} (t = {arr[i, 0]:g})")
    return arr


def table_value(arr: np.ndarray, t: float, interpolation: str = "linear",
                repeat: bool = False) -> np.ndarray:
    """The table's value columns at time t.

    Before the first point the first value holds; after the last point the last value
    holds, unless repeat is on, when the table plays again from its first point.
    """
    ts, vals = arr[:, 0], arr[:, 1:]
    if repeat and len(ts) > 1 and t > ts[-1]:
        period = ts[-1] - ts[0]
        t = ts[0] + (t - ts[0]) % period
    if interpolation == "step":
        i = max(0, int(np.searchsorted(ts, t, side="right")) - 1)
        return vals[i].copy()
    return np.array([np.interp(t, ts, vals[:, j]) for j in range(vals.shape[1])])


# ---------------------------------------------------------------------- CSV text


def _delimiter(lines: list[str]) -> str | None:
    sample = "\n".join(lines[:20])
    for d in ("\t", ";", ","):
        if d in sample:
            return d
    return None  # spaces


def _cells(line: str, delim: str | None) -> list[str]:
    if delim is None:
        return line.split()
    return next(csv.reader([line], delimiter=delim))


def _number(cell: str, decimal_comma: bool) -> float:
    cell = cell.strip()
    if decimal_comma:
        cell = cell.replace(",", ".")
    return float(cell) if cell else math.nan


def parse_table_text(text: str) -> tuple[list[str], list[list[float]]]:
    """Columns' names and numeric rows from CSV, TSV or space-separated text.

    Lines before the first all-numeric line are headings (the last one names the
    columns); non-numeric lines later on are skipped. Semicolon-separated files may
    use decimal commas, as spreadsheets in many countries save them.
    """
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise TableError("the text is empty")
    delim = _delimiter(lines)
    decimal_comma = delim in (";", "\t") and any("," in ln for ln in lines)
    headers: list[str] = []
    rows: list[list[float]] = []
    for line in lines:
        cells = _cells(line, delim)
        try:
            values = [_number(c, decimal_comma) for c in cells]
        except ValueError:
            if not rows:
                headers = [c.strip() for c in cells]
            continue
        if any(math.isfinite(v) for v in values):
            rows.append(values)
    if not rows:
        raise TableError("no rows of numbers found")
    width = max(len(r) for r in rows)
    rows = [r + [math.nan] * (width - len(r)) for r in rows]
    names = [headers[i] if i < len(headers) and headers[i] else f"column {i + 1}"
             for i in range(width)]
    return names, rows


def build_table(rows: list[list[float]], time_col: int, value_cols: list[int],
                time_scale: float = 1.0) -> list[list[float]]:
    """Pick the time and value columns, drop incomplete rows, sort by time.

    Raises TableError if two rows share a time.
    """
    out = []
    for r in rows:
        picked = [r[time_col] * time_scale, *(r[c] for c in value_cols)]
        if all(math.isfinite(v) for v in picked):
            out.append([float(v) for v in picked])
    if not out:
        raise TableError("no complete rows in the chosen columns")
    out.sort(key=lambda r: r[0])
    check_table(out)
    return out
