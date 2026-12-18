"""Formulas: variables, readings of the running simulation, and helpers with memory.

A formula is a Python-like expression such as ``20*(target - Arm.angle)``. It may use

* ``t`` (s) and ``dt`` (the time step, s);
* math functions and the shape helpers in :mod:`physics_sim.profiles`;
* the scene's variables by name;
* readings: ``<item>.<quantity>`` for any body, attachment or load, e.g. ``Box1.vx``
  or ``Hoist_rope.tension`` (spaces and other symbols in names become ``_``);
* helpers that remember earlier values: ``integral(x)``, ``derivative(x)``,
  ``prev(x)``, ``delay(x, seconds)``, ``smooth(x, seconds)`` and ``latch(on, off)``.

Only names and readings like these are allowed: no attribute access on anything
else and no Python built-ins.
"""

from __future__ import annotations

import ast
import math
import re
from collections import deque

from physics_sim.profiles import HELPERS

MATH = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
MATH.update(abs=abs, min=min, max=max, **HELPERS)

MEMORY_HELPERS = ("integral", "derivative", "prev", "delay", "smooth", "latch")
# references inside these use values from earlier steps, so they may close a loop
LAGGED = ("integral", "prev", "delay", "smooth")

_BODY = {"x": "m", "y": "m", "z": "m", "vx": "m/s", "vy": "m/s", "vz": "m/s",
         "speed": "m/s", "wx": "rad/s", "wy": "rad/s", "wz": "rad/s", "rx": "°", "ry": "°",
         "rz": "°", "drag": "N", "drive_F": "N", "drive_M": "N·m", "mass": "kg"}
_JOINT = {"Fx": "N", "Fy": "N", "Fz": "N", "F": "N", "Mx": "N·m", "My": "N·m", "Mz": "N·m",
          "M": "N·m"}
_LINE = {"tension": "N", "length": "m", "L0": "m"}
READINGS: dict[str, dict[str, str]] = {
    "body": _BODY,
    "pin": {"angle": "°", "speed": "rad/s", **_JOINT, "torque": "N·m", "motor_on": "",
            "limit": "N·m", "at_limit": "", "spring": "N·m", "broken": ""},
    "slider": {"position": "m", "speed": "m/s", **_JOINT, "force": "N", "motor_on": "",
               "limit": "N", "at_limit": "", "spring": "N", "broken": ""},
    "weld": {**_JOINT, "broken": ""},
    "ball": {"Fx": "N", "Fy": "N", "Fz": "N", "F": "N", "broken": ""},
    "coupling": {"load_a": "", "load_b": "", "broken": ""},
    "spring": {**_LINE, "broken": ""},
    "rope": {**_LINE, "broken": ""},
    "rod": {**_LINE, "broken": ""},
    "load": {"value": "", "on": ""},
    "rule": {"count": "", "last": "s"},
}
READING_HELP = {
    **dict.fromkeys(("x", "y", "z"), "position"),
    **dict.fromkeys(("vx", "vy", "vz"), "velocity"),
    **dict.fromkeys(("wx", "wy", "wz"), "turning speed (world axes)"),
    **dict.fromkeys(("rx", "ry", "rz"), "rotation, as in Properties"),
    **dict.fromkeys(("Fx", "Fy", "Fz"), "joint force on the body"),
    **dict.fromkeys(("Mx", "My", "Mz"), "joint moment"),
    "speed": "speed", "drag": "air drag force",
    "mass": "mass now (it may follow a formula)",
    "drive_F": "force its path applies (driven bodies)",
    "drive_M": "moment its path applies (driven bodies)", "angle": "turn since the start",
    "F": "size of the joint force", "M": "size of the joint moment",
    "torque": "motor torque", "force": "motor force (sliders)",
    "position": "travel along the slide since the start",
    "limit": "push of the end stop it is against (+ away from the low stop)",
    "at_limit": "1 while against an end stop, else 0",
    "spring": "push of the joint's own spring and damper (+ along the axis)",
    "load_a": "what the coupling applies to joint A (N·m on a pin, N on a slider)",
    "load_b": "what the coupling applies to joint B (N·m on a pin, N on a slider)", "tension": "pull (+) or push (−)", "length": "length now",
    "L0": "distance at the start", "value": "load value",
    "broken": "1 once broken by a rule", "motor_on": "1 while the motor runs",
    "on": "1 while the load acts", "count": "times the rule has fired",
    "last": "when it last fired (−1: not yet)",
}


class FormulaError(ValueError):
    """A formula that cannot be used, with a message for people."""


def ident(name: str) -> str:
    """How an item's name is written in a formula: 'Hoist rope' -> 'Hoist_rope'."""
    s = re.sub(r"\W", "_", name.strip())
    return "_" + s if not s or s[0].isdigit() else s


def is_number(text) -> bool:
    try:
        float(text)
    except (TypeError, ValueError):
        return False
    return True


def is_formula(value) -> bool:
    """A field holding a formula rather than a plain number."""
    return isinstance(value, str) and not is_number(value)


def fixed_value(value) -> float | None:
    """The number in a field, or None when it holds a formula."""
    return None if is_formula(value) else float(value)


class Item:
    """An item's readings in formulas: ``Box1.vx`` calls ``getter("vx")``."""

    __slots__ = ("_getter", "_kind", "_name")

    def __init__(self, name: str, kind: str, getter):
        self._name, self._kind, self._getter = name, kind, getter

    def __getattr__(self, attr: str) -> float:
        if attr.startswith("_"):
            raise AttributeError(attr)
        return float(self._getter(attr))


class _Sites(ast.NodeTransformer):
    """Give every memory-helper call its own slot: integral(x) -> _integral(7, x)."""

    def __init__(self, start: int):
        self.next = start

    def visit_Call(self, node: ast.Call):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in MEMORY_HELPERS:
            site = ast.Constant(self.next)
            self.next += 1
            node.func = ast.Name("_" + node.func.id, ast.Load())
            node.args = [site, *node.args]
        return node


def _references(tree: ast.AST, lagged: bool = False) -> set[str]:
    """Plain names used in tree; with lagged=False, skip those inside lagged helpers."""
    out: set[str] = set()

    def walk(node, inside):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in LAGGED:
            inside = True
        if isinstance(node, ast.Name) and (lagged or not inside):
            out.add(node.id)
        for child in ast.iter_child_nodes(node):
            walk(child, inside)

    walk(tree, False)
    return out


class Evaluator:
    """Compiles and evaluates formulas against one shared set of names."""

    def __init__(self, dt: float = 0.001):
        self.ns: dict = {"__builtins__": {}, **MATH, "t": 0.0, "dt": dt}
        for h in MEMORY_HELPERS:
            self.ns["_" + h] = getattr(self, "_" + h)
        self.items: dict[str, Item] = {}
        self.variables: set[str] = set()
        self.formula_names: set[str] = set()
        self._sites: dict[int, dict] = {}
        self._next_site = 0
        self.t = 0.0

    # ---- names

    def add_item(self, name: str, kind: str, getter) -> None:
        key = ident(name)
        if key in self.items:
            other = self.items[key]._name
            raise FormulaError(f"'{other}' and '{name}' are both written {key} in formulas; "
                               "rename one")
        self.items[key] = Item(name, kind, getter)
        self.ns[key] = self.items[key]

    def add_variable(self, name: str, value: float = 0.0, formula: bool = False) -> None:
        if not name.isidentifier():
            raise FormulaError(f"'{name}' is not a usable variable name (letters, digits and _, "
                               "not starting with a digit)")
        if name in self.items:
            raise FormulaError(f"variable '{name}' has the same name as a body, attachment "
                               "or load")
        if name in MATH or name in ("t", "dt") or name in MEMORY_HELPERS:
            raise FormulaError(f"'{name}' is a built-in name; choose another variable name")
        if name in self.variables:
            raise FormulaError(f"two variables are called '{name}'")
        self.variables.add(name)
        if formula:
            self.formula_names.add(name)
        self.ns[name] = float(value)

    def set_time(self, t: float) -> None:
        self.t = float(t)
        self.ns["t"] = self.t

    # ---- formulas

    def parse(self, text, label: str) -> ast.Expression:
        text = str(text).strip() or "0"
        try:
            tree = ast.parse(text, mode="eval")
        except SyntaxError as exc:
            raise FormulaError(f"{label}: '{text}' is not a formula ({exc.msg})") from None
        known = set(self.ns) | set(MEMORY_HELPERS)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                owner = node.value
                if not (isinstance(owner, ast.Name) and owner.id in self.items):
                    raise FormulaError(f"{label}: only readings such as Box1.vx can use a dot")
                item = self.items[owner.id]
                allowed = READINGS[item._kind]
                if node.attr not in allowed:
                    raise FormulaError(f"{label}: {owner.id} has no reading '{node.attr}'. "
                                       f"It has: {', '.join(allowed)}")
            elif isinstance(node, ast.Name) and node.id not in known:
                raise FormulaError(f"{label}: unknown name '{node.id}' in '{text}'")
            elif isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                                   ast.GeneratorExp, ast.NamedExpr, ast.Subscript)):
                raise FormulaError(f"{label}: '{text}' uses something formulas don't allow")
        return tree

    def compile(self, text, label: str):
        tree = self.parse(text, label)
        rewriter = _Sites(self._next_site)
        tree = ast.fix_missing_locations(rewriter.visit(tree))
        self._next_site = rewriter.next
        return compile(tree, label, "eval")

    def depends_on(self, text, label: str) -> set[str]:
        """Formula variables this formula needs from the current step."""
        return _references(self.parse(text, label)) & self.formula_names

    def uses_readings(self, text) -> bool:
        """Whether a formula reads the simulation (directly or through formula variables)."""
        try:
            tree = self.parse(text, "")
        except FormulaError:
            return False
        return any(isinstance(n, ast.Attribute) for n in ast.walk(tree)) or bool(
            _references(tree, lagged=True) & self.formula_names)

    def eval(self, code) -> float:
        try:
            value = eval(code, self.ns)
            return float(value)
        except FormulaError:
            raise
        except (ArithmeticError, ValueError, TypeError, AttributeError) as exc:
            raise FormulaError(f"{code.co_filename}: cannot work it out at t = {self.t:.4g} s "
                               f"({exc})") from None

    # ---- helpers with memory. Each call site keeps its own state; a second call at
    # the same time returns the same answer, so re-evaluating within a step is safe.

    def _site(self, site: int) -> dict:
        return self._sites.setdefault(site, {})

    def _memo(self, s: dict, value: float) -> float:
        s["t"], s["out"] = self.t, value
        return value

    def _integral(self, site, x):
        s = self._site(site)
        if "t" in s and self.t <= s["t"]:
            return s["out"]
        total = s.get("sum", 0.0)
        if "t" in s:
            total += s["x"] * (self.t - s["t"])  # previous value held over the step
        s["sum"], s["x"] = total, float(x)
        return self._memo(s, total)

    def _derivative(self, site, x):
        s = self._site(site)
        if "t" in s and self.t <= s["t"]:
            return s["out"]
        rate = (x - s["x"]) / (self.t - s["t"]) if "t" in s else 0.0
        s["x"] = float(x)
        return self._memo(s, rate)

    def _prev(self, site, x):
        s = self._site(site)
        if "t" in s and self.t <= s["t"]:
            return s["out"]
        out = s.get("x", float(x))
        s["x"] = float(x)
        return self._memo(s, out)

    def _delay(self, site, x, seconds):
        s = self._site(site)
        if "t" in s and self.t <= s["t"]:
            return s["out"]
        hist = s.setdefault("hist", deque())
        hist.append((self.t, float(x)))
        out = hist[0][1]
        while len(hist) > 1 and hist[1][0] <= self.t - seconds:
            hist.popleft()
            out = hist[0][1]
        return self._memo(s, out)  # before enough history: the first value

    def _smooth(self, site, x, seconds):
        s = self._site(site)
        if "t" in s and self.t <= s["t"]:
            return s["out"]
        if "t" not in s or seconds <= 0:
            y = float(x)
        else:
            y = s["out"] + (x - s["out"]) * min(1.0, (self.t - s["t"]) / seconds)
        return self._memo(s, y)

    def _latch(self, site, on, off):
        s = self._site(site)
        if "t" in s and self.t <= s["t"]:
            return s["out"]
        state = s.get("out", 0.0)
        if off:
            state = 0.0
        elif on:
            state = 1.0
        return self._memo(s, state)


def order_formulas(ev: Evaluator, formulas: dict[str, str]) -> list[str]:
    """Formula variable names in an order where each comes after what it needs."""
    deps = {name: ev.depends_on(text, name) for name, text in formulas.items()}
    order: list[str] = []
    state: dict[str, int] = {}

    def visit(name, path):
        if state.get(name) == 2:
            return
        if state.get(name) == 1:
            loop = " → ".join([*path[path.index(name):], name])
            raise FormulaError(f"formulas need each other in a loop: {loop}. Wrap one of "
                               "the names in prev(...) to use its value from the step before")
        state[name] = 1
        for d in sorted(deps[name]):
            visit(d, [*path, name])
        state[name] = 2
        order.append(name)

    for name in formulas:
        visit(name, [])
    return order
