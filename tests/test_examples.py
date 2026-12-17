"""Every example scene loads and runs: scene files must stay backwards compatible."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from physics_sim.scene import Scene
from physics_sim.simulation import Simulation

EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.json"))


def test_there_are_examples():
    assert len(EXAMPLES) >= 9


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_example_loads_and_runs_for_a_second(path):
    sim = Simulation(Scene.load(path))
    while sim.time < 1.0:
        sim.pause_requested = False  # a rule may pause it; carry on as Run would
        sim.step(50)
        assert np.all(np.isfinite(sim.data.qpos)), f"{path.stem} became unstable"
    assert sim.time >= 1.0
    assert len(sim.sample()) == len(sim.channel_names())
