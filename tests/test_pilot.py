"""Проверки петли и кэша 002 без модели и симулятора."""
from random import Random

import numpy as np
import pandas as pd
import pytest

from vla_replan import pilot
from vla_replan.loop import run_episode


class FakeRollout:
    initial_gripper = -1.0
    task = "test task"
    max_steps = 10

    def __init__(self, chunks=None, finish=7):
        self.chunks = chunks or [[-1.0] * 10]
        self.finish = finish

    def reset(self):
        self.predicted_at = []
        self.executed = []
        return {"step": 0}

    def predict_chunk(self, observation):
        chunk = self.chunks[min(len(self.predicted_at), len(self.chunks) - 1)]
        self.predicted_at.append(observation["step"])
        return chunk

    def action_for_env(self, chunk, index):
        return np.array([[chunk[index]]])

    def step(self, action):
        self.executed.append(float(action[0, -1]))
        step = len(self.executed)
        success = step == self.finish
        return {"step": step}, success, success


def test_gripper_executes_switch_before_querying_again():
    io = FakeRollout([[-1.0, 0.1, 1.0, -1.0], [1.0, 0.0, -1.0, 1.0], [-1.0]])
    result = run_episode(io, max_steps=10, horizon=4, gripper_trigger=True)

    assert io.executed == [-1.0, 0.1, 1.0, 1.0, 0.0, -1.0, -1.0]
    assert io.predicted_at == [0, 3, 6]
    assert result.success and result.steps == 7 and result.vla_calls == 3
    assert result.gripper_cuts == 2
    assert result.executed_horizons == [3, 3, 1]
    assert result.completed_horizons == [3, 3]


def test_fixed_and_random_horizons_stop_at_step_limit():
    io = FakeRollout()
    fixed = run_episode(io, max_steps=5, horizon=2)
    assert io.predicted_at == [0, 2, 4]
    assert fixed.executed_horizons == [2, 2, 1]
    assert fixed.completed_horizons == [2, 2]
    assert fixed.steps == 5 and not fixed.success

    random = run_episode(io, max_steps=5, horizon=10, random_horizons=(3,), rng=Random(10))
    assert io.predicted_at == [0, 3]
    assert random.executed_horizons == [3, 2]


def test_pilot_calibrates_on_separate_states_and_resumes(tmp_path, monkeypatch):
    configured = []

    class Runner(FakeRollout):
        def __init__(self, **kwargs):
            super().__init__(chunks=[[1.0, -1.0] + [-1.0] * 8], finish=5)

        def configure(self, task_id, state_id, seed):
            configured.append((task_id, state_id, seed))

        def close(self):
            pass

    monkeypatch.setattr(pilot, "LiberoRollout", Runner)
    args = pilot.parse_args(["--out", str(tmp_path / "out"), "--cache", str(tmp_path / "runs"),
                             "--task-ids", "0", "--calibration-states", "0", "--eval-states", "3"])
    args.cache.mkdir()
    rows, calibration = pilot.collect(args)
    assert configured == [(0, 0, 1000)] + [(0, 3, 1003)] * 6
    assert len(rows) == 7 and calibration == {0: {1: 2, 2: 1}}
    control = next(row for row in rows if row["method"] == pilot.RANDOM)
    assert sum(control["executed_horizons"]) == 5
    assert max(control["executed_horizons"]) <= 2

    saved_episode = args.cache / "evaluation_t0_s3_random.json"
    saved_episode.unlink()
    configured.clear()
    resumed, resumed_calibration = pilot.collect(args)
    assert configured == [(0, 3, 1003)] and resumed_calibration == calibration
    resumed_control = next(row for row in resumed if row["method"] == pilot.RANDOM)
    assert resumed_control["executed_horizons"] == control["executed_horizons"]

    fixed_one = next(row for row in resumed if row["method"] == "fixed_1")
    fixed_one["success"] = False
    pilot.write_report(args.out, resumed, calibration, {})
    summary = pd.read_csv(args.out / "summary.csv")
    assert list(summary.method) == list(pilot.METHODS)
    assert summary.episodes.sum() == 6
    paired = pd.read_csv(args.out / "paired.csv").set_index("control")
    assert (paired.pairs == 1).all()
    assert paired.loc["fixed_1", "gripper_minus_control_success_pp"] == 100


def test_rejects_overlapping_states():
    with pytest.raises(SystemExit):
        pilot.parse_args(["--out", "out", "--calibration-states", "0", "--eval-states", "0"])
