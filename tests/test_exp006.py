"""Проверки эксперимента 006 без модели и симулятора."""
import json

import numpy as np
import pandas as pd

from vla_replan import exp005, exp006
from vla_replan.detector import STALL, stall_run


def test_stall_run():
    moving = [[0.01 * i, 0.0, 0.0] for i in range(100)]
    assert stall_run(moving) == (0, None)
    still = [[0.5, 0.2, 1.0]] * 100
    # сравнение начинается с i = window; 40-я подряд «стоящая» точка — i = 59, это шаг 60
    assert stall_run(still) == (80, 60)
    assert stall_run(still, min_run=100) == (80, None)
    gap = still[:50] + [None] + still[:49]
    best, first = stall_run(gap)
    assert first is None and best < 40          # пропуск положения обнуляет серию
    assert STALL == {"window": 20, "eps": 0.01, "min_run": 40}


def ep(success, toggles, eef, steps=None, max_steps=100):
    return dict(suite="libero_x", task_id=0, state_id=0, success=success, steps=steps or len(eef),
                max_steps=max_steps, vla_calls=1, prediction_s=0.0, wall_s=0.0,
                gripper_toggle_steps=toggles, alarm_steps=[toggles[-1]] if len(toggles) > 3 else [],
                eef_xyz=eef, action_norms=[0.0] * len(eef))


def test_alarms_take_earliest_signal():
    still = [[0.0, 0.0, 0.0]] * 100
    row = ep(False, [10, 20, 30, 90], still)
    assert exp006.alarms(row) == {"chatter": 90, "stall": 60, "either": 60}
    moving = [[0.01 * i, 0.0, 0.0] for i in range(100)]
    row = ep(False, [10, 20, 30, 45], moving)
    assert exp006.alarms(row) == {"chatter": 45, "stall": None, "either": 45}


class Runner:
    """Задача 0 — рука стоит (зависание), задача 1 — двигается и дребезжит, задача 2 — успех."""
    initial_gripper = -1.0

    def __init__(self, *, device, task_ids, max_steps, variants, suite):
        self.suite = suite
        self.variant_info = {"fast": {"precision": "fp16", "num_steps": 3}}

    def configure(self, task_id, state_id, seed, variant):
        self.task_id, self.task, self.max_steps = task_id, f"task {task_id}", 120

    def reset(self):
        self.n, self.x = 0, 0.0
        return {}

    def predict_chunk(self, observation):
        return list(range(self.n, self.n + 50))

    def action_for_env(self, chunk, index):
        step = chunk[index]
        move = 0.0 if self.task_id == 0 and step > 10 else 1.0
        grip = (1.0 if step % 2 else -1.0) if self.task_id == 1 and step >= 30 else -1.0
        return np.array([[move, 0, 0, 0, 0, 0, grip]], dtype=np.float32)

    def step(self, action):
        self.n += 1
        self.x += float(action[0, 0]) * 0.01
        done = self.task_id == 2 and self.n >= 50
        return {}, done, done

    def eef_pos(self, observation):
        return [self.x, 0.0, 0.0]

    def close(self):
        pass


def test_collect_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(exp005, "LiberoRollout", Runner)
    a = exp005.parse_args(["--out", str(tmp_path / "out"), "--cache", str(tmp_path / "runs"),
                           "--plan", "libero_goal:0-2:0-1", "--gap", "3", "--duration", "8"])
    a.cache.mkdir()
    rows = exp005.collect(a)
    assert len(rows) == 6
    rep = exp006.write_report(a.out, rows, {"x": 1})
    st = rep["suites"]["libero_goal"]["stats"]
    assert (st["chatter"]["caught"], st["stall"]["caught"], st["either"]["caught"]) == (2, 2, 4)
    assert st["either"]["fails"] == 4 and st["either"]["false_alarms"] == 0
    assert rep["suites"]["libero_goal"]["verdict"]["passes"] is None       # < 5 неудач
    eps = pd.read_csv(a.out / "episodes_compact.csv")
    assert list(eps.either_alarm.notna()) == [True, True, True, True, False, False]
    assert set(json.loads((a.out / "traces.json").read_text())) == {
        f"libero_goal_t{t}_s{s}" for t in range(3) for s in range(2)}
    assert json.loads((a.out / "gripper_toggles.json").read_text())["libero_goal_t2_s0"] == []
    summary = pd.read_csv(a.out / "summary.csv")
    assert set(summary.scope) == {"libero_goal", "all"} and len(summary) == 6


def test_verdict_and_plan():
    assert exp006.verdict(dict(fails=4, tpr=1.0, fpr=0.0))["passes"] is None
    assert exp006.verdict(dict(fails=10, tpr=0.6, fpr=0.1))["passes"] is True
    assert exp006.verdict(dict(fails=10, tpr=0.5, fpr=0.0))["passes"] is False
    plan = exp005.parse_plan(exp006.DEFAULT_PLAN)
    assert {s: sum(len(v) for v in t.values()) for s, t in plan.items()} == {
        "libero_spatial": 50, "libero_goal": 30, "libero_10": 30, "libero_object": 30}
