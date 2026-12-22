"""Проверки эксперимента 008 без модели и симулятора."""
import json

import numpy as np
import pandas as pd
import pytest

from vla_replan import exp005, exp008
from vla_replan.loop import RolloutProfile


def test_spread_of_samples():
    profile = RolloutProfile(overlap_steps=10)
    same = np.zeros((4, 50, 3))
    profile.observe_samples(0, same)
    two = np.zeros((2, 50, 3))
    two[1, :, 0] = 2.0                     # по x: 0 и 2 -> дисперсия 1 -> RMS 1
    profile.observe_samples(10, two)
    profile.observe_samples(20, np.zeros((1, 50, 3)))     # один сэмпл — не оценка
    assert profile.chunk_spread == [(0, 0.0), (10, 1.0)]
    late = np.zeros((2, 50, 3))
    late[1, 10:, 0] = 100.0                # отличие только после первых 10 шагов — не учитывается
    profile.observe_samples(30, late)
    assert profile.chunk_spread[-1] == (30, 0.0)


def ep(state, success, *, monitor=None, drift=(), spread=(), steps=100, suite="libero_goal"):
    return dict(suite=suite, task_id=0, state_id=state, success=success, steps=steps, max_steps=300,
                monitor=monitor, drift=next((s for s, v in drift if v >= exp008.DRIFT_THRESHOLD), None),
                spread_scores=list(spread),
                drift_peak=max((v for _, v in drift), default=None),
                spread_peak=max((v for _, v in spread), default=None))


def test_threshold_selection_and_stats():
    eps = [ep(15, False, spread=[(20, 0.9)]), ep(15, False, monitor=50, spread=[(20, 0.2)]),
           ep(16, True, spread=[(20, 0.5)]), ep(16, True, spread=[(20, 0.1)])]
    thr = exp008.select_spread_threshold(eps)
    assert thr == 0.9                                  # ловит одну неудачу сверх монитора, без ложных
    s = exp008.stats(eps, ("monitor", "drift", "spread"), thr)
    assert (s["caught"], s["false_alarms"]) == (2, 0)
    assert exp008.select_spread_threshold([ep(15, True, spread=[(20, 0.9)])]) is None
    # спред после конца эпизода не считается
    late = ep(15, False, spread=[(120, 5.0)], steps=100)
    assert not exp008.caught(late, ("spread",), 1.0)
    assert exp008.auc([3, 4], [1, 2]) == 1.0 and exp008.auc([None], [1]) is None


class Runner:
    """Задача 0 — разброс сэмплов растёт (неудача), задача 1 — разброс ноль и успех к шагу 40."""
    initial_gripper = -1.0
    made = []

    def __init__(self, *, device, task_ids, max_steps, variants, suite, samples=1):
        self.suite, self.samples = suite, samples
        self.variant_info = {"fast": {"precision": "fp16", "num_steps": 3}}
        Runner.made.append(samples)
        self.sample_xyz = None

    def configure(self, task_id, state_id, seed, variant):
        self.task_id, self.task, self.max_steps = task_id, f"task {task_id}", 80

    def benchmark(self, reps=10):
        return {"1": 0.25, str(self.samples): 0.4}

    def reset(self):
        self.n, self.x = 0, 0.0
        return {}

    def predict_chunk(self, observation):
        k = self.samples
        xyz = np.zeros((k, 50, 3), dtype=np.float32)
        if self.task_id == 0:
            xyz[:, :, 0] = np.arange(k)[:, None] * 0.1 * (1 + self.n / 10)
        self.sample_xyz = xyz
        return np.zeros((1, 50, 7), dtype=np.float32)

    def action_for_env(self, chunk, index):
        return np.array([[1.0, 0, 0, 0, 0, 0, -1.0]], dtype=np.float32)

    def chunk_xyz(self, chunk):
        return chunk[0, :, :3]

    def step(self, action):
        self.n += 1
        self.x += 0.01
        done = self.task_id == 1 and self.n >= 40
        return {}, done, done

    def eef_pos(self, observation):
        return [self.x, 0.0, 0.0]

    def close(self):
        pass


def test_collect_and_report(tmp_path, monkeypatch):
    Runner.made.clear()
    monkeypatch.setattr(exp005, "LiberoRollout", Runner)
    a = exp005.parse_args(["--out", str(tmp_path / "out"), "--cache", str(tmp_path / "runs"),
                           "--plan", "libero_goal:0-1:15-17", "--gap", "30", "--duration", "80"])
    a.cache.mkdir()
    rows = exp005.collect(a, profile=True, samples=exp008.SAMPLES)
    assert Runner.made == [exp008.SAMPLES]
    assert json.loads((a.cache / "timing_libero_goal.json").read_text()) == {"1": 0.25, "4": 0.4}
    assert all(r["samples"] == 4 and len(r["chunk_spread"]) == r["vla_calls"] for r in rows)
    timing = {"libero_goal": {"1": 0.25, "4": 0.4}}
    rep = exp008.write_report(a.out, rows, {"x": 1}, timing)
    assert rep["spread_threshold"] is not None
    held = rep["held_out"]["all"]["monitor+drift+spread"]
    assert (held["fails"], held["caught"], held["successes"], held["false_alarms"]) == (1, 1, 1, 0)
    assert rep["verdict"]["B_spread_useful"]["passes"] is True
    assert rep["verdict"]["C_samples_cheap"] == {"passes": True, "cost_ratio": pytest.approx(1.6)}
    for name in ("episodes_compact.csv", "chunk_scores.csv", "cost.csv", "gripper_toggles.json",
                 "verdict.json", "meta.json"):
        assert (a.out / name).exists()
    assert len(pd.read_csv(a.out / "episodes_compact.csv")) == 6
    Runner.made.clear()
    assert len(exp005.collect(a, profile=True, samples=4)) == 6 and Runner.made == []


def test_plan_and_frozen_threshold():
    plan = exp005.parse_plan(exp008.DEFAULT_PLAN)
    assert {s: sum(len(v) for v in t.values()) for s, t in plan.items()} == {
        "libero_spatial": 50, "libero_goal": 50, "libero_10": 50}
    report = json.loads((__import__("pathlib").Path(__file__).resolve().parents[1]
                         / "results/007_monitor_vs_timeout/drift_report.json").read_text())
    assert exp008.DRIFT_THRESHOLD == report["threshold"]
