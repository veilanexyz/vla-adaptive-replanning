"""Проверки эксперимента 005 без модели и симулятора."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vla_replan import exp005
from vla_replan.loop import run_episode

RES_004 = Path(__file__).resolve().parents[1] / "results" / "004_detector_reactions"


def test_parse_plan():
    plan = exp005.parse_plan("libero_spatial:0-1:0-2,libero_10:3-3:5-5")
    assert plan == {"libero_spatial": {0: [0, 1, 2], 1: [0, 1, 2]}, "libero_10": {3: [5]}}
    for bad in ("libero_foo:0-1:0-1", "libero_10:5-2:0-1", "libero_10:0-1", "libero_10:0-1:0-1,libero_10:2-2:0-0"):
        with pytest.raises(ValueError):
            exp005.parse_plan(bad)
    plan = exp005.parse_plan(exp005.DEFAULT_PLAN)
    assert sum(len(s) for tasks in plan.values() for s in tasks.values()) == 50 + 30 + 30


def test_longest_run_and_auc():
    assert exp005.longest_run([], 30) == 0
    assert exp005.longest_run([50, 55, 130, 140], 30) == 10          # два коротких всплеска
    assert exp005.longest_run([50, 70, 95, 120, 200], 30) == 70
    assert exp005.auc([3, 4], [1, 2]) == 1.0
    assert exp005.auc([1], [1]) == 0.5
    assert exp005.auc([], [1]) is None


@pytest.mark.skipif(not (RES_004 / "gripper_toggles.json").exists(), reason="нет данных 004")
def test_stats_reproduce_004():
    toggles = json.loads((RES_004 / "gripper_toggles.json").read_text())
    rows = list(csv.DictReader((RES_004 / "episodes_compact.csv").open()))
    eps = [dict(success=r["success"] == "1", steps=int(r["steps"]), max_steps=280,
                gripper_toggle_steps=toggles[f"t{r['task_id']}_s{r['state_id']}_none"])
           for r in rows if r["method"] == "none"]
    st = exp005.detector_stats(eps, 30, 80)
    assert (st["fails"], st["caught"], st["false_alarms"], st["successes"]) == (5, 4, 1, 45)
    assert st["median_alarm_on_fail"] == 151.0
    assert st["steps_saved"] == 510          # как stop_effect в verdict.json 004
    assert exp005.verdict(st)["transfers"] is True


class TraceIO:
    """Заглушка: двигается первые 20 шагов, потом стоит; захват дребезжит после шага 30."""
    initial_gripper = -1.0
    task = "test task"
    max_steps = 120

    def reset(self):
        self.n = 0
        self.x = 0.0
        return {"x": 0.0}

    def predict_chunk(self, observation):
        return list(range(self.n, self.n + 50))

    def action_for_env(self, chunk, index):
        step = chunk[index]
        move = 1.0 if step < 20 else 0.0
        grip = (1.0 if step % 2 else -1.0) if step >= 30 else -1.0
        return np.array([[move, 0, 0, 0, 0, 0, grip]], dtype=np.float32)

    def step(self, action):
        self.n += 1
        self.x += float(action[0, 0]) * 0.01
        return {"x": self.x}, False, False

    def eef_pos(self, observation):
        return [observation["x"], 0.0, 0.0]


def test_trace_records_every_step():
    ep = run_episode(TraceIO(), max_steps=40, horizon=10, trace=True)
    assert len(ep.action_norms) == len(ep.eef_xyz) == ep.steps == 40
    assert ep.action_norms[:20] == [1.0] * 20 and ep.action_norms[20:] == [0.0] * 20
    assert ep.eef_xyz[19][0] == pytest.approx(0.2) and ep.eef_xyz[-1][0] == pytest.approx(0.2)
    plain = run_episode(TraceIO(), max_steps=40, horizon=10)
    assert plain.action_norms == [] and plain.eef_xyz == []


def test_collect_and_report(tmp_path, monkeypatch):
    made = []

    class Runner(TraceIO):
        def __init__(self, *, device, task_ids, max_steps, variants, suite):
            made.append(suite)
            self.suite = suite
            self.variant_info = {"fast": {"precision": "fp16", "num_steps": 3}}

        def configure(self, task_id, state_id, seed, variant):
            self.max_steps = 120 if self.suite == "libero_10" else 60
            self.initial_gripper = -1.0

        def close(self):
            pass

    monkeypatch.setattr(exp005, "LiberoRollout", Runner)
    a = exp005.parse_args(["--out", str(tmp_path / "out"), "--cache", str(tmp_path / "runs"),
                           "--plan", "libero_spatial:0-1:0-2,libero_10:0-0:0-1",
                           "--gap", "3", "--duration", "8"])
    a.cache.mkdir()
    rows = exp005.collect(a)
    assert made == ["libero_spatial", "libero_10"]          # по одному раннеру на набор
    assert len(rows) == 6 + 2
    assert all(len(r["action_norms"]) == r["steps"] for r in rows)
    assert all(r["alarm_steps"] and r["alarm_steps"][0] == 40 for r in rows)  # дребезг с шага 32
    # сделать часть эпизодов успешными: успехи с тревогой — ложные тревоги
    for r in rows:
        r["success"] = r["suite"] == "libero_spatial" and r["state_id"] == 0
    rep = exp005.write_report(a.out, rows, {"x": 1}, 3, 8)
    sp = rep["suites"]["libero_spatial"]
    assert (sp["stats"]["fails"], sp["stats"]["caught"], sp["stats"]["false_alarms"]) == (4, 4, 2)
    assert sp["verdict"]["transfers"] is None                # меньше 5 неудач
    assert rep["suites"]["libero_10"]["stats"]["steps_saved"] == 2 * (120 - 40)
    for name in ("episodes", "summary", "sensitivity", "per_task"):
        assert (a.out / f"{name}.csv").exists()
    traces = json.loads((a.out / "traces.json").read_text())
    assert set(traces) == {f"libero_spatial_t{t}_s{s}" for t in (0, 1) for s in (0, 1, 2)} | {
        "libero_10_t0_s0", "libero_10_t0_s1"}
    eps = pd.read_csv(a.out / "episodes.csv")
    assert "action_norms" not in eps.columns and len(eps) == 8
    assert len(pd.read_csv(a.out / "sensitivity.csv")) == 2 * len(exp005.D_GRID)
    made.clear()
    assert len(exp005.collect(a)) == 8 and made == []          # всё в кэше
