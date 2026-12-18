"""Проверки расчёта остановок, выравнивания чанков и протокола 007."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from vla_replan import exp005, exp007
from vla_replan.loop import RolloutProfile


def test_frozen_timeout_replays_on_006():
    results = Path(__file__).resolve().parents[1] / "results"
    with (results / "005_detector_transfer/episodes_compact.csv").open() as source:
        calibration = list(csv.DictReader(source))
    assert exp007.TIMEOUTS == {
        suite: max(int(r["steps"]) for r in calibration if r["suite"] == suite and int(r["success"]))
        for suite in exp007.TIMEOUTS
    }
    with (results / "006_two_signal_monitor/episodes_compact.csv").open() as source:
        data = [r for r in csv.DictReader(source) if r["suite"] in exp007.TIMEOUTS]
    saved = dict.fromkeys(exp007.METHODS, 0)
    lost = dict.fromkeys(exp007.METHODS, 0)
    for row in data:
        length = int(row["steps"])
        alarm = int(float(row["either_alarm"])) if row["either_alarm"] else None
        for method, step in exp007.stop_steps(length, exp007.TIMEOUTS[row["suite"]], alarm).items():
            saved[method] += length - step
            lost[method] += int(row["success"]) if step < length else 0
    assert saved == {"full": 0, "timeout": 5175, "monitor": 2908, "hybrid": 6501}
    assert lost == {"full": 0, "timeout": 3, "monitor": 0, "hybrid": 3}


def test_overlap_uses_aligned_steps_and_calibration_only():
    profile = RolloutProfile(overlap_steps=10)
    xyz = np.repeat(np.arange(50, dtype=np.float32)[:, None], 3, axis=1)
    profile.observe_chunk(0, xyz)
    profile.observe_chunk(10, xyz + 10)
    profile.observe_chunk(20, xyz + [23, 20, 20])
    assert profile.chunk_drift == [(10, 0.0), (20, 3.0)]
    assert exp007.sustained_drift([(10, 3), (30, 2), (40, 4)]) == [(40, 2)]

    def row(state, success, score):
        return dict(suite="libero_spatial", state_id=state, success=success, steps=50,
                    monitor_alarm=None, sustained_drift=[(20, score)])

    report = exp007.drift_report([row(10, True, 1), row(11, False, 3),
                                  row(12, True, 4), row(12, False, 2)])
    assert report["threshold"] == 3
    assert report["held_out"]["libero_spatial"]["monitor_and_drift"]["additional_false_alarms"] == 1
    assert report["held_out"]["libero_spatial"]["monitor_and_drift"]["additional_caught"] == 0


def test_profiled_collect_and_report(tmp_path, monkeypatch):
    class Runner:
        initial_gripper = -1.0
        variant_info = {"fast": {"precision": "fp16", "num_steps": 3}}

        def __init__(self, **kwargs):
            pass

        def configure(self, task_id, state_id, seed, variant):
            self.task = "test task"
            self.max_steps = 140
            self.finish = {10: 138, 11: 140, 12: 140}[state_id]

        def reset(self):
            self.step_id = 0
            return {}

        def predict_chunk(self, observation):
            return np.zeros((50, 3))

        def chunk_xyz(self, chunk):
            return chunk

        def action_for_env(self, chunk, index):
            return np.array([[0, 0, 0, 0, 0, 0, -1]])

        def step(self, action):
            self.step_id += 1
            done = self.step_id == self.finish
            return {}, done, done and self.finish == 138

        def eef_pos(self, observation):
            return [0, 0, 0]

        def close(self):
            pass

    monkeypatch.setattr(exp005, "LiberoRollout", Runner)
    args = exp007.parse_args(["--out", str(tmp_path / "out"), "--cache", str(tmp_path / "runs"),
                              "--plan", "libero_spatial:0-0:10-12"])
    args.cache.mkdir()
    rows = exp005.collect(args, profile=True)
    assert len(rows[0]["step_wall_s"]) == rows[0]["steps"] == 138
    assert rows[0]["chunk_drift"][:2] == [(10, 0.0), (20, 0.0)]
    cached = exp005.collect(args, profile=True)
    exp007.write_report(args.out, cached, {})
    summary = pd.read_csv(args.out / "summary.csv").query('scope == "all"').set_index("method")
    assert summary.loc["timeout", "successes"] == 1  # успех на шаге тайм-аута учитывается
    assert summary.loc["hybrid", "lost_successes"] == 1
    decisions = pd.read_csv(args.out / "stop_decisions.csv").set_index(["state_id", "method"])
    assert decisions.loc[(10, "monitor"), "steps"] == 60
    assert decisions.loc[(10, "monitor"), "vla_calls"] == 6
    assert math.isclose(decisions.loc[(10, "monitor"), "wall_s"], rows[0]["step_wall_s"][59])
    prefix = json.loads((args.out / "prefix_wall_s.json").read_text())
    assert len(prefix["libero_spatial_t0_s10"]) == 138
