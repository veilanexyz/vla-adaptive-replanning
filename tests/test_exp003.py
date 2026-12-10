"""Проверки эксперимента 003 без модели и симулятора."""
import json

import numpy as np
import pandas as pd

from vla_replan import exp003
from vla_replan.loop import run_episode


class FakeRollout:
    initial_gripper = -1.0
    task = "test task"
    max_steps = 12

    def __init__(self, chunk=None, finish=9):
        self.chunk = chunk or [-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        self.finish = finish

    def reset(self):
        self.n = 0
        return {}

    def predict_chunk(self, observation):
        return self.chunk

    def action_for_env(self, chunk, index):
        return np.array([[chunk[index]]])

    def step(self, action):
        self.n += 1
        ok = self.n == self.finish
        return {}, ok, ok


def test_toggles_logged_for_fixed_horizon_without_cutting():
    io = FakeRollout()
    ep = run_episode(io, max_steps=12, horizon=5)
    # Горизонт не режется (метод не gripper), но смены команды записаны. Новый чанк снова
    # начинается с «открыть», поэтому шаг 6 — тоже переключение.
    assert ep.executed_horizons == [5, 4]
    assert ep.gripper_cuts == 0
    assert ep.gripper_toggle_steps == [3, 4, 5, 6, 8, 9]


def test_toggle_features_and_mcnemar():
    f = exp003.toggle_features([50, 52, 53, 120, 200])
    assert f["first_toggle"] == 50 and f["toggles_total"] == 5
    assert f["toggles_60_after_first"] == 2 and f["detector_step"] == 110
    assert exp003.toggle_features([])["toggles_total"] == 0
    assert exp003.mcnemar_exact_p(0, 0) == 1.0
    assert abs(exp003.mcnemar_exact_p(0, 5) - 0.0625) < 1e-12
    assert abs(exp003.mcnemar_exact_p(3, 3) - 1.0) < 1e-12


def test_collect_pairs_methods_and_resumes(tmp_path, monkeypatch):
    configured = []

    class Runner(FakeRollout):
        def __init__(self, *, device, task_ids, max_steps, variants):
            super().__init__()
            self.variants = variants
            self.variant_info = {k: {"precision": v["precision"], "num_steps": v["num_steps"] or 10}
                                 for k, v in variants.items()}

        def configure(self, task_id, state_id, seed, variant):
            configured.append((task_id, state_id, seed, variant))

        def close(self):
            pass

    monkeypatch.setattr(exp003, "LiberoRollout", Runner)
    a = exp003.parse_args(["--out", str(tmp_path / "out"), "--cache", str(tmp_path / "runs"),
                           "--task-ids", "0", "--eval-states", "3", "4"])
    a.cache.mkdir()
    rows = exp003.collect(a)
    assert len(rows) == 2 * len(exp003.METHODS)
    assert {(c[1], c[2]) for c in configured} == {(3, 1003), (4, 1004)}
    assert {c[3] for c in configured} == {"base", "fast"}
    fast = next(r for r in rows if r["method"] == "fast_3")
    assert fast["precision"] == "fp16" and fast["num_steps"] == 3 and fast["horizon"] == 3

    (a.cache / "t0_s4_fast_1.json").unlink()
    configured.clear()
    resumed = exp003.collect(a)
    assert configured == [(0, 4, 1004, "fast")]
    assert len(resumed) == len(rows)

    resumed[0]["success"] = False
    exp003.write_report(a.out, resumed, {"x": 1}, a.methods)
    summary = pd.read_csv(a.out / "summary.csv")
    assert list(summary.method) == list(exp003.METHODS)
    paired = pd.read_csv(a.out / "paired.csv")
    assert set(paired.reference) == set(exp003.REFERENCES)
    assert (paired.pairs == 2).all()
    eps = pd.read_csv(a.out / "episodes.csv")
    base10 = eps[eps.method == "base_10"].gripper_toggle_steps.map(json.loads)
    assert all(t == [3, 4, 5] for t in base10)            # чанк исполняется без перепланирования
    fast1 = eps[eps.method == "fast_1"].gripper_toggle_steps.map(json.loads)
    assert all(t == [] for t in fast1)                    # всегда первое действие чанка: «открыть»
    assert "toggles_60_after_first" in eps.columns


def test_config_survives_json_roundtrip():
    a = exp003.parse_args(["--out", "o", "--cache", "c"])
    methods = {m: list(exp003.METHODS[m]) for m in a.methods}
    assert json.loads(json.dumps(methods)) == methods
    assert json.loads(json.dumps(exp003.variants(a))) == exp003.variants(a)
