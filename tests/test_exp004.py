"""Проверки эксперимента 004 без модели и симулятора."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vla_replan import detector, exp004
from vla_replan.loop import SustainedMonitor, run_episode

DATA_003 = Path(__file__).resolve().parents[1] / "results" / "003_fast_replanning" / "gripper_toggles.json"


def online_alarm(toggles, gap, duration):
    m = SustainedMonitor(gap, duration)
    for t in toggles:
        if m.update(t):
            return t
    return None


@pytest.mark.skipif(not DATA_003.exists(), reason="нет данных 003")
def test_online_monitor_matches_offline_rule_on_all_003_episodes():
    raw = json.loads(DATA_003.read_text())
    for gap, duration in [(30, 80), (20, 40), (10, 15)]:
        for _, _, toggles in raw.values():
            assert online_alarm(toggles, gap, duration) == detector.alarm_step(
                toggles, "sustained", {"G": gap, "D": duration})


class ChatterIO:
    """Среда-заглушка: политика всё время переключает захват (дребезг), успеха нет."""
    initial_gripper = -1.0
    task = "test"
    max_steps = 60

    def __init__(self):
        self.reseeds, self.heights, self.actions = [], [], []

    def reset(self):
        self.z = 0.0
        self.n = 0
        return {"z": self.z}

    def predict_chunk(self, observation):
        return [1.0 if i % 2 == 0 else -1.0 for i in range(10)]

    def action_for_env(self, chunk, index):
        return np.array([[0, 0, 0, 0, 0, 0, chunk[index]]], dtype=np.float32)

    def step(self, action):
        self.n += 1
        self.z += float(action[0, 2])
        self.actions.append(action.copy())
        return {"z": self.z}, False, False

    def reseed(self, offset):
        self.reseeds.append(offset)

    def eef_height(self, observation):
        return observation["z"]


def run(reaction, **kw):
    io = ChatterIO()
    ep = run_episode(io, max_steps=60, horizon=10, monitor=SustainedMonitor(gap=3, duration=8),
                     reaction=reaction, **kw)
    return io, ep


def test_none_records_only_first_alarm():
    io, ep = run("none")
    assert ep.alarm_steps == [9]          # серия с шага 1, тревога когда длится ≥ 8 шагов
    assert ep.reactions == 0 and ep.steps == 60 and not ep.stopped_early


def test_stop_ends_episode_at_alarm():
    io, ep = run("stop")
    assert ep.stopped_early and ep.steps == 9 and ep.reactions == 1


def test_resample_reseeds_and_shortens_horizon():
    io, ep = run("resample", max_reactions=1, resample_steps=5)
    assert ep.reactions == 1 and io.reseeds == [10007]
    i = ep.executed_horizons.index(9)    # чанк, прерванный тревогой на шаге 9
    assert ep.executed_horizons[i + 1:i + 6] == [1] * 5
    assert ep.executed_horizons[i + 6] == 10


def test_retreat_opens_lifts_and_limits_reactions():
    io, ep = run("retreat", max_reactions=2)
    assert ep.reactions == 2 and ep.scripted_steps == 30
    assert len(ep.alarm_steps) == 3       # третья тревога только записана (лимит реакций)
    z0, z1 = ep.retreat_heights[0]
    assert z1 - z0 == pytest.approx(10 * 0.5)
    scripted = io.actions[9:24]
    assert all(a[0, -1] == -1.0 for a in scripted)
    assert all(a[0, 2] == 0.0 for a in scripted[:5]) and all(a[0, 2] == 0.5 for a in scripted[5:])


def test_monitor_off_keeps_old_behaviour():
    io = ChatterIO()
    ep = run_episode(io, max_steps=30, horizon=10)
    assert ep.alarm_steps == [] and ep.reactions == 0 and ep.executed_horizons == [10, 10, 10]


def test_parse_plan_and_collect_report(tmp_path, monkeypatch):
    assert exp004.parse_plan("0:13-14,2:5-5") == {0: [13, 14], 2: [5]}
    with pytest.raises(ValueError):
        exp004.parse_plan("0:20-10")

    class Runner(ChatterIO):
        def __init__(self, *, device, task_ids, max_steps, variants):
            super().__init__()
            self.variant_info = {"fast": {"precision": "fp16", "num_steps": 3}}

        def configure(self, task_id, state_id, seed, variant):
            self.state = state_id

        def close(self):
            pass

    monkeypatch.setattr(exp004, "LiberoRollout", Runner)
    a = exp004.parse_args(["--out", str(tmp_path / "out"), "--cache", str(tmp_path / "runs"),
                           "--plan", "0:13-14,1:13-13", "--gap", "3", "--duration", "8"])
    a.cache.mkdir()
    rows = exp004.collect(a)
    assert len(rows) == 3 * len(exp004.METHODS)
    # успех у retreat в задаче 0 — проверить, что вердикт считает выигрыш
    for r in rows:
        r["success"] = r["method"] == "retreat" or r["task_id"] == 1
    report = exp004.write_report(a.out, rows, {"x": 1}, list(a.methods))
    assert report["verdict"]["retreat"]["task0_gain_pp"] == 100.0
    assert report["verdict"]["retreat"]["useful"] is True
    assert report["verdict"]["resample"]["useful"] is False
    assert report["stop"]["caught"] == 2 and report["stop"]["false_alarms"] == 1
    summary = pd.read_csv(a.out / "summary.csv")
    assert set(summary.scope) == {"all", "task_0", "task_1"}
    resumed = exp004.collect(a)           # всё в кэше — повторный прогон ничего не считает
    assert len(resumed) == len(rows)
