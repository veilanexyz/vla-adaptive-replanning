"""Проверки эксперимента 011 без модели и симулятора."""
import json
import statistics
import time
from pathlib import Path

import numpy as np
import pytest

import test_exp010 as base
from test_backtrack import Arm
from vla_replan import equal_cost, exp010, exp011

RESULTS = Path(__file__).resolve().parents[1] / "results"
MODE = {"signal": True, "replay_shift": 0}


def jitter(step):
    """Захват дёргается каждые 5 шагов: дребезг даёт тревогу около шага 80–90."""
    return [np.cos(step / 10), np.sin(step / 10), 0, 0, 0, 0, 1.0 if (step // 5) % 2 else -1.0]


class Runner(Arm):
    """Неудача — каждая третья комбинация задачи и состояния; у неё дёргается захват и изогнут путь денойзинга."""

    def __init__(self, *, device, task_ids, max_steps, variants, suite, lazy_cameras):
        assert suite == "libero_object" and max_steps == 280
        self.variant_info = {"fast": {"precision": "fp16", "num_steps": 3}}
        self.policies = {"fast": self}
        super().__init__(base.circle)

    def configure(self, task_id, state_id, seed, variant):
        self.task = f"task {task_id}"
        known = {(r["task_id"], r["state_id"]): r["steps"] for r in exp011.known_successes(RESULTS)}
        self.fails = (task_id, state_id) not in known and (task_id + state_id) % 3 == 0
        length = known.get((task_id, state_id), 120 + 4 * task_id + state_id) + MODE["replay_shift"]
        self.success_at = None if self.fails else length
        self.plan = jitter if self.fails and task_id % 2 and MODE["signal"] else base.circle
        self.rng = np.random.default_rng([task_id, state_id])

    def predict_chunk(self, observation):
        chunk = super().predict_chunk(observation)
        if self.probe.active:
            made = base.paths(self.rng, 0.3 + 0.1 * (MODE["signal"] and self.fails and chunk >= 30))
            self.probe.paths = {3: made[3]}
        return chunk

    def fixtures(self):
        return {}

    def close(self):
        pass


@pytest.fixture
def stub(monkeypatch):
    MODE.update(signal=True, replay_shift=0)
    monkeypatch.setattr(exp011, "LiberoRollout", Runner)
    monkeypatch.setattr(exp010, "DenoiseProbe", base.Probe)


def args(tmp_path, *extra):
    return exp011.parse_args(["--out", str(tmp_path / "out"), "--cache", str(tmp_path / "cache"), "--device", "cpu", *extra])


def run(tmp_path, *extra, plan=None):
    a = args(tmp_path, *extra)
    a.cache.mkdir()
    plan = plan or exp011.make_plan(RESULTS, a.smoke)
    for shard in ("0/2", "1/2"):
        assert exp011.collect(args(tmp_path, *extra, "--shard", shard), plan, time.monotonic())
    rows, missing = exp011.load(a, plan)
    return a, exp011.write_report(a.out, rows, missing, {"x": 1}, smoke=a.smoke, results=RESULTS)


def test_plan_matches_document():
    prior = exp011.prior_episodes(RESULTS)
    assert len(prior) == 150
    assert equal_cost.best_timeout(prior, False, exp011.LIMIT) == exp011.TIMEOUT_ONLY
    assert equal_cost.best_timeout(prior, True, exp011.LIMIT) == exp011.TIMEOUT
    assert statistics.median(e["steps"] for e in prior if e["success"]) == exp011.LANDMARK
    plan = exp011.make_plan(RESULTS, smoke=False)
    assert [sum(i["group"] == g for i in plan) for g in ("calibration", "test")] == [51, 306]
    keys = {(i["task_id"], i["state_id"]) for i in plan}
    assert len(keys) == 357                                                 # проверка не пересекается с калибровкой
    test = {(i["task_id"], i["state_id"]) for i in plan if i["group"] == "test"}
    used = {(t, s) for t in range(10) for s in (*range(0, 5), *range(43, 50))}                          # 001, 006, 009
    used |= {(t, s) for t in (0, 1, 2) for s in range(0, 23)} | {(0, s) for s in range(50)}             # 002–004
    assert not test & used
    smoke = exp011.make_plan(RESULTS, smoke=True)
    assert len(smoke) == 8 and not {(i["task_id"], i["state_id"]) for i in smoke} & test
    assert all(i["state_id"] >= 46 for i in smoke if i["group"] == "calibration")


def test_full_run_report_and_recheck(tmp_path, stub, capsys):
    a, full = run(tmp_path)
    assert exp011.problems(full) == []
    assert full["test"]["episodes"] == 306 and full["checks"]["replays"]["same_as_before"] == 51
    v = full["verdict"]
    assert v["A_detector_pays_off"]["passes"] and v["B_new_signals_help"]["passes"] and v["C_bend_seen_on_object"]["passes"]
    stops = full["stops"]
    assert stops["joint"]["caught"] == full["test"]["fails"] > stops["monitor"]["caught"] > 0
    assert stops["without_accel3"]["caught"] == stops["monitor"]["caught"]          # расхождения в заглушке нет
    assert full["gains"]["adds_drift"]["gain_pct"] == pytest.approx(0)
    assert set(full["four_suites"]["suites"]) == {*exp010.SUITES, "libero_object"}
    again = exp011.recheck(a.out, RESULTS)
    assert json.loads(json.dumps(again)) == json.loads((a.out / "verdict.json").read_text(encoding="utf-8"))
    assert "Совпадает с записанным: True" in capsys.readouterr().out


def test_no_signal_does_not_pass(tmp_path, stub):
    MODE["signal"] = False
    _, full = run(tmp_path)
    assert not full["verdict"]["B_new_signals_help"]["passes"]
    assert abs(full["verdict"]["C_bend_seen_on_object"]["auc"] - 0.5) < 0.15


def test_smoke_is_not_judged_and_gate_catches_problems(tmp_path, stub):
    _, full = run(tmp_path, "--smoke")
    assert exp011.problems(full) == [] and all(d["passes"] is None for d in full["verdict"].values())
    (tmp_path / "bad").mkdir()
    MODE["replay_shift"] = 1                                                # повторы больше не совпадают с 009
    _, full = run(tmp_path / "bad", "--smoke")
    assert len(exp011.problems(full)) == 1 and "повторы" in exp011.problems(full)[0]
    full["checks"].update(missing=2, path_mismatch=0.1, online_equals_offline=3)
    assert len(exp011.problems(full)) == 4


def test_summary_repeats_numbers_of_010():
    stored = json.loads((RESULTS / "010_denoise_accel/verdict.json").read_text(encoding="utf-8"))["against_timeout"]
    for suite, d in exp011.summary_010(RESULTS, reps=200).items():
        assert d["gain_pct"] == pytest.approx(stored[suite]["with_accel3"]["gain_pct"])
        assert d["joint"]["rate"] == pytest.approx(stored[suite]["with_accel3"]["rate_with_alarm"])


def episode(success, steps, task=1, **alarms):
    return dict(task_id=task, success=success, steps=steps, alarms=dict(dict.fromkeys(exp011.SIGNALS), **alarms))


def test_rules_agree_with_equal_cost():
    eps = [episode(True, 150), episode(True, 90, chatter=50), episode(False, 280, stall=200, drift=70), episode(False, 280)]
    c = exp011.Comparison(eps, reps=100)
    for signals in (exp011.SIGNALS, exp011.MONITOR, ("drift",)):
        rule = c.rule(signals, 223)
        flat = [dict(e, alarm=exp011.first(e["alarms"][s] for s in signals)) for e in eps]
        assert rule["rate"] == pytest.approx(equal_cost.rate(flat, 223, True))
    joint = c.rule(exp011.SIGNALS, 223)
    assert (joint["caught"], joint["false"], joint["lost"], joint["fail_stop"]) == (1, 1, 1, (70 + 223) / 2)


def test_bootstrap_by_task_keeps_tasks_together():
    eps = [episode(True, 100, task=t) for t in (1, 1, 2, 2, 2)]
    counts = exp011.Comparison(eps, reps=50, by_task=True).counts
    assert (counts[:, 0] == counts[:, 1]).all() and (counts[:, 2] == counts[:, 4]).all()
    assert set((counts[:, 0] + counts[:, 2]).tolist()) == {2.0}
