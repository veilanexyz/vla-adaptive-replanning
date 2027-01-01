"""Проверки эксперимента 010 без модели и симулятора."""
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from test_backtrack import Arm
from vla_replan import equal_cost, exp010

RESULTS = Path(__file__).resolve().parents[1] / "results"
SIGNAL = {"on": True}


def circle(step):
    return [np.cos(step / 10), np.sin(step / 10), 0, 0, 0, 0, -1.0]


def paths(rng, bend):
    """Суммы скоростей одного вызова, у которых accel = 2·bend/... растёт вместе с bend."""
    def one(steps):
        speed = np.full((steps, 7), 10.0) + rng.normal(0, 0.1, (steps, 7))
        change = np.full((steps - 1, 7), 10.0 * (bend + rng.normal(0, 0.02)) ** 2)
        return dict(speed=speed, change=change, sum=np.zeros(7), square=np.full(7, 10.0 * (steps + 1)),
                    points=10 * (steps + 1))
    return {3: one(3), 10: one(10)}


class Probe:
    def __init__(self, policy, *, positions, shadow_steps=0):
        self.policy, self.shadow_steps, self.dims, self.active = policy, shadow_steps, 7, False
        policy.probe = self
        self.mismatch, self.shadow_s = 0.0, 0.01
        self.clear()

    def clear(self):
        self.paths = {}

    def install(self):
        self.active = True

    def remove(self):
        self.active = False

    @contextmanager
    def paused(self):
        was, self.active = self.active, False
        yield
        self.active = was


class Runner(Arm):
    """Неудача — чётная сумма задачи и состояния у новых эпизодов; у неудач путь изогнут сильнее с 40-го шага."""

    def __init__(self, *, device, task_ids, max_steps, variants, suite, lazy_cameras):
        self.max_steps, self.suite = max_steps, suite
        self.variant_info = {"fast": {"precision": "fp16", "num_steps": 3}}
        self.policies = {"fast": self}
        super().__init__(circle)

    def configure(self, task_id, state_id, seed, variant):
        self.task_id, self.state_id, self.task = task_id, state_id, f"task {task_id}"
        known = {(r["task_id"], r["state_id"]): r["steps"] for r in exp010.known_successes(RESULTS)[self.suite]}
        self.fails = (task_id, state_id) not in known and (task_id + state_id // 2) % 2 == 0
        landmark = exp010.SUITES[self.suite]["landmark"]
        length = known.get((task_id, state_id), landmark + 10 + 3 * task_id)
        self.success_at = None if self.fails else length
        self.rng = np.random.default_rng([task_id, state_id])

    def predict_chunk(self, observation):
        chunk = super().predict_chunk(observation)
        if self.probe.active:
            self.probe.paths = paths(self.rng, 0.3 + 0.1 * (SIGNAL["on"] and self.fails and chunk >= 40))
        return chunk

    def fixtures(self):
        return {}

    def close(self):
        pass


@pytest.fixture
def stub(monkeypatch):
    SIGNAL["on"] = True
    monkeypatch.setattr(exp010, "LiberoRollout", Runner)
    monkeypatch.setattr(exp010, "DenoiseProbe", Probe)


def args(tmp_path, *extra):
    return exp010.parse_args(["--out", str(tmp_path / "out"), "--cache", str(tmp_path / "cache"), "--device", "cpu", *extra])


def short_plan(states=6):
    plan = exp010.make_plan(RESULTS, smoke=False)
    return {s: [i for i in items if i["group"] == "calibration"][:20]
            + [i for i in items if i["group"] == "test" and i["state_id"] in exp010.SUITES[s]["states"][:states]]
            for s, items in plan.items()}


def test_plan_matches_document():
    plan = exp010.make_plan(RESULTS, smoke=False)
    count = {s: [sum(i["group"] == g for i in items) for g in ("calibration", "test")] for s, items in plan.items()}
    assert count == {"libero_spatial": [70, 150], "libero_goal": [60, 150], "libero_10": [85, 140]}
    frozen = json.loads((RESULTS / "009c_equal_cost/equal_cost.json").read_text(encoding="utf-8"))["frozen_for_010"]
    for suite, conf in exp010.SUITES.items():
        assert frozen[suite] == dict(timeout_only=conf["timeout_only"], with_alarm=conf["timeout"])
        keys = [(i["task_id"], i["state_id"]) for i in plan[suite]]
        assert len(set(keys)) == len(keys)                                      # проверка не пересекается с калибровкой
    landmarks = json.loads((RESULTS / "007b_timeout_baseline/timeout_baseline.json").read_text(encoding="utf-8"))
    assert landmarks["criterion_d_008"]["landmark_steps"] == {s: c["landmark"] for s, c in exp010.SUITES.items()}
    smoke = exp010.make_plan(RESULTS, smoke=True)
    assert all(len(items) == 4 for items in smoke.values())
    assert not {15} & set(sum((c["states"] for c in exp010.SUITES.values()), []))   # smoke не трогает новые состояния


def test_two_shards_report_and_recheck(tmp_path, stub, capsys):
    plan = short_plan()
    a = args(tmp_path, "--shard", "0/2")
    a.cache.mkdir()
    assert exp010.collect(a, plan, time.monotonic())
    rows, missing = exp010.load(a, plan)
    assert missing == sum(map(len, plan.values())) - len(rows) > 0
    assert exp010.collect(args(tmp_path, "--shard", "1/2"), plan, time.monotonic())
    rows, missing = exp010.load(a, plan)
    assert missing == 0 and len(rows) == 3 * (20 + 60)

    timing = {s: dict(usual=0.26, recorded=0.262, with_shadow=0.6, overhead=0.0077, shadow_overhead=1.3) for s in plan}
    full = exp010.write_report(a.out, rows, missing, {"x": 1}, timing, smoke=False, results=RESULTS)
    v = full["verdict"]
    assert v["A_sees_failure"]["passes"] and v["A_sees_failure"]["auc"] > 0.95
    assert v["B_useful"]["passes"] and v["C_free"]["passes"]
    assert all(r["same_as_before"] == r["episodes"] == 20 for r in full["checks"]["replays"].values())
    for d in full["gain"]["accel3@0.05"]["suites"].values():
        assert d["caught_before_timeout"] > 0.9 * d["fails"] and d["rate_after"] > d["rate_before"]
    # Вердикт полностью восстанавливается из CSV.
    again = exp010.recheck(a.out, RESULTS)
    assert json.loads(json.dumps(again)) == json.loads((a.out / "verdict.json").read_text(encoding="utf-8"))
    assert "Совпадает с записанным: True" in capsys.readouterr().out


def test_no_signal_gives_no_verdict(tmp_path, stub):
    SIGNAL["on"] = False
    plan = short_plan()
    a = args(tmp_path)
    a.cache.mkdir()
    exp010.collect(a, plan, time.monotonic())
    rows, _ = exp010.load(a, plan)
    timing = {"libero_10": dict(overhead=0.2)}
    full = exp010.write_report(a.out, rows, 0, {}, timing, smoke=False, results=RESULTS)
    assert abs(full["verdict"]["A_sees_failure"]["auc"] - 0.5) < 0.15
    assert not any(d["passes"] for d in full["verdict"].values())


def test_smoke_reports_without_judging(tmp_path, stub):
    plan = exp010.make_plan(RESULTS, smoke=True)
    a = args(tmp_path, "--smoke")
    a.cache.mkdir()
    exp010.collect(a, plan, time.monotonic())
    rows, missing = exp010.load(a, plan)
    full = exp010.write_report(a.out, rows, missing, {}, {}, smoke=True, results=RESULTS)
    assert missing == 0 and all(d["passes"] is None for d in full["verdict"].values())


def test_time_budget_and_wrong_paths(tmp_path, stub, monkeypatch):
    plan = short_plan(1)
    a = args(tmp_path, "--hours", "1")
    a.cache.mkdir()
    assert not exp010.collect(a, plan, time.monotonic() - 3601) and not list(a.cache.glob("*.json"))
    monkeypatch.setattr(Runner, "predict_chunk", Arm.predict_chunk)             # перехват молча перестал работать
    with pytest.raises(RuntimeError, match="не те пути"):
        exp010.collect(a, plan, time.monotonic())


def prepared_runner():
    runner = Runner(device="cpu", task_ids=[0], max_steps=520, variants={}, suite="libero_10", lazy_cameras=True)
    runner.configure(2, 20, 1020, "fast")
    return runner


def test_prepare_checks_that_recording_is_harmless(stub, monkeypatch):
    runner = prepared_runner()
    assert exp010.check_probe(runner) == 0 and not runner.probe.active
    timing = exp010.measure(runner, reps=3)
    assert timing["reps"] == 3 and {"usual", "recorded", "with_shadow", "overhead", "shadow_overhead"} <= set(timing)
    assert not runner.probe.active

    shifted = prepared_runner()
    usual = shifted.predict_chunk
    monkeypatch.setattr(shifted, "predict_chunk", lambda observation: usual(observation) + int(shifted.probe.active))
    with pytest.raises(RuntimeError, match="изменила эпизод"):
        exp010.check_probe(shifted)
    assert not shifted.probe.active

    monkeypatch.setattr(Probe, "clear", lambda self: setattr(self, "mismatch", 0.1))
    with pytest.raises(RuntimeError, match="не приводит к исполненному"):
        exp010.check_probe(prepared_runner())


def episode(success, steps, values, alarm=None, suite="libero_10", task=0):
    return dict(suite=suite, group="test", task_id=task, state_id=0, success=success, steps=steps, alarm=alarm,
                series={name: list(values) for name in exp010.SERIES})


def test_calibration_uses_only_steps_before_timeout_and_conformal_rank():
    eps = [episode(True, 200, [1.0] * 5 + [1.0 + 0.1 * i] + [50.0] * 14) for i in range(1, 20)]
    rule = exp010.calibrate(eps, "accel3", 60, 0.05)                           # дикие значения после шага 60 не в счёт
    assert 1.0 < rule["mean"] < 1.3 and rule["episodes"] == 19
    peaks = sorted(max(s for step, s in exp010.cusum(e, "accel3", rule) if step < 60) for e in eps)
    assert rule["threshold"] == peaks[18]                                      # ⌈20·0,95⌉ = 19-й из 19
    assert exp010.calibrate(eps, "accel3", 60, 0.10)["threshold"] == peaks[17]
    assert not [e for e in eps if (a := exp010.alarm_step(e, "accel3", rule)) is not None and a < 60]


def test_alarm_is_causal_and_known_before_chunk():
    rule = dict(mean=1.0, slack=0.1, threshold=0.5)
    e = episode(False, 60, [1.0, 1.0, 1.4, 1.4, 9.0, 9.0])
    assert [round(s, 2) for _, s in exp010.cusum(e, "accel3", rule)] == [0, 0, 0.3, 0.6, 8.5, 16.4]
    assert exp010.alarm_step(e, "accel3", rule) == 30
    e["series"]["accel3"][3] = None                                            # пропущенная оценка не ломает сумму
    assert exp010.alarm_step(e, "accel3", rule) == 40


def test_landmark_auc_ignores_length_and_finished_episodes():
    """Сигнал растёт со временем одинаково у всех: за весь эпизод он «угадал» бы неудачи по длине."""
    rule = {"accel3": dict(mean=0.0, slack=0.0, threshold=1.0)}["accel3"]
    eps = [episode(False, 520, np.ones(52)) for _ in range(6)] + [episode(True, 250 + 10 * i, np.ones(30)) for i in range(5)]
    eps += [episode(True, 100, np.ones(10) * 9) for _ in range(4)]             # закончились до шага W
    table = exp010.wins(eps, "accel3", rule, 237)["table"]
    assert table.shape == (6, 5) and (table == 0.5).all()


def test_gain_agrees_with_equal_cost_and_counts_losses():
    rules = {s: dict(mean=0.0, slack=0.0, threshold=5.5) for s in exp010.SUITES}
    eps = []
    for suite, conf in exp010.SUITES.items():
        eps += [episode(False, conf["limit"], np.ones(60), suite=suite) for _ in range(5)]          # тревога на шаге 50
        eps += [episode(True, conf["timeout"] - 5, np.zeros(60), suite=suite) for _ in range(5)]
        eps += [episode(True, 90, np.ones(9), suite=suite, alarm=None)]                             # ложная тревога
    d = exp010.gain_report(eps, "accel3", rules, reps=300)
    for suite, conf in exp010.SUITES.items():
        s = d["suites"][suite]
        assert (s["caught_before_timeout"], s["false_alarms"], s["lost_before"], s["lost_after"]) == (5, 1, 0, 1)
        group = [dict(e, alarm=None if e["steps"] == conf["timeout"] - 5 else 50) for e in eps if e["suite"] == suite]
        assert s["rate_after"] == pytest.approx(equal_cost.rate(group, conf["timeout"], True))
        assert s["rate_before"] == pytest.approx(equal_cost.rate(group, conf["timeout"], False))
    assert d["gain_pct"] == pytest.approx(np.mean([s["gain_pct"] for s in d["suites"].values()]))
    assert d["ci95"][0] < d["gain_pct"] < d["ci95"][1]


def test_stored_verdict_is_reproducible_from_tables():
    out = RESULTS / "010_denoise_accel"
    stored = json.loads((out / "verdict.json").read_text(encoding="utf-8"))
    fresh = exp010.analyze(exp010.read_tables(out), 0, stored["timing"], smoke=False, mismatch=0.0)
    for name, key in (("A_sees_failure", "auc"), ("B_useful", "gain_pct")):
        assert fresh["verdict"][name]["passes"] is stored["verdict"][name]["passes"] is True
        assert fresh["verdict"][name][key] == pytest.approx(stored["verdict"][name][key])
        assert fresh["verdict"][name]["ci95"] == pytest.approx(stored["verdict"][name]["ci95"])
