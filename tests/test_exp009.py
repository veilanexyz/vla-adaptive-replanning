"""Проверки эксперимента 009 без модели и симулятора."""
import json
import time

import numpy as np
import pandas as pd
import pytest

from test_backtrack import Arm
from vla_replan import exp009


def circle(step):
    return [np.cos(step / 10), np.sin(step / 10), 0, 0, 0, 0, -1.0]


def chatter(step):
    return [np.cos(step / 10), np.sin(step / 10), 0, 0, 0, 0, 1.0 if step // 8 % 2 else -1.0]


class Runner(Arm):
    """Задача 0 — дребезг до отката, после него успех; 1 — быстрый успех; 2 — неудача без сигналов."""
    log = []

    def __init__(self, *, device, task_ids, max_steps, variants, suite, lazy_cameras):
        assert lazy_cameras
        self.lazy_cameras, self.broken, self.drifting, self.resets = lazy_cameras, False, False, 0
        self.max_steps, self.suite = max_steps, suite
        self.variant_info = {"fast": {"precision": "fp16", "num_steps": 3}}
        super().__init__(circle)

    def configure(self, task_id, state_id, seed, variant):
        self.task_id, self.state_id, self.task = task_id, state_id, f"task {task_id}"
        self.plan = chatter if task_id == 0 else circle

    def reset(self):
        Runner.log.append((self.suite, self.task_id, self.state_id))
        self.returned = 0
        self.resets += 1
        return super().reset()

    def fixtures(self):
        return {"cabinet": [0.0, 0.3, 0.9 + 0.001 * self.resets * self.drifting]}

    def step(self, action):
        moved_back = len(self.sent) >= 1 and np.dot(self.sent[-1][:2], np.asarray(action)[0, :2]) < 0
        self.returned += moved_back
        observation, _, _ = super().step(action)
        done = (self.task_id == 1 and len(self.sent) >= 90
                or self.task_id == 0 and self.returned and len(self.sent) >= 260)
        return observation, done, done

    def action_scale(self):
        return [0.05] * 3 + [0.5] * 3

    def with_images(self, observation):
        shade = 1 + len(self.sent) + (self.lazy_cameras and self.broken)
        return {"pixels": {"image": np.full((1, 4, 4, 3), shade, dtype=np.uint8)}}

    def close(self):
        pass


@pytest.fixture
def stub(monkeypatch):
    Runner.log = []
    monkeypatch.setattr(exp009, "LiberoRollout", Runner)


def args(tmp_path, *extra):
    return exp009.parse_args(["--out", str(tmp_path / "out"), "--cache", str(tmp_path / "cache"),
                              "--device", "cpu", *extra])


def test_plan_uses_only_new_states(tmp_path):
    a = exp009.parse_args([])
    assert {s: (len(t), t[0]) for s, t in a.plan_map.items()} == {
        "libero_object": (10, [46, 47, 48, 49]), "libero_10": (10, list(range(20, 40)))}
    for bad in (["--plan", "libero_10:0-9:15-19"], ["--plan", "libero_goal:0-9:30-31"], ["--shard", "2/2"],
                ["--shard", "x"]):
        with pytest.raises(SystemExit):
            exp009.parse_args(bad)


def test_shards_split_plan_and_keep_tasks_balanced(tmp_path):
    parts = [exp009.episodes(exp009.parse_args(["--shard", f"{i}/2"]), "libero_10") for i in range(2)]
    whole = exp009.episodes(exp009.parse_args([]), "libero_10")
    assert not set(parts[0]) & set(parts[1]) and set(parts[0]) | set(parts[1]) == set(whole) and len(whole) == 200
    assert whole[:10] == [(t, 20) for t in range(10)]
    for part in parts:
        assert len(part) == 100 and {t: sum(x == t for x, _ in part) for t in range(10)} == dict.fromkeys(range(10), 10)


def test_collect_skips_identical_runs_and_reports(tmp_path, stub):
    a = args(tmp_path, "--plan", "libero_object:0-2:46-46,libero_10:0-2:20-21")
    (tmp_path / "cache").mkdir()
    assert exp009.collect(a, time.monotonic())
    names = {p.stem for p in a.cache.glob("*.json")}
    # Задача 0: тревога и тайм-аут -> три прогона; 1: только none; 2: без тревоги, но дольше тайм-аута.
    assert names == {f"{s}_{m}" for s in ("libero_object_t0_s46", "libero_10_t0_s20", "libero_10_t0_s21")
                     for m in ("none", "alarm", "timer")} | {
        f"{s}_none" for s in ("libero_object_t1_s46", "libero_10_t1_s20", "libero_10_t1_s21")} | {
        f"{s}_{m}" for s in ("libero_object_t2_s46", "libero_10_t2_s20", "libero_10_t2_s21")
        for m in ("none", "timer")}
    runs = len(Runner.log)
    assert exp009.collect(a, time.monotonic()) and len(Runner.log) == runs      # всё взято из кэша

    eps, missing = exp009.load(a)
    assert len(eps) == 9 and missing == 0
    full = exp009.write_report(a.out, eps, missing, {"x": 1}, smoke=False)
    long = full["summary"]["libero_10"]
    assert [long[m]["successes"] for m in exp009.METHODS] == [2, 4, 4]
    assert full["paired"]["libero_10"]["extended"]["alarm_vs_none"]["rescued"] == 2
    assert full["paired"]["libero_10"]["extended"]["alarm_vs_timer"]["net_pp"] == 0
    # Откат по тревоге укладывается в штатный лимит, успех при нём считается отдельно.
    assert long["none"]["successes_standard"] == 2 and long["alarm"]["successes_standard"] == 4
    assert full["checks"] == dict(prefix_same=9, prefix_total=9, online_equals_offline=9, episodes=9, missing=0)
    assert full["by_first_signal"]["libero_10"]["chatter"]["episodes"] == 2
    v = full["verdict"]
    assert not v["A_retreat_helps"]["passes"]            # +33 п.п., но 2 пары мало для p < 0.05
    assert not v["B_signal_beats_timer"]["passes"] and v["C_safe"]["passes"] and v["D_arm_returns"]["passes"]
    table = pd.read_csv(a.out / "episodes.csv")
    assert len(table) == 27 and table[table.shared == 1].method.value_counts().to_dict() == {"alarm": 6, "timer": 3}
    moves = pd.read_csv(a.out / "retreats.csv")
    assert set(moves.signal) == {"chatter", "timer"} and (moves[~moves.interrupted].error_m < 0.02).all()
    json.loads((a.out / "signals.json").read_text())


def test_time_budget_and_incomplete_cache(tmp_path, stub):
    a = args(tmp_path, "--plan", "libero_10:0-2:20-20", "--hours", "1")
    a.cache.mkdir()
    assert not exp009.collect(a, time.monotonic() - 3601) and not list(a.cache.glob("*.json"))
    exp009.collect(a, time.monotonic())
    exp009.cache_path(a.cache, "libero_10", 0, 20, "timer").unlink()     # прогон оборвался на середине
    eps, missing = exp009.load(a)
    assert [e["task_id"] for e in eps] == [1, 2] and missing == 1


def test_smoke_forces_retreat_in_every_episode(tmp_path, stub):
    a = args(tmp_path, "--smoke")
    a.plan_map = {"libero_10": {2: [20]}}
    a.cache.mkdir()
    exp009.collect(a, time.monotonic())
    (e,), _ = exp009.load(a)
    assert e["alarm"]["retreats"][0]["step"] == 110 and e["timer"]["retreats"][0]["step"] == 130
    assert not e["alarm"]["retreats"][0]["interrupted"] and e["alarm"]["steps"] == 240
    full = exp009.analyze([e], 0, True)
    assert full["checks"]["prefix_same"] == 2 and full["checks"]["online_equals_offline"] is None


def test_wrong_controller_scale_is_rejected(tmp_path, stub, monkeypatch):
    monkeypatch.setattr(Runner, "action_scale", lambda self: [0.1] * 3 + [0.5] * 3)
    a = args(tmp_path, "--plan", "libero_10:1-1:20-20")
    a.cache.mkdir()
    with pytest.raises(RuntimeError, match="Масштаб"):
        exp009.collect(a, time.monotonic())


def test_camera_check_rejects_different_frames():
    runner = Runner(device="cpu", task_ids=[2], max_steps=240, variants={}, suite="libero_10", lazy_cameras=True)
    runner.configure(2, 20, 1020, "fast")
    slow, fast = exp009.check_cameras(runner)
    assert slow >= 0 and fast >= 0 and runner.lazy_cameras
    runner.broken = True
    with pytest.raises(RuntimeError, match="Кадры"):
        exp009.check_cameras(runner)


def test_changed_scene_is_rejected(tmp_path, stub, monkeypatch):
    runner = Runner(device="cpu", task_ids=[0], max_steps=240, variants={}, suite="libero_10", lazy_cameras=True)
    runner.configure(0, 20, 1020, "fast")
    assert exp009.check_scene(runner) == {"cabinet": [0.0, 0.3, 0.9]}
    runner.drifting = True
    with pytest.raises(RuntimeError, match="Сцена меняется"):
        exp009.check_scene(runner)
    monkeypatch.setattr(Runner, "fixtures", lambda self: {"cabinet": [self.resets]})
    a = args(tmp_path, "--plan", "libero_10:0-0:20-20")
    a.cache.mkdir()
    with pytest.raises(RuntimeError, match="отличается от none"):
        exp009.collect(a, time.monotonic())


def test_task_filter(tmp_path):
    a = args(tmp_path, "--plan", "libero_10:0-9:20-39", "--tasks", "3,8,9")
    assert sorted(a.plan_map["libero_10"]) == [3, 8, 9] and len(exp009.episodes(a, "libero_10")) == 60
    with pytest.raises(SystemExit):
        args(tmp_path, "--plan", "libero_10:0-2:20-39", "--tasks", "9")


def fake(state, none, alarm, timer, suite="libero_10", none_alarm=True):
    def row(success):
        return dict(success=success, steps=300 if success else 980, alarms=[[250, "chatter"]] if none_alarm else [],
                    retreats=[], wall_s=1.0)
    return dict(suite=suite, task_id=0, state_id=state, none=row(none), alarm=row(alarm), timer=row(timer),
                shared=list(exp009.METHODS[1:]))


def test_verdict_thresholds():
    # 10 спасено, 1 сломан из 100: +9 п.п., p = 0.012.
    eps = ([fake(i, False, True, False) for i in range(10)] + [fake(10, True, False, True)]
           + [fake(i, True, True, True) for i in range(11, 50)] + [fake(i, False, False, False) for i in range(50, 100)])
    v = exp009.analyze(eps, 0, True)["verdict"]
    assert v["A_retreat_helps"]["passes"] and v["A_retreat_helps"]["net_pp"] == 9.0
    assert v["B_signal_beats_timer"]["passes"]
    assert v["C_safe"] == dict(passes=True, broken=1, none_successes=40)
    assert v["D_arm_returns"]["passes"] is None                # откатов нет — судить не о чем
    # 4 спасено из 100: ниже порога в 5 п.п. и незначимо.
    small = eps[:4] + eps[11:]
    v = exp009.analyze(small, 0, True)["verdict"]
    assert not v["A_retreat_helps"]["passes"]
    broken = [fake(i, True, i >= 3, True) for i in range(20)]
    assert not exp009.analyze(broken, 0, True)["verdict"]["C_safe"]["passes"]


def test_combine_drops_affected_tasks(tmp_path, stub):
    from vla_replan import combine009
    a = args(tmp_path, "--plan", "libero_10:0-3:20-21")
    a.cache.mkdir()
    exp009.collect(a, time.monotonic())
    eps, missing = exp009.load(a)
    exp009.write_report(a.out, eps, missing, {}, smoke=False)
    first = combine009.combine(a.out)["suites"]["libero_10"]
    assert first["tasks"] == [0, 1, 2] and first["episodes"] == 6
    assert first["paired"]["extended"]["alarm_vs_none"]["rescued"] == 2 and first["alarmed"]["episodes"] == 2
    b = exp009.parse_args(["--out", str(tmp_path / "again"), "--cache", str(tmp_path / "cache2"), "--device", "cpu",
                           "--plan", "libero_10:0-9:20-21", "--tasks", "3,8,9"])
    b.cache.mkdir()
    exp009.collect(b, time.monotonic())
    eps, missing = exp009.load(b)
    exp009.write_report(b.out, eps, missing, {}, smoke=False)
    both = combine009.combine(a.out, b.out)["suites"]["libero_10"]
    assert both["tasks"] == [0, 1, 2, 3, 8, 9] and both["episodes"] == 12
    combine009.main([str(a.out), str(b.out)])
    assert (b.out / "combined.json").exists()
    with pytest.raises(ValueError):
        combine009.combine(a.out, a.out)
