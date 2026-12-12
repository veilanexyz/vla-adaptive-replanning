"""Проверки онлайн-детектора неудачи по дребезгу захвата."""
import json

from vla_replan import detector as d


def test_after_first_counts_only_window_after_first_toggle():
    toggles = [50, 52, 55, 60, 200]
    assert d.alarm_step(toggles, "after_first", {"W": 10, "k": 3}) == 60
    assert d.alarm_step(toggles, "after_first", {"W": 9, "k": 3}) is None


def test_sliding_window_finds_dense_burst_anywhere():
    toggles = [50, 120, 121, 123, 125]
    assert d.alarm_step(toggles, "sliding", {"W": 10, "k": 4}) == 125
    assert d.alarm_step(toggles, "sliding", {"W": 5, "k": 4}) is None


def test_sustained_separates_short_bursts_from_long_chatter():
    success_like = [50, 52, 55, 130, 132, 135]                  # захват и отпускание
    failure_like = list(range(60, 200, 12))                    # дребезг без длинных пауз
    p = {"G": 15, "D": 60}
    assert d.alarm_step(success_like, "sustained", p) is None
    alarm = d.alarm_step(failure_like, "sustained", p)
    assert alarm is not None and alarm - 60 >= 60
    assert d.alarm_step([], "sustained", p) is None


def test_select_respects_false_alarm_limit_and_evaluate_runs(tmp_path):
    eps = {}
    for s in range(3, 13):
        eps[f"fast_10,0,{s}"] = [1, 120, [50, 52, 130]]
        eps[f"base_10,0,{s}"] = [0, 280, list(range(60, 280, 10))]
    path = tmp_path / "gripper_toggles.json"
    path.write_text(json.dumps(eps))
    loaded = d.load(path)
    chosen = d.select(loaded, "sustained", max_fpr=0.0)
    assert chosen is not None
    _, s = chosen
    assert s.false_alarms == 0 and s.caught == s.fails == 10
    res = d.evaluate(loaded, {3, 4, 5, 6, 7}, 0.05)
    assert res["rules"]["sustained"]["global"]["test"]["tpr"] == 1.0
    assert set(res["leave_one_task_out"]["sliding"]) == {0}
