"""Проверки офлайн-анализа 007b: тайм-аут как детектор, утечка длины в AUC, критерий D для 008."""
import json
from pathlib import Path

import pytest
from test_exp008 import Runner

from vla_replan import exp005, exp008
from vla_replan import timeout_baseline as tb

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_compare_counts_only_alarms_before_end_and_timeout():
    eps = [dict(success=False, steps=280, alarm=100), dict(success=False, steps=280, alarm=200),
           dict(success=False, steps=280, alarm=None), dict(success=False, steps=280, alarm=280),
           dict(success=True, steps=160, alarm=155), dict(success=True, steps=90, alarm=None)]
    r = tb.compare(eps, timeout=150)
    assert (r["monitor_caught"], r["monitor_false"]) == (2, 1)       # тревога на последнем шаге не в счёт
    assert (r["timeout_caught"], r["timeout_false"]) == (4, 1)
    assert (r["earlier_caught"], r["earlier_false"], r["median_lead_steps"]) == (1, 0, 50)


def test_whole_episode_auc_leaks_length_and_landmark_does_not():
    # Сигнал одинаково растёт со временем у всех: об исходе он не знает ничего, кроме длины.
    def ep(success, steps):
        return dict(success=success, steps=steps, scores=[(s, float(s)) for s in range(10, steps, 10)])
    eps = [ep(False, 280) for _ in range(5)] + [ep(True, n) for n in (90, 100, 110, 120)]
    assert tb.prefix_auc(eps, None)["auc"] == 1.0
    at = tb.prefix_auc(eps, 80)
    assert at["auc"] == 0.5 and (at["fails"], at["successes"]) == (5, 4)
    assert tb.prefix_auc(eps, 105)["successes"] == 2                 # уже закончившиеся исключены


def test_quantile_and_chatter_scores():
    assert tb.quantile([5, 1, 3, 2, 4], 0.95) == 5 and tb.quantile(list(range(1, 101)), 0.95) == 95
    assert tb.chatter_scores([10, 20, 60, 70]) == [(10, 0.0), (20, 10.0), (60, 0.0), (70, 10.0)]


def test_analysis_matches_committed_file_and_journal_numbers():
    report = json.loads(json.dumps(tb.analyze(RESULTS)))
    assert report == json.loads((RESULTS / "007b_timeout_baseline/timeout_baseline.json").read_text())
    total = {s: d["total"] for s, d in report["monitor_vs_timeout"].items()}
    assert {s: (t["earlier_caught"], t["fails"]) for s, t in total.items()} == {
        "libero_spatial": (1, 30), "libero_goal": (3, 20), "libero_10": (17, 46), "libero_object": (25, 28)}
    assert report["reactions_004"]["alarmed_failures"] == 4


def test_criterion_d_reads_exp008_report(tmp_path, monkeypatch):
    monkeypatch.setattr(exp005, "LiberoRollout", Runner)
    a = exp005.parse_args(["--out", str(tmp_path / "out"), "--cache", str(tmp_path / "runs"),
                           "--plan", "libero_goal:0-1:15-17"])
    a.cache.mkdir()
    rows = exp005.collect(a, profile=True, samples=exp008.SAMPLES)
    exp008.write_report(a.out, rows, {"x": 1}, {"libero_goal": {"1": 0.25, "4": 0.4}})
    frozen = dict(timeouts={"libero_goal": 75}, landmark_steps={"libero_goal": 30})
    late = tb.check_008(a.out, dict(frozen, timeouts={"libero_goal": 10}))
    assert late["spread"]["passes"] is False                         # тайм-аут раньше любого сигнала
    d = tb.check_008(a.out, frozen)
    assert d["spread"]["fails"] == 1 and d["drift"]["fails"] == 3    # отложенные состояния / все
    assert d["spread"]["gain_pp"] == pytest.approx(100.0) and d["spread"]["passes"] is True
    assert d["auc_at_landmark"]["spread"]["libero_goal"]["auc"] == 1.0
