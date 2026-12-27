"""Проверки 009c: выработка при остановке, выбор T и сравнение сигнала с лучшим тайм-аутом."""
import json
from pathlib import Path

import pytest

from vla_replan import equal_cost as ec

RESULTS = Path(__file__).resolve().parents[1] / "results"


def ep(success, steps, alarm=None, suite="libero_10"):
    return dict(suite=suite, success=success, steps=steps, alarm=alarm)


def test_rate_counts_kept_successes_and_spent_steps():
    eps = [ep(True, 100), ep(True, 300), ep(False, 500, alarm=80), ep(True, 90, alarm=50)]
    # T=200: успех за 300 шагов потерян, неудача стоит 200 шагов.
    assert ec.rate(eps, 200, False) == pytest.approx(1000 * 2 / (100 + 200 + 200 + 90))
    # С сигналом неудача стоит 80 шагов, но ложная тревога теряет успех за 90 шагов.
    assert ec.rate(eps, 200, True) == pytest.approx(1000 * 1 / (100 + 200 + 80 + 50))
    # Успех ровно в шаг T не потерян.
    assert ec.rate([ep(True, 200)], 200, False) == pytest.approx(5)


def test_shorter_timeout_beats_signal_that_is_only_slightly_early():
    """Случай, который пропускал критерий D: тревога раньше T, но короткий тайм-аут ещё раньше."""
    eps = [ep(True, 100) for _ in range(10)] + [ep(False, 500, alarm=350) for _ in range(10)]
    assert ec.best_timeout(eps, False, 500) == 100
    d = ec.compare(eps, timeout_only=100, with_alarm=400, reps=200)
    assert d["gain_pct"] < 0 and d["ci95"][1] < 0


def test_useful_signal_gains_and_keeps_late_successes():
    eps = [ep(True, 100) for _ in range(10)] + [ep(True, 390) for _ in range(20)] + \
          [ep(False, 500, alarm=60) for _ in range(20)]
    only, both = ec.best_timeout(eps, False, 500), ec.best_timeout(eps, True, 500)
    d = ec.compare(eps, only, both, reps=300)
    assert both == 390 and d["lost_with_alarm"] == 0
    assert d["gain_pct"] > 0 and d["ci95"][0] > 0


def test_alarm_on_last_step_is_not_an_alarm():
    assert ec.before_end(ep(True, 90), 90)["alarm"] is None
    assert ec.before_end(ep(True, 90), 89.0)["alarm"] == 89


def test_repeated_tasks_replace_broken_ones():
    eps = [e for e in ec.load_009(RESULTS) if e["suite"] == "libero_10"]
    assert len(eps) == 200 and sum(e["success"] for e in eps) == 85
    assert max(e["steps"] for e in eps) == 520


def test_stored_report_is_reproducible():
    stored = json.loads((RESULTS / "009c_equal_cost/equal_cost.json").read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(ec.analyze(RESULTS)))
    assert fresh["frozen_for_010"] == stored["frozen_for_010"]
    for suite, d in stored["suites"].items():
        assert fresh["suites"][suite]["gain_pct"] == pytest.approx(d["gain_pct"])
        assert fresh["suites"][suite]["ci95"] == pytest.approx(d["ci95"])
