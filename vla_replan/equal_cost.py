"""Офлайн-проверка 009c: окупаются ли сигналы неудачи против лучшего тайм-аута.

Критерий D из 008 считал неудачи, пойманные раньше тайм-аута T. Он слишком мягкий: чуть более короткий
тайм-аут тоже ловит всё раньше T, и сигнал нужно сравнивать с ним. Здесь одна мера учитывает и ранние
тревоги, и потерянные успехи:

    выработка = сохранённые успехи на 1000 шагов симулятора, если эпизод прерывается по тревоге или в шаг T.

T выбирается отдельно для «только тайм-аут» и «сигнал + тайм-аут» на одних данных, сравнение — на других,
на одних и тех же эпизодах. Отсюда же берутся замороженные T для 010.

    python -m vla_replan.equal_cost
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from . import timeout_baseline as tb
from .pilot import write_json

LIMITS = {"libero_spatial": 280, "libero_goal": 300, "libero_10": 520, "libero_object": 280}
FIRST_TIMEOUT = 40
REPS = 4000
BROKEN_SCENE = (3, 8, 9)          # Long в 009: сцена менялась от запуска к запуску, берём повтор 009b


def rate(eps: list[dict], timeout: int, use_alarm: bool) -> float:
    """Успехи на 1000 шагов. eps: success, steps, alarm (шаг тревоги или None)."""
    kept = total = 0
    for e in eps:
        stop = timeout
        if use_alarm and e["alarm"] is not None:
            stop = min(stop, e["alarm"])
        total += min(e["steps"], stop)
        kept += bool(e["success"]) and e["steps"] <= stop
    return 1000 * kept / total


def best_timeout(eps: list[dict], use_alarm: bool, limit: int) -> int:
    """T с наибольшей выработкой; при равенстве — меньший."""
    return max(range(FIRST_TIMEOUT, limit + 1), key=lambda t: (rate(eps, t, use_alarm), -t))


def compare(eps: list[dict], timeout_only: int, with_alarm: int, reps: int = REPS, seed: int = 0) -> dict:
    """Разница выработки в процентах; 95% интервал — парный бутстрэп по эпизодам."""
    def gain(group: list[dict]) -> float:
        return 100 * (rate(group, with_alarm, True) / rate(group, timeout_only, False) - 1)

    rng, values = random.Random(seed), []
    for _ in range(reps):
        sample = rng.choices(eps, k=len(eps))
        if any(e["success"] and e["steps"] <= timeout_only for e in sample):
            values.append(gain(sample))
    values.sort()
    succ = [e for e in eps if e["success"]]
    alarm = [e["alarm"] if e["alarm"] is not None else math.inf for e in succ]
    return dict(
        episodes=len(eps), fails=len(eps) - len(succ), successes=len(succ),
        timeout_only=timeout_only, timeout_with_alarm=with_alarm,
        rate_full=rate(eps, max(e["steps"] for e in eps), False),
        rate_timeout=rate(eps, timeout_only, False), rate_with_alarm=rate(eps, with_alarm, True),
        lost_timeout=sum(e["steps"] > timeout_only for e in succ),
        lost_with_alarm=sum(e["steps"] > min(with_alarm, a) for e, a in zip(succ, alarm)),
        gain_pct=gain(eps), ci95=[values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]])


def before_end(e: dict, alarm: float | None) -> dict:
    return dict(suite=e["suite"], success=e["success"], steps=e["steps"],
                alarm=int(alarm) if alarm is not None and alarm < e["steps"] else None)


def load_008(results: Path) -> list[dict]:
    rows = tb.read_csv(results / "008_sample_spread/episodes_compact.csv")
    return [before_end(dict(suite=r["suite"], success=r["success"] == "1", steps=int(r["steps"])),
                       tb.earliest(tb.number(r["monitor_alarm"]), tb.number(r["drift_alarm"]))) for r in rows]


def load_009(results: Path) -> list[dict]:
    """Вариант none, обрезанный до штатного лимита. Long: дребезг, зависание, расхождение; Object: первые два."""
    eps = []
    for folder, repeat in (("009_backtrack", False), ("009b_fixed_scene", True)):
        for r in tb.read_csv(results / folder / "episodes.csv"):
            broken = r["suite"] == "libero_10" and int(r["task_id"]) in BROKEN_SCENE
            if r["method"] != "none" or broken != repeat:
                continue
            steps = min(int(r["steps"]), LIMITS[r["suite"]])
            eps.append(before_end(dict(suite=r["suite"], success=r["success_standard"] == "1", steps=steps),
                                  tb.number(r["first_alarm"])))
    return eps


def analyze(results: Path) -> dict:
    e5 = tb.load_suites(results / "005_detector_transfer", ("first_alarm", "stall_alarm"))
    e6 = tb.load_suites(results / "006_two_signal_monitor", ("either_alarm",))
    e7 = tb.load_007(results)
    early = [before_end(e, e["alarm"]) for e in e5 + e6 + e7]                        # монитор 006
    drift7 = [before_end(e, tb.earliest(e["alarm"], e["drift_alarm"])) for e in e7]  # монитор + расхождение
    e8, e9 = load_008(results), load_009(results)
    e3 = tb.load_003(results)
    calib3 = tb.OBJECT_CALIBRATION_STATES

    out, frozen = {}, {}
    for suite in tb.TIMEOUTS:
        def pick(eps: list[dict]) -> list[dict]:
            return [e for e in eps if e["suite"] == suite]
        limit, tune, test = LIMITS[suite], pick(early), pick(e8 + e9)
        t_only, t_alarm = best_timeout(tune, False, limit), best_timeout(tune, True, limit)
        out[suite] = dict(
            tuned_on="005–007", tested_on="008–009" if suite == "libero_10" else "008",
            signals="дребезг + зависание + расхождение", **compare(test, t_only, t_alarm),
            same_timeout=compare(test, t_only, t_only), best_on_test=compare(
                test, best_timeout(test, False, limit), best_timeout(test, True, limit)))
        # Для 010: тайм-аут — по всем прошлым длинам, сигнал — там, где записано расхождение.
        frozen[suite] = dict(timeout_only=best_timeout(tune + test, False, limit),
                             with_alarm=best_timeout(pick(drift7) + test, True, limit))
    objects = [dict(suite="libero_object", **{k: e[k] for k in ("success", "steps", "alarm")})
               for e in e3 if e["method"] == "fast_10" and e["state_id"] not in calib3]
    objects += [dict(suite="libero_object", **{k: e[k] for k in ("success", "steps", "alarm")})
                for e in tb.load_004(results)]
    test = [before_end(e, e["alarm"]) for e in objects + [e for e in e6 if e["suite"] == "libero_object"]]
    test += [e for e in e9 if e["suite"] == "libero_object"]
    tune = [before_end(dict(suite="libero_object", success=e["success"], steps=e["steps"]), e["alarm"])
            for e in e3 if e["state_id"] in calib3]
    limit = LIMITS["libero_object"]
    t_only, t_alarm = best_timeout(tune, False, limit), best_timeout(tune, True, limit)
    out["libero_object"] = dict(
        tuned_on="003, состояния 3–7", tested_on="003 (fast_10, 8–12), 004, 006, 009", signals="дребезг + зависание",
        **compare(test, t_only, t_alarm), same_timeout=compare(test, t_only, t_only),
        best_on_test=compare(test, best_timeout(test, False, limit), best_timeout(test, True, limit)))
    return dict(suites=out, frozen_for_010=frozen)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("results/009c_equal_cost"))
    a = p.parse_args(argv)
    report = analyze(a.results)
    a.out.mkdir(parents=True, exist_ok=True)
    write_json(a.out / "equal_cost.json", report)
    for suite, d in report["suites"].items():
        print(f"{suite:15s} {d['episodes']} эп. | до лимита {d['rate_full']:.2f} | тайм-аут T={d['timeout_only']}: "
              f"{d['rate_timeout']:.2f}, потеряно {d['lost_timeout']}/{d['successes']} | сигнал + "
              f"T={d['timeout_with_alarm']}: {d['rate_with_alarm']:.2f}, потеряно {d['lost_with_alarm']} | "
              f"{d['gain_pct']:+.1f}% [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]")
        for name in ("same_timeout", "best_on_test"):
            v = d[name]
            print(f"{'':15s}   {name}: T={v['timeout_only']}/{v['timeout_with_alarm']}, {v['gain_pct']:+.1f}% "
                  f"[{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}]")
    print(json.dumps(report["frozen_for_010"], ensure_ascii=False))


if __name__ == "__main__":
    main()
