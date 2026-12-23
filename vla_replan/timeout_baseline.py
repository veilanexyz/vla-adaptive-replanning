"""Офлайн-проверка 007b: сигналы неудачи против простого тайм-аута и без утечки длины эпизода.

Неудача в LIBERO — это эпизод, дошедший до лимита шагов. Отсюда две ловушки:
1. Тайм-аут «эпизод идёт дольше T» ловит все неудачи по построению. Сигнал полезен как детектор,
   только если срабатывает РАНЬШЕ тайм-аута с сопоставимой долей ложных тревог.
2. Максимум любого сигнала за весь эпизод у неудач выше просто потому, что они длиннее. Честный AUC
   считается на фиксированном шаге W: только эпизоды, которые ещё идут, и только оценки до шага W.

    python -m vla_replan.timeout_baseline                              # пересчёт 003–007
    python -m vla_replan.timeout_baseline --check-008 results/008_sample_spread
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path

from .detector import alarm_step
from .exp003 import mcnemar_exact_p
from .exp007 import TIMEOUTS, sustained_drift
from .pilot import write_json

CHATTER = {"G": 30, "D": 80}
OBJECT_CALIBRATION_STATES = range(3, 8)
DRIFT_THRESHOLD = 1.435004472732544
# Критерий D эксперимента 008 (docs/plan.md, записан до получения результатов 008).
D_QUANTILE = 0.95
D_MIN_GAIN_PP = 10.0
D_MAX_FPR = 0.10


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return list(csv.DictReader(source))


def number(text: str) -> float | None:
    return float(text) if text not in ("", None) else None


def earliest(*steps: float | None) -> float | None:
    known = [s for s in steps if s is not None]
    return min(known) if known else None


def compare(eps: list[dict], timeout: int) -> dict:
    """Монитор и тайм-аут как детекторы. eps: success, steps, alarm (шаг тревоги или None)."""
    fails = [e for e in eps if not e["success"]]
    succ = [e for e in eps if e["success"]]

    def fired(e: dict, before: float = math.inf) -> bool:
        return e["alarm"] is not None and e["alarm"] < min(e["steps"], before)

    early = [e for e in fails if fired(e, timeout)]
    return dict(
        timeout=timeout, fails=len(fails), successes=len(succ),
        monitor_caught=sum(map(fired, fails)), monitor_false=sum(map(fired, succ)),
        timeout_caught=sum(e["steps"] > timeout for e in fails),
        timeout_false=sum(e["steps"] > timeout for e in succ),
        earlier_caught=len(early), earlier_false=sum(fired(e, timeout) for e in succ),
        median_lead_steps=statistics.median(timeout - e["alarm"] for e in early) if early else None)


def add(parts: list[dict]) -> dict:
    keys = [k for k in parts[0] if k not in ("timeout", "median_lead_steps")]
    return {k: sum(p[k] for p in parts) for k in keys}


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def auc_ci(pos: list[float], neg: list[float], reps: int = 2000, seed: int = 0) -> list[float] | None:
    """95% интервал бутстрэпом по эпизодам (отдельно неудачи и успехи)."""
    if len(pos) < 2 or len(neg) < 2:
        return None
    rng = random.Random(seed)
    values = sorted(auc(rng.choices(pos, k=len(pos)), rng.choices(neg, k=len(neg))) for _ in range(reps))
    return [values[int(0.025 * reps)], values[int(0.975 * reps) - 1]]


def prefix_auc(eps: list[dict], at_step: int | None) -> dict:
    """AUC максимума сигнала. at_step=None — за весь эпизод (с утечкой длины); иначе — на шаге W."""
    alive = eps if at_step is None else [e for e in eps if e["steps"] > at_step]
    pos, neg = [], []
    for e in alive:
        values = [v for step, v in e["scores"] if at_step is None or step <= at_step]
        (neg if e["success"] else pos).append(max(values, default=0.0))
    return dict(at_step=at_step, fails=len(pos), successes=len(neg), auc=auc(pos, neg), ci95=auc_ci(pos, neg))


def chatter_scores(toggles: list[int], gap: int = CHATTER["G"]) -> list[tuple[int, float]]:
    """Длина текущей серии дребезга на каждом переключении (непрерывная версия правила sustained)."""
    out, start, prev = [], None, None
    for t in toggles:
        if prev is None or t - prev > gap:
            start = t
        out.append((t, float(t - start)))
        prev = t
    return out


def median_success(eps: list[dict]) -> int:
    return int(statistics.median(e["steps"] for e in eps if e["success"]))


def quantile(values: list[int], q: float) -> int:
    """Наименьшее наблюдённое значение, которого не превышает доля q выборки."""
    ordered = sorted(values)
    return ordered[math.ceil(q * len(ordered)) - 1]


def load_003(results: Path) -> list[dict]:
    raw = json.loads((results / "003_fast_replanning/gripper_toggles.json").read_text(encoding="utf-8"))
    eps = []
    for key, (ok, steps, toggles) in raw.items():
        method, task, state = key.split(",")
        eps.append(dict(method=method, task_id=int(task), state_id=int(state), success=bool(ok), steps=steps,
                        alarm=alarm_step(toggles, "sustained", CHATTER), scores=chatter_scores(toggles)))
    return eps


def load_004(results: Path) -> list[dict]:
    folder = results / "004_detector_reactions"
    toggles = json.loads((folder / "gripper_toggles.json").read_text(encoding="utf-8"))
    eps = []
    for r in read_csv(folder / "episodes_compact.csv"):
        if r["method"] == "none":
            t = toggles[f"t{r['task_id']}_s{r['state_id']}_none"]
            eps.append(dict(success=r["success"] == "1", steps=int(r["steps"]),
                            alarm=alarm_step(t, "sustained", CHATTER), scores=chatter_scores(t)))
    return eps


def load_suites(folder: Path, alarm_columns: tuple[str, ...]) -> list[dict]:
    """005 и 006: episodes_compact.csv + gripper_toggles.json."""
    toggles = json.loads((folder / "gripper_toggles.json").read_text(encoding="utf-8"))
    return [dict(suite=r["suite"], success=r["success"] == "1", steps=int(r["steps"]),
                 alarm=earliest(*(number(r[c]) for c in alarm_columns)),
                 scores=chatter_scores(toggles[f"{r['suite']}_t{r['task_id']}_s{r['state_id']}"]))
            for r in read_csv(folder / "episodes_compact.csv")]


def load_007(results: Path) -> list[dict]:
    folder = results / "007_monitor_vs_timeout"
    raw: dict[tuple, list] = {}
    for r in read_csv(folder / "chunk_overlap.csv"):
        raw.setdefault((r["suite"], r["task_id"], r["state_id"]), []).append((int(r["step"]), float(r["rms"])))
    eps = []
    for r in read_csv(folder / "stop_decisions.csv"):
        if r["method"] != "full":
            continue
        scores = sustained_drift(sorted(raw.get((r["suite"], r["task_id"], r["state_id"]), [])))
        eps.append(dict(suite=r["suite"], success=r["success"] == "True", steps=int(r["steps"]),
                        alarm=earliest(number(r["chatter_alarm"]), number(r["stall_alarm"])),
                        drift_alarm=next((s for s, v in scores if v >= DRIFT_THRESHOLD), None), scores=scores))
    return eps


def paired_001(results: Path) -> list[dict]:
    outcome = {}
    for r in read_csv(results / "001_libero_object_chunk_sweep/episodes.csv"):
        outcome[int(r["n_action_steps"]), r["task_id"], r["episode"]] = r["success"] in ("True", "1", "1.0")
    pairs = sorted({key[1:] for key in outcome})
    rows = []
    for a, b in ((5, 10), (10, 25), (25, 50)):
        only_a = sum(outcome[(a, *p)] and not outcome[(b, *p)] for p in pairs)
        only_b = sum(outcome[(b, *p)] and not outcome[(a, *p)] for p in pairs)
        rows.append(dict(a=a, b=b, pairs=len(pairs), only_a=only_a, only_b=only_b,
                         mcnemar_p=mcnemar_exact_p(only_a, only_b)))
    return rows


def analyze(results: Path) -> dict:
    e3, e4 = load_003(results), load_004(results)
    e5 = load_suites(results / "005_detector_transfer", ("first_alarm", "stall_alarm"))
    e6 = load_suites(results / "006_two_signal_monitor", ("either_alarm",))
    e7 = load_007(results)

    object_timeout = max(e["steps"] for e in e3
                         if e["success"] and e["state_id"] in OBJECT_CALIBRATION_STATES)
    object_parts = {"003": [e for e in e3 if e["state_id"] not in OBJECT_CALIBRATION_STATES], "004": e4,
                    "006": [e for e in e6 if e["suite"] == "libero_object"]}
    detectors = {}
    for suite, timeout in TIMEOUTS.items():
        parts = {name: compare([e for e in eps if e["suite"] == suite], timeout)
                 for name, eps in (("006", e6), ("007", e7))}
        detectors[suite] = dict(timeout=timeout, timeout_source="005", **parts, total=add(list(parts.values())))
    parts = {name: compare(eps, object_timeout) for name, eps in object_parts.items()}
    detectors["libero_object"] = dict(timeout=object_timeout, timeout_source="003, состояния 3–7", **parts,
                                      total=add(list(parts.values())))

    def leak(eps: list[dict]) -> dict:
        return dict(whole_episode=prefix_auc(eps, None), at_median_success=prefix_auc(eps, median_success(eps)))

    aucs = {"chatter_005": {s: leak([e for e in e5 if e["suite"] == s]) for s in TIMEOUTS},
            "drift_007": {s: leak([e for e in e7 if e["suite"] == s]) for s in TIMEOUTS},
            "chatter_object": {name: leak(eps) for name, eps in object_parts.items()}}

    drift = {}
    for suite, timeout in TIMEOUTS.items():
        group = [dict(e, alarm=e["drift_alarm"]) for e in e7 if e["suite"] == suite]
        drift[suite] = compare(group, timeout)

    success_lengths = {s: [e["steps"] for eps in (e5, e6, e7) for e in eps if e["suite"] == s and e["success"]]
                       for s in TIMEOUTS}
    alarmed = sum(e["alarm"] is not None for e in e4 if not e["success"])
    return dict(
        monitor_vs_timeout=detectors, drift_007_vs_timeout=drift, auc=aucs, paired_001=paired_001(results),
        reactions_004=dict(alarmed_failures=alarmed, recovered=0,
                           recovery_ci95=[0.0, 1 - 0.025 ** (1 / alarmed)]),
        criterion_d_008=dict(timeouts={s: quantile(v, D_QUANTILE) for s, v in success_lengths.items()},
                             landmark_steps={s: int(statistics.median(v)) for s, v in success_lengths.items()},
                             successes={s: len(v) for s, v in success_lengths.items()}, quantile=D_QUANTILE))


def check_008(folder: Path, frozen: dict) -> dict:
    """Критерий D: сигнал добавляет ≥ 10 п.п. неудач, пойманных РАНЬШЕ тайм-аута, при ≤ 10% ложных."""
    calibration = json.loads((folder / "verdict.json").read_text(encoding="utf-8"))["criteria"]["calibration_states"]
    rows = read_csv(folder / "episodes_compact.csv")
    series: dict[tuple, list] = {}
    for r in read_csv(folder / "chunk_scores.csv"):
        series.setdefault((r["suite"], r["task_id"], r["state_id"]), []).append(r)

    def gain(group: list[dict], base: tuple[str, ...], signal: str) -> dict:
        def total(columns: tuple[str, ...]) -> dict:
            return add([compare([dict(success=r["success"] == "1", steps=int(r["steps"]),
                                      alarm=earliest(*(number(r[c]) for c in columns)))
                                 for r in group if r["suite"] == s], t)
                        for s, t in frozen["timeouts"].items()])
        before, after = total(base), total(base + (signal,))
        if not after["fails"] or not after["successes"]:
            return dict(passes=None, reason="нет неудач или успехов")
        gain_pp = 100 * (after["earlier_caught"] - before["earlier_caught"]) / after["fails"]
        fpr = after["earlier_false"] / after["successes"]
        return dict(passes=gain_pp >= D_MIN_GAIN_PP and fpr <= D_MAX_FPR, gain_pp=gain_pp, fpr=fpr,
                    fails=after["fails"], base_earlier=before["earlier_caught"],
                    with_signal_earlier=after["earlier_caught"])

    def landmark(signal: str) -> dict:
        out = {}
        for suite, step in frozen["landmark_steps"].items():
            eps = []
            for r in rows:
                if r["suite"] == suite:
                    raw = sorted((int(x["step"]), float(x[signal]))
                                 for x in series.get((suite, r["task_id"], r["state_id"]), []) if x[signal])
                    eps.append(dict(success=r["success"] == "1", steps=int(r["steps"]), scores=sustained_drift(raw)))
            out[suite] = prefix_auc(eps, step)
        return out

    held = [r for r in rows if int(r["state_id"]) not in calibration]
    return dict(timeouts=frozen["timeouts"],
                drift=gain(rows, ("monitor_alarm",), "drift_alarm"),
                spread=gain(held, ("monitor_alarm", "drift_alarm"), "spread_alarm"),
                auc_at_landmark=dict(drift=landmark("drift"), spread=landmark("spread")))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("results/007b_timeout_baseline"))
    p.add_argument("--check-008", type=Path, help="папка результатов 008: проверить критерий D")
    a = p.parse_args(argv)
    if a.check_008:
        frozen = json.loads((a.out / "timeout_baseline.json").read_text(encoding="utf-8"))["criterion_d_008"]
        report = check_008(a.check_008, frozen)
        write_json(a.check_008 / "criterion_d.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=1))
        return
    report = analyze(a.results)
    a.out.mkdir(parents=True, exist_ok=True)
    write_json(a.out / "timeout_baseline.json", report)
    for suite, d in report["monitor_vs_timeout"].items():
        t = d["total"]
        print(f"{suite:15s} T={d['timeout']}: монитор {t['monitor_caught']}/{t['fails']}, ложных "
              f"{t['monitor_false']}/{t['successes']} | тайм-аут {t['timeout_caught']}/{t['fails']}, ложных "
              f"{t['timeout_false']}/{t['successes']} | монитор раньше: {t['earlier_caught']}")
    for name, group in report["auc"].items():
        for scope, v in group.items():
            w, m = v["whole_episode"], v["at_median_success"]
            print(f"AUC {name:15s} {scope:15s} весь эпизод {w['auc']:.2f} | шаг {m['at_step']}: {m['auc']:.2f} "
                  f"[{m['ci95'][0]:.2f}–{m['ci95'][1]:.2f}] ({m['fails']} неудач / {m['successes']} успехов)")
    print(json.dumps({k: report[k] for k in ("paired_001", "reactions_004", "criterion_d_008")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
