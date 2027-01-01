"""Эксперимент 011. Общий детектор из четырёх бесплатных сигналов на LIBERO-Object.

Тревога — первая из четырёх: дребезг захвата, зависание, расхождение чанков, изгиб денойзинга (accel3).
Правила заморожены в 003, 006, 007 и 010; на Object заново калибруется только accel3, и только по успехам.
Политика fast_10 без реакций, лимит 280 шагов. План и критерии A–C записаны в docs/plan.md до кода и запуска.

    python -m vla_replan.exp011 --prepare                                       # модель, сцена, проверка записи
    python -m vla_replan.exp011 --smoke --report --gate                         # smoke обязан быть чистым
    python -m vla_replan.exp011 --out results/011_joint_detector --shard 0/2    # на первой видеокарте
    python -m vla_replan.exp011 --out results/011_joint_detector --report       # отчёт по кэшу
    python -m vla_replan.exp011 --out results/011_joint_detector --recheck      # вердикт заново из CSV
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import numpy as np

from . import equal_cost, exp005, exp006, exp009
from . import exp010 as x10
from . import timeout_baseline as tb
from .backtrack import Monitor, run_trial
from .denoise_probe import accel, path_scale
from .detector import STALL
from .lerobot_rollout import LEROBOT_VERSION, POLICY_ID, POLICY_REVISION, LiberoRollout
from .pilot import GRIPPER_DEADBAND, write_json
from .render import pick_render_env

SUITE = "libero_object"
LIMIT = 280
# Получены процедурой 009c на 150 прошлых эпизодах Object (prior_episodes), проверяет test_exp011.py.
TIMEOUT_ONLY = 165           # лучший тайм-аут без сигналов
TIMEOUT = 223                # лучший тайм-аут вместе с сигналами
LANDMARK = 138               # шаг W для AUC: медиана длины успеха
TEST_STATES = {**{t: range(23, 43) for t in (1, 2)}, **{t: range(5, 43) for t in range(3, 10)}}
MONITOR = ("chatter", "stall")
NEW = ("drift", "accel3")
SIGNALS = (*MONITOR, *NEW)
SERIES = ("accel3", "accel3_full", "accel3_arm", "accel3_gripper", "drift")
REPS = x10.REPS
# smoke: повторы из 009 (обязаны совпасть шаг в шаг) и старое состояние 44 из 006
SMOKE_REPLAYS, SMOKE_TEST = 4, [(t, 44) for t in (0, 4, 7, 9)]


def prior_episodes(results: Path) -> list[dict]:
    """150 прошлых эпизодов fast_10 на Object: 003, 004, 006, 009. alarm — монитор (дребезг или зависание)."""
    old = [e for e in tb.load_003(results) if e["method"] == "fast_10"] + tb.load_004(results)
    old += [e for e in tb.load_suites(results / "006_two_signal_monitor", ("either_alarm",)) if e["suite"] == SUITE]
    eps = [equal_cost.before_end(dict(suite=SUITE, success=e["success"], steps=e["steps"]), e["alarm"]) for e in old]
    return eps + [e for e in equal_cost.load_009(results) if e["suite"] == SUITE]


def known_successes(results: Path) -> list[dict]:
    """Успехи Object из 006 и 009: [{task_id, state_id, steps}]."""
    found = [dict(task_id=int(r["task_id"]), state_id=int(r["state_id"]), steps=int(r["steps"]))
             for r in tb.read_csv(results / "006_two_signal_monitor/episodes_compact.csv")
             if r["suite"] == SUITE and r["success"] == "1"]
    found += [dict(task_id=int(r["task_id"]), state_id=int(r["state_id"]), steps=int(r["steps"]))
              for r in tb.read_csv(results / "009_backtrack/episodes.csv")
              if r["suite"] == SUITE and r["method"] == "none" and r["success_standard"] == "1"]
    return sorted(found, key=lambda r: (r["state_id"], r["task_id"]))


def make_plan(results: Path, smoke: bool) -> list[dict]:
    replays = known_successes(results)
    test = sorted(((t, s) for t, states in TEST_STATES.items() for s in states), key=lambda x: (x[1], x[0]))
    if smoke:
        replays, test = replays[-SMOKE_REPLAYS:], SMOKE_TEST
    return [dict(group="calibration", **r) for r in replays] + \
           [dict(group="test", task_id=t, state_id=s, steps=None) for t, s in test]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path)
    p.add_argument("--cache", type=Path, help="папка для возобновления (по умолчанию runs/<out>)")
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results",
                   help="прошлые результаты: известные успехи и сводка 010")
    p.add_argument("--shard", default="0/1", help="i/n: доля эпизодов этого процесса")
    p.add_argument("--hours", type=float, default=10.5, help="не начинать новый эпизод после стольких часов")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", action="store_true", help="8 эпизодов на уже использованных состояниях")
    p.add_argument("--prepare", action="store_true", help="скачать модель и сцену, проверить запись скоростей")
    p.add_argument("--report", action="store_true", help="только отчёт по готовому кэшу")
    p.add_argument("--gate", action="store_true", help="вместе с отчётом: завершиться с ошибкой, если проверки не пройдены")
    p.add_argument("--recheck", action="store_true", help="пересчитать вердикт из episodes.csv и scores.csv")
    a = p.parse_args(argv)
    try:
        a.shard_index, a.shard_count = (int(x) for x in a.shard.split("/"))
    except ValueError:
        p.error("--shard: формат i/n")
    if not 0 <= a.shard_index < a.shard_count:
        p.error("--shard: нужно 0 ≤ i < n")
    if a.out is None:
        a.out = Path("results") / ("011_joint_detector_smoke" if a.smoke else "011_joint_detector")
    if a.cache is None:
        a.cache = Path("runs") / a.out.resolve().name
    if a.out.resolve() == a.cache.resolve():
        p.error("--out и --cache должны быть разными папками")
    return a


# ---------------------------------------------------------------- прогон

def make_runner(a: argparse.Namespace, task_ids: list[int]):
    return LiberoRollout(device=a.device, task_ids=task_ids, max_steps=LIMIT, variants={"fast": exp005.FAST},
                         suite=SUITE, lazy_cameras=True)


def cache_path(cache: Path, item: dict) -> Path:
    return x10.cache_path(cache, SUITE, item)


def collect(a: argparse.Namespace, plan: list[dict], started: float) -> bool:
    """Докачивает кэш своей доли. Возвращает False, если остановился по времени."""
    runner = None
    try:
        for item in plan:
            task_id, state_id = item["task_id"], item["state_id"]
            path = cache_path(a.cache, item)
            if (task_id + state_id) % a.shard_count != a.shard_index or path.exists():
                continue
            if time.monotonic() - started > a.hours * 3600:
                print(f"Время вышло ({a.hours} ч): остальные эпизоды пропущены.", flush=True)
                return False
            if runner is None:
                runner = make_runner(a, sorted({i["task_id"] for i in plan}))
                probe = x10.make_probe(runner, shadow_steps=0)
            seed = a.seed + state_id
            runner.configure(task_id, state_id, seed, "fast")
            recorder = x10.Recorder(runner, probe)
            trial = run_trial(recorder, max_steps=LIMIT, horizon=exp005.HORIZON,
                              trigger=Monitor((*MONITOR, "drift"), gap=exp006.GAP, duration=exp006.DURATION,
                                              drift_threshold=exp009.DRIFT_THRESHOLD, horizon=exp005.HORIZON),
                              react=False, initial_gripper=runner.initial_gripper, deadband=GRIPPER_DEADBAND)
            row = dict(suite=SUITE, group=item["group"], task_id=task_id, task=runner.task, state_id=state_id,
                       seed=seed, limit=LIMIT, expected_steps=item["steps"], **runner.variant_info["fast"],
                       fixtures=runner.fixtures(), **asdict(trial), calls=recorder.calls, mismatch=recorder.mismatch)
            write_json(path, row)
            before = "" if item["steps"] is None else f" (раньше {item['steps']})"
            print(f"{SUITE} task={task_id} state={state_id} {item['group']}: success={trial.success}, "
                  f"steps={trial.steps}/{LIMIT}{before}, alarm={trial.alarms[:1]}, wall={trial.wall_s:.0f}s", flush=True)
    finally:
        if runner is not None:
            exp009.release(runner)
    return True


# ---------------------------------------------------------------- сигналы

def score_episodes(rows: list[dict]) -> tuple[list[dict], list[float], int]:
    """Эпизоды с рядами сигналов и первой тревогой каждого старого сигнала; масштаб координат;
    число эпизодов, где пересчёт из записей совпал с тревогой во время прогона."""
    calibration = [r for r in rows if r["group"] == "calibration" and r["success"]]
    if not calibration:
        raise RuntimeError("Нет ни одного успешного калибровочного эпизода.")
    scale = path_scale([c["3"] for r in calibration for c in r["calls"]])
    eps, same = [], 0
    for r in rows:
        series = {}
        for name in SERIES[:-1]:
            steps, prefix, dims = x10.SCORES[name]
            series[name] = [round(accel(call[str(steps)], prefix, scale, dims), 5) for call in r["calls"]]
        drift = dict((int(s), round(v, 5)) for s, v in r["chunk_drift"])
        series["drift"] = [drift.get(i * exp005.HORIZON) for i in range(len(r["calls"]))]
        alarms = {name: exp009.offline_alarm(r, (name,)) for name in (*MONITOR, "drift")}
        online = r["alarms"][0][0] if r["alarms"] and r["alarms"][0][0] < r["steps"] else None
        same += online == first(alarms.values())
        eps.append(dict(suite=SUITE, group=r["group"], task_id=r["task_id"], state_id=r["state_id"],
                        success=bool(r["success"]), steps=r["steps"], expected_steps=r["expected_steps"], alarms=alarms,
                        vla_calls=r["vla_calls"], wall_s=round(r["wall_s"], 1), series=series))
    return eps, scale.round(5).tolist(), same


def first(alarms) -> int | None:
    known = [s for s in alarms if s is not None]
    return min(known) if known else None


# ---------------------------------------------------------------- критерии

class Comparison:
    """Сравнение правил остановки на одних и тех же эпизодах. Бутстрэп общий для всех сравнений."""

    def __init__(self, eps: list[dict], reps: int = REPS, by_task: bool = False):
        rng, self.eps = np.random.default_rng(0), eps
        if by_task:
            tasks = sorted({e["task_id"] for e in eps})
            member = np.array([[e["task_id"] == t for e in eps] for t in tasks], dtype=float)
            self.counts = x10.resample(rng, len(tasks), reps) @ member
        else:
            self.counts = x10.resample(rng, len(eps), reps)

    def rule(self, signals: tuple[str, ...], timeout: int) -> dict:
        alarms = [first(e["alarms"][s] for s in signals) for e in self.eps]
        kept, spent = x10.stopping(self.eps, timeout, alarms)
        fail = np.array([not e["success"] for e in self.eps])
        early = np.array([a is not None and a < timeout for a in alarms])
        with np.errstate(divide="ignore", invalid="ignore"):
            boot = (self.counts @ kept) / (self.counts @ spent)
        return dict(rate=float(1000 * kept.sum() / spent.sum()), boot=boot, timeout=timeout,
                    caught=int((early & fail).sum()), false=int((early & ~fail).sum()),
                    lost=int((~fail).sum() - kept.sum()),
                    fail_stop=float(spent[fail].mean()) if fail.any() else None)

    def gain(self, new: dict, old: dict) -> dict:
        with np.errstate(divide="ignore", invalid="ignore"):
            values = 100 * (new["boot"] / old["boot"] - 1)
        return dict(gain_pct=100 * (new["rate"] / old["rate"] - 1) if old["rate"] else None,
                    ci95=x10.interval(values) if np.isfinite(values).any() else None)


def summary_010(results: Path, reps: int = REPS) -> dict[str, dict]:
    """Тот же детектор против лучшего тайм-аута на проверочных эпизодах 010 (описательно)."""
    out = results / "010_denoise_accel"
    rules = json.loads((out / "verdict.json").read_text(encoding="utf-8"))["rules"]["accel3@0.05"]
    test = [e for e in x10.read_tables(out) if e["group"] == "test"]
    found = {}
    for suite, conf in x10.SUITES.items():
        eps = [dict(e, alarms=dict(old=e["alarm"], accel3=x10.alarm_step(e, "accel3", rules[suite])))
               for e in test if e["suite"] == suite]
        c = Comparison(eps, reps)
        joint, timeout = c.rule(("old", "accel3"), conf["timeout"]), c.rule((), conf["timeout_only"])
        found[suite] = dict(joint=joint, timeout=timeout, episodes=len(eps),
                            fails=sum(not e["success"] for e in eps), **c.gain(joint, timeout))
    return found


def analyze(eps: list[dict], missing: int, *, smoke: bool, mismatch: float, same_alarms: int, results: Path,
            reps: int = REPS) -> dict:
    replays = [e for e in eps if e["group"] == "calibration"]
    good = [e for e in replays if e["success"]]
    rules = {name: x10.calibrate(good, name, TIMEOUT, x10.ALPHA) for name in SERIES}
    test = [dict(e, alarms=dict(e["alarms"], accel3=x10.alarm_step(e, "accel3", rules["accel3"]),
                                accel3_full=x10.alarm_step(e, "accel3_full", rules["accel3_full"])))
            for e in eps if e["group"] == "test"]
    fails = sum(not e["success"] for e in test)

    c = Comparison(test, reps)
    stops = {"none": c.rule((), LIMIT), "timeout": c.rule((), TIMEOUT_ONLY), "monitor": c.rule(MONITOR, TIMEOUT),
             "joint": c.rule(SIGNALS, TIMEOUT)}
    stops |= {f"without_{s}": c.rule(tuple(x for x in SIGNALS if x != s), TIMEOUT) for s in SIGNALS}
    stops |= {f"only_{s}": c.rule((s,), TIMEOUT) for s in SIGNALS}
    stops["joint_full_path"] = c.rule((*MONITOR, "drift", "accel3_full"), TIMEOUT)
    stops["joint_same_timeout"] = c.rule(SIGNALS, TIMEOUT_ONLY)
    flat = [dict(e, alarm=first(e["alarms"][s] for s in SIGNALS)) for e in test]
    stops["timeout_best_on_test"] = c.rule((), equal_cost.best_timeout(flat, False, LIMIT))
    stops["joint_best_on_test"] = c.rule(SIGNALS, equal_cost.best_timeout(flat, True, LIMIT))
    pairs = {"joint_vs_timeout": ("joint", "timeout"), "joint_vs_monitor": ("joint", "monitor"),
             "monitor_vs_timeout": ("monitor", "timeout"), "timeout_vs_none": ("timeout", "none"),
             "same_timeout": ("joint_same_timeout", "timeout"),
             "both_best_on_test": ("joint_best_on_test", "timeout_best_on_test"),
             "full_path_vs_joint": ("joint_full_path", "joint"),
             **{f"adds_{s}": ("joint", f"without_{s}") for s in SIGNALS}}
    gains = {name: c.gain(stops[new], stops[old]) for name, (new, old) in pairs.items()}
    by_task = Comparison(test, reps, by_task=True)
    gains_by_task = {"joint_vs_timeout": by_task.gain(by_task.rule(SIGNALS, TIMEOUT), by_task.rule((), TIMEOUT_ONLY)),
                     "joint_vs_monitor": by_task.gain(by_task.rule(SIGNALS, TIMEOUT), by_task.rule(MONITOR, TIMEOUT))}

    tables = {SUITE: {name: x10.wins(test, name, rules[name], LANDMARK) for name in SERIES}}
    aucs = x10.auc_report(tables, SERIES, reps)

    # Сводка для отчёта: одни и те же правила на четырёх наборах.
    suites = summary_010(results, reps)
    suites[SUITE] = dict(joint=stops["joint"], timeout=stops["timeout"], episodes=len(test), fails=fails,
                         **gains["joint_vs_timeout"])
    overall = None
    if all(d["ci95"] for d in suites.values()):
        with np.errstate(divide="ignore", invalid="ignore"):
            boot = np.mean([100 * (d["joint"]["boot"] / d["timeout"]["boot"] - 1) for d in suites.values()], axis=0)
        overall = dict(gain_pct=float(np.mean([d["gain_pct"] for d in suites.values()])), ci95=x10.interval(boot))

    def plain(stop: dict) -> dict:
        return {k: v for k, v in stop.items() if k != "boot"}

    auc = aucs.get("accel3")
    above = {name: gains[key]["ci95"] is not None and gains[key]["ci95"][0] > 0
             for name, key in (("A", "joint_vs_timeout"), ("B", "joint_vs_monitor"))}
    verdict = dict(
        A_detector_pays_off=dict(passes=None if smoke else above["A"], **gains["joint_vs_timeout"]),
        B_new_signals_help=dict(passes=None if smoke else above["B"], **gains["joint_vs_monitor"]),
        C_bend_seen_on_object=dict(passes=None if smoke or not auc else auc["ci95"][0] > 0.5,
                                   auc=auc["auc"] if auc else None, ci95=auc["ci95"] if auc else None))
    return dict(
        criteria=dict(signals=list(SIGNALS), monitor=list(MONITOR), timeout_only=TIMEOUT_ONLY, timeout=TIMEOUT,
                      landmark=LANDMARK, alpha=x10.ALPHA, slack_sigma=x10.SLACK),
        smoke=smoke, verdict=verdict,
        checks=dict(episodes=len(eps), missing=missing, path_mismatch=mismatch, online_equals_offline=same_alarms,
                    replays=dict(episodes=len(replays), successes=len(good),
                                 same_as_before=sum(e["success"] and e["steps"] == e["expected_steps"] for e in replays))),
        test=dict(episodes=len(test), fails=fails, successes=len(test) - fails),
        stops={name: plain(s) for name, s in stops.items()}, gains=gains, gains_by_task=gains_by_task, auc=aucs,
        four_suites=dict(overall=overall, suites={s: dict(d, joint=plain(d["joint"]), timeout=plain(d["timeout"]))
                                                  for s, d in suites.items()}),
        rules=rules)


def problems(full: dict) -> list[str]:
    """Что не так с данными. Пустой список — прогон чистый."""
    checks, found = full["checks"], []
    if checks["missing"]:
        found.append(f"не хватает эпизодов: {checks['missing']}")
    if checks["path_mismatch"] > x10.MAX_MISMATCH:
        found.append(f"записанный путь не совпал с действием: {checks['path_mismatch']}")
    if checks["online_equals_offline"] != checks["episodes"]:
        found.append("тревоги во время прогона не совпали с пересчётом из записей")
    if checks["replays"]["same_as_before"] != checks["replays"]["episodes"]:
        found.append(f"повторы совпали с прошлым не все: {checks['replays']}")
    return found


# ---------------------------------------------------------------- отчёт

def load(a: argparse.Namespace, plan: list[dict]) -> tuple[list[dict], int]:
    paths = [cache_path(a.cache, item) for item in plan]
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in paths if p.exists()]
    return rows, len(paths) - len(rows)


def write_tables(out: Path, eps: list[dict]) -> None:
    import pandas as pd

    names = (*MONITOR, "drift")
    frame = pd.DataFrame([dict(suite=e["suite"], task_id=e["task_id"], state_id=e["state_id"], group=e["group"],
                               success=int(e["success"]), steps=e["steps"], expected_steps=e["expected_steps"],
                               **{f"{s}_alarm": e["alarms"][s] for s in names}, vla_calls=e["vla_calls"],
                               wall_s=e["wall_s"]) for e in eps])
    whole = ["expected_steps", *(f"{s}_alarm" for s in names)]
    frame[whole] = frame[whole].astype("Int64")
    frame.to_csv(out / "episodes.csv", index=False)
    pd.DataFrame([dict(task_id=e["task_id"], state_id=e["state_id"], step=i * exp005.HORIZON,
                       **{name: e["series"][name][i] for name in SERIES})
                  for e in eps for i in range(len(e["series"]["accel3"]))]).to_csv(out / "scores.csv", index=False)


def read_tables(out: Path) -> list[dict]:
    series: dict[tuple, dict[str, list]] = {}
    for r in tb.read_csv(out / "scores.csv"):
        rows = series.setdefault((r["task_id"], r["state_id"]), {name: [] for name in SERIES})
        for name in SERIES:
            rows[name].append(tb.number(r[name]))

    def whole(text: str) -> int | None:
        return int(text) if text else None

    return [dict(suite=r["suite"], group=r["group"], task_id=int(r["task_id"]), state_id=int(r["state_id"]),
                 success=r["success"] == "1", steps=int(r["steps"]), expected_steps=whole(r["expected_steps"]),
                 alarms={s: whole(r[f"{s}_alarm"]) for s in (*MONITOR, "drift")}, vla_calls=int(r["vla_calls"]),
                 wall_s=float(r["wall_s"]), series=series[r["task_id"], r["state_id"]])
            for r in tb.read_csv(out / "episodes.csv")]


def show(full: dict) -> None:
    def ci(d: dict | None, digits: int = 1) -> str:
        if not d or d["ci95"] is None:
            return "нет данных"
        value = d["auc"] if "auc" in d else d["gain_pct"]
        return f"{value:+.{digits}f} [{d['ci95'][0]:+.{digits}f}, {d['ci95'][1]:+.{digits}f}]"

    n = full["test"]
    print(f"Проверка: {n['episodes']} эпизодов, неудач {n['fails']}, успехов {n['successes']}")
    for name, s in full["stops"].items():
        stop = "—" if s["fail_stop"] is None else f"{s['fail_stop']:.0f}"
        print(f"{name:22s} T={s['timeout']:3d} | успехов на 1000 шагов {s['rate']:.2f} | поймано до T {s['caught']}/{n['fails']}, "
              f"ложных {s['false']}/{n['successes']}, потеряно успехов {s['lost']} | неудача остановлена на шаге {stop}")
    for name, d in full["gains"].items():
        print(f"прибавка, %  {name:22s} {ci(d)}")
    for name, d in full["gains_by_task"].items():
        print(f"прибавка, %  {name:22s} {ci(d)} (бутстрэп по задачам)")
    for name, d in full["auc"].items():
        inside = d["suites"][SUITE]["within_task"]
        print(f"AUC на шаге {LANDMARK}  {name:15s} {ci(d, 2)} | внутри задачи {'—' if inside is None else f'{inside:.2f}'}")
    for suite, d in full["four_suites"]["suites"].items():
        print(f"детектор против лучшего тайм-аута  {suite:15s} {ci(d)} ({d['episodes']} эп., неудач {d['fails']})")
    print(f"детектор против лучшего тайм-аута  среднее         {ci(full['four_suites']['overall'])}")
    print(json.dumps({k: full[k] for k in ("verdict", "checks")}, ensure_ascii=False, indent=1))
    for text in problems(full):
        print("ВНИМАНИЕ:", text)


def write_report(out: Path, rows: list[dict], missing: int, config: dict, *, smoke: bool, results: Path) -> dict:
    eps, scale, same = score_episodes(rows)
    full = analyze(eps, missing, smoke=smoke, mismatch=max(r["mismatch"] for r in rows), same_alarms=same, results=results)
    full["scale"] = scale
    out.mkdir(parents=True, exist_ok=True)
    write_tables(out, eps)
    (out / "gripper_toggles.json").write_text("{\n" + ",\n".join(
        f'"t{r["task_id"]}_s{r["state_id"]}": {json.dumps(r["gripper_toggle_steps"])}' for r in rows) + "\n}\n",
        encoding="utf-8")
    write_json(out / "verdict.json", full)
    write_json(out / "meta.json", config)
    show(full)
    return full


def recheck(out: Path, results: Path) -> dict:
    stored = json.loads((out / "verdict.json").read_text(encoding="utf-8"))
    checks = stored["checks"]
    full = analyze(read_tables(out), checks["missing"], smoke=stored["smoke"], mismatch=checks["path_mismatch"],
                   same_alarms=checks["online_equals_offline"], results=results)
    full["scale"] = stored["scale"]
    show(full)
    print("Совпадает с записанным:", json.loads(json.dumps(full)) == stored)
    return full


def main(argv: list[str] | None = None) -> None:
    started = time.monotonic()
    a = parse_args(argv)
    if a.recheck:
        recheck(a.out, a.results)
        return
    version = metadata.version("lerobot")
    if version != LEROBOT_VERSION:
        raise RuntimeError(f"Нужен LeRobot {LEROBOT_VERSION}, установлен {version}.")
    os.environ.update(pick_render_env())
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    plan = make_plan(a.results, a.smoke)

    if a.prepare:
        item = plan[0]
        runner = make_runner(a, [item["task_id"]])
        try:
            runner.configure(item["task_id"], item["state_id"], a.seed + item["state_id"], "fast")
            scene = exp009.check_scene(runner)
            slow, fast = exp009.check_cameras(runner)
            mismatch = x10.check_probe(runner, shadow_steps=0)
            print(f"{SUITE}: сцена повторяется ({', '.join(scene) or 'мебели нет'}), кадры совпали, шаг среды "
                  f"{1000 * slow:.0f} → {1000 * fast:.0f} мс; запись скоростей не меняет эпизод, расхождение пути "
                  f"{mismatch:.1e}", flush=True)
        finally:
            exp009.release(runner)
        return

    import torch

    device = torch.device(a.device)
    a.device = str(device)
    src = Path(__file__).parent
    config = dict(
        experiment="011", smoke=a.smoke, policy=POLICY_ID, policy_revision=POLICY_REVISION, suite=SUITE, limit=LIMIT,
        plan={g: [[i["task_id"], i["state_id"]] for i in plan if i["group"] == g] for g in ("calibration", "test")},
        timeout_only=TIMEOUT_ONLY, timeout=TIMEOUT, landmark=LANDMARK, horizon=exp005.HORIZON, variant=exp005.FAST,
        signals=list(SIGNALS), chatter={"rule": "sustained", "G": exp006.GAP, "D": exp006.DURATION}, stall=STALL,
        drift_threshold=exp009.DRIFT_THRESHOLD, accel=dict(alpha=x10.ALPHA, slack_sigma=x10.SLACK),
        lazy_cameras=True, scene_fix=True, seed=a.seed, gripper_deadband=GRIPPER_DEADBAND,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cuda=torch.version.cuda, python=platform.python_version(), render=os.environ.get("MUJOCO_GL"),
        versions={n: metadata.version(n) for n in
                  ("lerobot", "torch", "transformers", "mujoco", "robosuite", "gymnasium", "hf-libero")},
        source_sha256={n: hashlib.sha256((src / n).read_bytes()).hexdigest()
                       for n in ("exp011.py", "exp010.py", "denoise_probe.py", "equal_cost.py", "timeout_baseline.py",
                                 "exp009.py", "backtrack.py", "exp007.py", "exp006.py", "exp005.py", "detector.py",
                                 "loop.py", "lerobot_rollout.py", "lazy_cameras.py", "render.py")},
    )
    a.cache.mkdir(parents=True, exist_ok=True)
    with exp009.locked(a.cache / ".meta.lock", wait=True):
        config = json.loads(json.dumps(config))
        for path in (a.cache / "meta.json", a.out / "meta.json"):
            if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
                raise ValueError(f"Конфигурация отличается от {path}. Выберите новую папку.")
        write_json(a.cache / "meta.json", config)
    if not a.report:
        with exp009.locked(a.cache / f".lock_{a.shard_index}_{a.shard_count}"):
            collect(a, plan, started)
    if a.report or a.shard_count == 1:
        rows, missing = load(a, plan)
        if not rows:
            raise RuntimeError("В кэше нет ни одного эпизода.")
        full = write_report(a.out, rows, missing, config, smoke=a.smoke, results=a.results)
        if a.gate and problems(full):
            raise SystemExit("Проверки не пройдены, дальше не идём: " + "; ".join(problems(full)))


if __name__ == "__main__":
    main()
