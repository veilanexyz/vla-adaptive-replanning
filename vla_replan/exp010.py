"""Эксперимент 010. «Ускорение» денойзинга как бесплатный сигнал неудачи.

Политика fast_10 (fp16, 3 шага денойзинга, горизонт 10), без реакций, штатные лимиты. На каждом вызове модели
запоминаются скорости денойзинга (denoise_probe.py):
- accel3  — основной сигнал: изгиб пути по первым 2 из 3 шагов обычного вызова;
- accel10 — контроль: тот же шум ещё раз проходит за 10 шагов (первые 9), действие не исполняется.

Калибровка — повтор уже известных успехов (006–007, на Long 009), проверка — новые состояния. План и критерии
A–C записаны в docs/plan.md до кода и до запуска.

    python -m vla_replan.exp010 --prepare                                         # модель, сцены, проверки, время вызова
    python -m vla_replan.exp010 --out results/010_denoise_accel --shard 0/2       # на первой видеокарте
    python -m vla_replan.exp010 --out results/010_denoise_accel --shard 1/2       # на второй
    python -m vla_replan.exp010 --out results/010_denoise_accel --report          # отчёт по кэшу
    python -m vla_replan.exp010 --out results/010_denoise_accel --recheck         # вердикт заново из CSV
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import numpy as np

from . import equal_cost, exp005, exp006, exp009
from . import timeout_baseline as tb
from .backtrack import Monitor, run_trial
from .denoise_probe import DenoiseProbe, accel, path_scale, to_json
from .detector import STALL
from .lerobot_rollout import LEROBOT_VERSION, POLICY_ID, POLICY_REVISION, LiberoRollout
from .pilot import GRIPPER_DEADBAND, write_json
from .render import pick_render_env

# limit        — штатный лимит шагов;
# timeout_only — лучший тайм-аут без сигналов, timeout — лучший тайм-аут вместе с сигналами: заморожены в 009c;
# landmark     — шаг W для AUC, медиана длины успеха (заморожен в 007b);
# states       — новые состояния для проверки.
SUITES = {
    "libero_spatial": dict(limit=280, timeout_only=132, timeout=132, landmark=100, states=[*range(20, 35)]),
    "libero_goal": dict(limit=300, timeout_only=139, timeout=138, landmark=89, states=[*range(20, 35)]),
    "libero_10": dict(limit=520, timeout_only=301, timeout=400, landmark=237, states=[*range(6, 10), *range(40, 50)]),
}
TASKS = range(10)
SIGNALS = ("chatter", "stall", "drift")
SHADOW_STEPS = 10
DIMS = 7                     # 6 координат руки и захват
# имя: (шагов денойзинга, сколько первых шагов берём, координаты)
SCORES = {
    "accel3": (3, 2, slice(None)), "accel10": (10, 9, slice(None)),
    "accel3_full": (3, 3, slice(None)), "accel10_full": (10, 10, slice(None)),
    "accel3_arm": (3, 2, slice(0, 6)), "accel3_gripper": (3, 2, slice(6, 7)),
}
SERIES = (*SCORES, "drift")  # расхождение соседних чанков — для сравнения, по тому же правилу тревоги
MAIN, CONTROL = "accel3", "accel10"
SLACK = 0.25                 # k = 0,25σ, как в статье
ALPHA = 0.05                 # доля ложных тревог при калибровке; 0,10 — описательно
MAX_OVERHEAD = 0.05          # критерий C
TIMING_REPS = 20
REPS = 4000
MAX_MISMATCH = 1e-5
SMOKE_STATE, SMOKE_TASKS, SMOKE_REPLAYS = 15, (0, 1), 2      # состояние 15 уже использовано в 008


def known_successes(results: Path) -> dict[str, list[dict]]:
    """Эпизоды fast_10, которые раньше закончились успехом в штатном лимите: [{task_id, state_id, steps}]."""
    found: dict[str, list[dict]] = {suite: [] for suite in SUITES}

    def add(r: dict, steps: int) -> None:
        found[r["suite"]].append(dict(task_id=int(r["task_id"]), state_id=int(r["state_id"]), steps=steps))

    for r in tb.read_csv(results / "006_two_signal_monitor/episodes_compact.csv"):
        if r["suite"] in ("libero_spatial", "libero_goal") and r["success"] == "1":
            add(r, int(r["steps"]))
    for r in tb.read_csv(results / "007_monitor_vs_timeout/stop_decisions.csv"):
        if r["suite"] in ("libero_spatial", "libero_goal") and r["method"] == "full" and r["success"] == "True":
            add(r, int(r["steps"]))
    for folder, repeat in (("009_backtrack", False), ("009b_fixed_scene", True)):
        for r in tb.read_csv(results / folder / "episodes.csv"):
            broken = int(r["task_id"]) in equal_cost.BROKEN_SCENE
            if r["suite"] == "libero_10" and r["method"] == "none" and broken == repeat and r["success_standard"] == "1":
                add(r, int(r["steps"]))
    return {suite: sorted(rows, key=lambda r: (r["state_id"], r["task_id"])) for suite, rows in found.items()}


def make_plan(results: Path, smoke: bool) -> dict[str, list[dict]]:
    """Список эпизодов набора: сначала калибровка, потом проверка (по состояниям, чтобы задачи шли ровно)."""
    plan = {}
    for suite, replays in known_successes(results).items():
        states, tasks = SUITES[suite]["states"], TASKS
        if smoke:
            replays, states, tasks = replays[:SMOKE_REPLAYS], [SMOKE_STATE], SMOKE_TASKS
        plan[suite] = [dict(group="calibration", **r) for r in replays]
        plan[suite] += [dict(group="test", task_id=t, state_id=s, steps=None) for s in states for t in tasks]
    return plan


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("results/010_denoise_accel"))
    p.add_argument("--cache", type=Path, help="папка для возобновления (по умолчанию runs/<out>)")
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results",
                   help="прошлые результаты: список известных успехов")
    p.add_argument("--shard", default="0/1", help="i/n: доля эпизодов этого процесса")
    p.add_argument("--hours", type=float, default=10.5, help="не начинать новый эпизод после стольких часов")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", action="store_true", help="по 4 эпизода на набор, на старых состояниях")
    p.add_argument("--prepare", action="store_true", help="скачать модель и сцены, всё проверить, замерить время вызова")
    p.add_argument("--report", action="store_true", help="только отчёт по готовому кэшу")
    p.add_argument("--recheck", action="store_true", help="пересчитать вердикт из episodes.csv и scores.csv")
    a = p.parse_args(argv)
    try:
        a.shard_index, a.shard_count = (int(x) for x in a.shard.split("/"))
    except ValueError:
        p.error("--shard: формат i/n")
    if not 0 <= a.shard_index < a.shard_count:
        p.error("--shard: нужно 0 ≤ i < n")
    if a.cache is None:
        a.cache = Path("runs") / a.out.resolve().name
    if a.out.resolve() == a.cache.resolve():
        p.error("--out и --cache должны быть разными папками")
    return a


# ---------------------------------------------------------------- прогон

class Recorder:
    """Среда с политикой, которая после каждого вызова складывает суммы скоростей денойзинга в calls."""

    def __init__(self, runner, probe: DenoiseProbe):
        self.runner, self.probe = runner, probe
        self.calls: list[dict] = []
        self.mismatch = self.shadow_s = 0.0

    def __getattr__(self, name: str):
        return getattr(self.runner, name)

    def predict_chunk(self, observation: dict):
        self.probe.clear()
        chunk = self.runner.predict_chunk(observation)
        expected = {self.runner.variant_info["fast"]["num_steps"], self.probe.shadow_steps} - {0}
        if set(self.probe.paths) != expected:
            raise RuntimeError(f"Записаны не те пути денойзинга: {sorted(self.probe.paths)}.")
        self.calls.append({str(n): to_json(path) for n, path in self.probe.paths.items()})
        self.mismatch = max(self.mismatch, self.probe.mismatch)
        self.shadow_s += self.probe.shadow_s
        return chunk


def make_runner(a: argparse.Namespace, suite: str, task_ids: list[int]):
    return LiberoRollout(device=a.device, task_ids=task_ids, max_steps=SUITES[suite]["limit"],
                         variants={"fast": exp005.FAST}, suite=suite, lazy_cameras=True)


def make_probe(runner, shadow_steps: int = SHADOW_STEPS) -> DenoiseProbe:
    probe = DenoiseProbe(runner.policies["fast"], positions=exp005.HORIZON, shadow_steps=shadow_steps)
    if probe.dims != DIMS:
        raise RuntimeError(f"У политики {probe.dims} координат действия, ожидалось {DIMS}.")
    probe.install()
    return probe


def check_probe(runner, chunks: int = 6, shadow_steps: int = SHADOW_STEPS) -> float:
    """Запись скоростей и теневой путь не должны менять эпизод: действия и траектория совпадают точно.
    Возвращает наибольшее расхождение записанного пути с исполненным действием."""
    probe, runs, mismatch = make_probe(runner, shadow_steps), [], 0.0
    try:
        for recorded in (True, False):
            observation, chunks_seen = runner.reset(), []
            for _ in range(chunks):
                if recorded:
                    chunk = runner.predict_chunk(observation)
                    mismatch = max(mismatch, probe.mismatch)
                else:
                    with probe.paused():
                        chunk = runner.predict_chunk(observation)
                actions = [runner.action_for_env(chunk, i) for i in range(exp005.HORIZON)]
                chunks_seen.append(np.array(actions))
                for action in actions:
                    observation, done, _ = runner.step(action)
                    if done:
                        raise RuntimeError("Эпизод закончился во время проверки записи.")
            runs.append((np.array(chunks_seen), runner.eef_pose(observation)))
    finally:
        probe.remove()
    (first, pose), (second, plain_pose) = runs
    if not np.array_equal(first, second) or not all(np.array_equal(a, b) for a, b in zip(pose, plain_pose)):
        raise RuntimeError("Запись скоростей изменила эпизод: прогон остановлен.")
    if mismatch > MAX_MISMATCH:
        raise RuntimeError(f"Записанный путь не приводит к исполненному действию: расхождение {mismatch}.")
    return mismatch


def measure(runner, reps: int = TIMING_REPS) -> dict:
    """Медиана времени вызова без записи, с записью и с теневым путём; варианты чередуются на одном наблюдении."""
    observation = runner.reset()
    plain, shadow = make_probe(runner, shadow_steps=0), None
    plain.remove()
    shadow = make_probe(runner)
    shadow.remove()
    seconds: dict[str, list[float]] = {"usual": [], "recorded": [], "with_shadow": []}
    for repeat in range(reps + 1):
        for name, probe in (("usual", None), ("recorded", plain), ("with_shadow", shadow)):
            if probe is not None:
                probe.install()
            try:
                start = time.perf_counter()
                runner.predict_chunk(observation)
                if repeat:                                  # первый круг — прогрев
                    seconds[name].append(time.perf_counter() - start)
            finally:
                if probe is not None:
                    probe.remove()
    median = {name: float(np.median(values)) for name, values in seconds.items()}
    return dict(**median, overhead=median["recorded"] / median["usual"] - 1,
                shadow_overhead=median["with_shadow"] / median["usual"] - 1, reps=reps)


def cache_path(cache: Path, suite: str, item: dict) -> Path:
    return cache / f"{suite}_t{item['task_id']}_s{item['state_id']}.json"


def collect(a: argparse.Namespace, plan: dict[str, list[dict]], started: float) -> bool:
    """Докачивает кэш своей доли. Возвращает False, если остановился по времени."""
    for suite, items in plan.items():
        limit, runner = SUITES[suite]["limit"], None
        try:
            for item in items:
                task_id, state_id = item["task_id"], item["state_id"]
                path = cache_path(a.cache, suite, item)
                if (task_id + state_id) % a.shard_count != a.shard_index or path.exists():
                    continue
                if time.monotonic() - started > a.hours * 3600:
                    print(f"Время вышло ({a.hours} ч): остальные эпизоды пропущены.", flush=True)
                    return False
                if runner is None:
                    runner = make_runner(a, suite, sorted({i["task_id"] for i in items}))
                    probe = make_probe(runner)
                seed = a.seed + state_id
                runner.configure(task_id, state_id, seed, "fast")
                recorder = Recorder(runner, probe)
                trial = run_trial(recorder, max_steps=limit, horizon=exp005.HORIZON,
                                  trigger=Monitor(SIGNALS, gap=exp006.GAP, duration=exp006.DURATION,
                                                  drift_threshold=exp009.DRIFT_THRESHOLD, horizon=exp005.HORIZON),
                                  react=False, initial_gripper=runner.initial_gripper, deadband=GRIPPER_DEADBAND)
                row = dict(suite=suite, group=item["group"], task_id=task_id, task=runner.task, state_id=state_id,
                           seed=seed, limit=limit, expected_steps=item["steps"], **runner.variant_info["fast"],
                           fixtures=runner.fixtures(), **asdict(trial), calls=recorder.calls,
                           mismatch=recorder.mismatch, shadow_s=recorder.shadow_s)
                write_json(path, row)
                before = "" if item["steps"] is None else f" (раньше {item['steps']})"
                print(f"{suite} task={task_id} state={state_id} {item['group']}: success={trial.success}, "
                      f"steps={trial.steps}/{limit}{before}, alarm={trial.alarms[:1]}, "
                      f"теневой путь {recorder.shadow_s:.1f}s, wall={trial.wall_s:.0f}s", flush=True)
        finally:
            if runner is not None:
                exp009.release(runner)
    return True


# ---------------------------------------------------------------- сигнал и тревога

def score_episodes(rows: list[dict]) -> tuple[list[dict], dict]:
    """Ряды сигналов по вызовам. Масштаб координат — по успешным калибровочным эпизодам набора."""
    eps, scales = [], {}
    for suite in SUITES:
        group = [r for r in rows if r["suite"] == suite]
        calibration = [r for r in group if r["group"] == "calibration" and r["success"]]
        if not calibration:
            if group:
                raise RuntimeError(f"{suite}: нет ни одного успешного калибровочного эпизода.")
            continue
        scales[suite] = {steps: path_scale([c[steps] for r in calibration for c in r["calls"]])
                         for steps in ("3", str(SHADOW_STEPS))}
        for r in group:
            series = {name: [round(accel(call[str(steps)], prefix, scales[suite][str(steps)], dims), 5)
                             for call in r["calls"]] for name, (steps, prefix, dims) in SCORES.items()}
            drift = dict((int(s), round(v, 5)) for s, v in r["chunk_drift"])
            series["drift"] = [drift.get(i * exp005.HORIZON) for i in range(len(r["calls"]))]
            alarm = r["alarms"][0] if r["alarms"] else (None, None)
            early = alarm[0] is not None and alarm[0] < r["steps"]
            eps.append(dict(suite=suite, group=r["group"], task_id=r["task_id"], state_id=r["state_id"],
                            success=bool(r["success"]), steps=r["steps"], expected_steps=r["expected_steps"],
                            alarm=alarm[0] if early else None, signal=alarm[1] if early else None,
                            vla_calls=r["vla_calls"], wall_s=round(r["wall_s"], 1), shadow_s=round(r["shadow_s"], 2),
                            series=series))
    return eps, {s: {k: v.round(5).tolist() for k, v in by.items()} for s, by in scales.items()}


def points(e: dict, name: str) -> list[tuple[int, float]]:
    """[(шаг эпизода, оценка)]: оценка известна до исполнения чанка."""
    return [(i * exp005.HORIZON, v) for i, v in enumerate(e["series"][name]) if v is not None]


def cusum(e: dict, name: str, rule: dict) -> list[tuple[int, float]]:
    total, out = 0.0, []
    for step, value in points(e, name):
        total = max(0.0, total + value - rule["mean"] - rule["slack"])
        out.append((step, total))
    return out


def calibrate(eps: list[dict], name: str, timeout: int, alpha: float) -> dict:
    """Среднее, запас и порог по успешным эпизодам, только шаги до тайм-аута (дальше решает он).

    Порог — порядковая статистика ⌈(M+1)(1−α)⌉ максимумов накопленной суммы (split conformal)."""
    values = [v for e in eps for step, v in points(e, name) if step < timeout]
    rule = dict(mean=float(np.mean(values)), slack=SLACK * float(np.std(values)))
    peaks = sorted(max((s for step, s in cusum(e, name, rule) if step < timeout), default=0.0) for e in eps)
    rank = min(math.ceil((len(peaks) + 1) * (1 - alpha) - 1e-9), len(peaks))
    return dict(**rule, threshold=peaks[rank - 1], episodes=len(peaks), alpha=alpha)


def alarm_step(e: dict, name: str, rule: dict) -> int | None:
    return next((step for step, s in cusum(e, name, rule) if s > rule["threshold"] and step < e["steps"]), None)


# ---------------------------------------------------------------- критерии

def wins(eps: list[dict], name: str, rule: dict, landmark: int) -> dict:
    """Сравнение каждой неудачи с каждым успехом на шаге landmark среди ещё идущих эпизодов."""
    alive = [e for e in eps if e["steps"] > landmark]
    peak = {id(e): max((s for step, s in cusum(e, name, rule) if step <= landmark), default=0.0) for e in alive}
    fails, succ = [e for e in alive if not e["success"]], [e for e in alive if e["success"]]
    p, n = np.array([peak[id(e)] for e in fails]), np.array([peak[id(e)] for e in succ])
    table = (p[:, None] > n[None]) + 0.5 * (p[:, None] == n[None]) if fails and succ else np.zeros((len(p), len(n)))
    same = np.array([[f["task_id"] == s["task_id"] for s in succ] for f in fails], dtype=bool).reshape(table.shape)
    return dict(table=table, same_task=same)


def interval(values: np.ndarray) -> list[float]:
    values = np.sort(values[np.isfinite(values)])
    return [float(values[int(0.025 * len(values))]), float(values[int(0.975 * len(values)) - 1])]


def resample(rng: np.random.Generator, n: int, reps: int) -> np.ndarray:
    """Сколько раз каждый из n эпизодов попал в каждую бутстрэп-выборку: [reps, n]."""
    return rng.multinomial(n, np.full(n, 1 / n), size=reps).astype(float)


def auc_report(tables: dict[str, dict[str, dict]], names: tuple[str, ...], reps: int = REPS) -> dict:
    """AUC по наборам и среднее с весами F·S/(F + S). Все сигналы сравниваются на одних и тех же выборках."""
    rng = np.random.default_rng(0)
    suites = [s for s in tables if tables[s][names[0]]["table"].size]
    if not suites:
        return {}
    shape = {s: tables[s][names[0]]["table"].shape for s in suites}
    weight = {s: f * n / (f + n) for s, (f, n) in shape.items()}
    total = sum(weight.values())
    draws = {s: (resample(rng, f, reps), resample(rng, n, reps)) for s, (f, n) in shape.items()}
    out, boots = {}, {}
    for name in names:
        by_suite, mean, boot = {}, 0.0, np.zeros(reps)
        for s in suites:
            table, same = tables[s][name]["table"], tables[s][name]["same_task"]
            cf, cs = draws[s]
            values = ((cf @ table) * cs).sum(1) / table.size
            by_suite[s] = dict(auc=float(table.mean()), ci95=interval(values), fails=shape[s][0], successes=shape[s][1],
                               within_task=float(table[same].mean()) if same.any() else None,
                               within_task_pairs=int(same.sum()))
            mean += weight[s] / total * float(table.mean())
            boot += weight[s] / total * values
        out[name] = dict(auc=mean, ci95=interval(boot), suites=by_suite)
        boots[name] = boot
    if MAIN in boots and CONTROL in boots:
        out["control_minus_main"] = dict(auc=out[CONTROL]["auc"] - out[MAIN]["auc"],
                                         ci95=interval(boots[CONTROL] - boots[MAIN]))
    return out


def stopping(eps: list[dict], timeout: int, alarms: list[int | None]) -> tuple[np.ndarray, np.ndarray]:
    """Для каждого эпизода: сохранён ли успех и сколько шагов потрачено при остановке по тревоге или в шаг timeout."""
    stop = np.array([min(timeout, a) if a is not None else timeout for a in alarms], dtype=float)
    steps = np.array([e["steps"] for e in eps], dtype=float)
    return np.array([e["success"] for e in eps]) * (steps <= stop), np.minimum(steps, stop)


def earliest(first: int | None, second: int | None) -> int | None:
    known = [s for s in (first, second) if s is not None]
    return min(known) if known else None


def gain_report(eps: list[dict], name: str, rules: dict[str, dict], reps: int = REPS) -> dict:
    """Прибавка выработки (успехи на 1000 шагов) от добавки сигнала к «дребезг + зависание + расхождение + T»."""
    rng = np.random.default_rng(0)
    suites, boot = {}, np.zeros(reps)
    for suite, conf in SUITES.items():
        group = [e for e in eps if e["suite"] == suite]
        if not group or not any(e["success"] for e in group):
            continue
        t = conf["timeout"]
        own = [alarm_step(e, name, rules[suite]) for e in group]
        old_kept, old_steps = stopping(group, t, [e["alarm"] for e in group])
        new_kept, new_steps = stopping(group, t, [earliest(e["alarm"], a) for e, a in zip(group, own)])
        c = resample(rng, len(group), reps)
        with np.errstate(divide="ignore", invalid="ignore"):
            values = 100 * ((c @ new_kept) / (c @ new_steps) / ((c @ old_kept) / (c @ old_steps)) - 1)
        caught = [a is not None and a < t for a in own]
        fails = [not e["success"] for e in group]
        old = 1000 * old_kept.sum() / old_steps.sum()
        new = 1000 * new_kept.sum() / new_steps.sum()
        suites[suite] = dict(
            episodes=len(group), fails=sum(fails), successes=len(group) - sum(fails), timeout=t,
            rate_before=float(old), rate_after=float(new), gain_pct=float(100 * (new / old - 1)) if old else None,
            ci95=interval(values), caught_before_timeout=sum(c_ and f for c_, f in zip(caught, fails)),
            false_alarms=sum(c_ and not f for c_, f in zip(caught, fails)),
            lost_before=int(sum(e["success"] for e in group) - old_kept.sum()),
            lost_after=int(sum(e["success"] for e in group) - new_kept.sum()))
        boot += values
    if len(suites) < len(SUITES) or any(d["gain_pct"] is None for d in suites.values()):
        return dict(gain_pct=None, ci95=None, suites=suites)
    return dict(gain_pct=float(np.mean([d["gain_pct"] for d in suites.values()])),
                ci95=interval(boot / len(suites)), suites=suites)


def analyze(eps: list[dict], missing: int, timing: dict, *, smoke: bool, mismatch: float,
            results: Path | None = None) -> dict:
    test = [e for e in eps if e["group"] == "test"]
    calibration = {s: [e for e in eps if e["suite"] == s and e["group"] == "calibration"] for s in SUITES}
    rules: dict[str, dict[str, dict]] = {}
    for alpha in (ALPHA, 0.10):
        for name in SERIES:
            rules[f"{name}@{alpha:.2f}"] = {
                s: calibrate([e for e in group if e["success"]], name, SUITES[s]["timeout"], alpha)
                for s, group in calibration.items() if any(e["success"] for e in group)}
    main_rules = {name: rules[f"{name}@{ALPHA:.2f}"] for name in SERIES}

    tables = {s: {name: wins([e for e in test if e["suite"] == s], name, main_rules[name][s], conf["landmark"])
                  for name in SERIES} for s, conf in SUITES.items() if s in main_rules[MAIN]}
    aucs = auc_report(tables, SERIES)
    gains = {key: gain_report(test, key.split("@")[0], by_suite) for key, by_suite in rules.items()
             if key.split("@")[0] in (MAIN, CONTROL)}

    # Все сигналы вместе против лучшего тайм-аута без сигналов (описательно).
    against_timeout = {}
    for suite, conf in SUITES.items():
        group = [e for e in test if e["suite"] == suite]
        if not any(e["success"] and e["steps"] <= conf["timeout_only"] for e in group):
            continue
        both = [dict(e, alarm=earliest(e["alarm"], alarm_step(e, MAIN, main_rules[MAIN][suite]))) for e in group]
        against_timeout[suite] = dict(
            old_signals=equal_cost.compare(group, conf["timeout_only"], conf["timeout"]),
            with_accel3=equal_cost.compare(both, conf["timeout_only"], conf["timeout"]))
    if results is not None and "libero_10" in against_timeout:
        past = [e for e in equal_cost.load_008(results) + equal_cost.load_009(results) if e["suite"] == "libero_10"]
        new = [e for e in test if e["suite"] == "libero_10"]
        # Тайм-ауты 301 и 400 подобраны в том числе на 008–009, поэтому это число немного завышено.
        against_timeout["libero_10"]["old_signals_with_008_009"] = equal_cost.compare(
            past + new, SUITES["libero_10"]["timeout_only"], SUITES["libero_10"]["timeout"])

    replays = {s: dict(episodes=len(group), successes=sum(e["success"] for e in group),
                       same_as_before=sum(e["success"] and e["steps"] == e["expected_steps"] for e in group))
               for s, group in calibration.items()}
    a, b = aucs.get(MAIN), gains[f"{MAIN}@{ALPHA:.2f}"]
    overhead = max((t["overhead"] for t in timing.values()), default=None)
    judged = not smoke
    verdict = dict(
        A_sees_failure=dict(passes=bool(a["ci95"][0] > 0.5) if judged and a else None,
                            auc=a["auc"] if a else None, ci95=a["ci95"] if a else None),
        B_useful=dict(passes=bool(b["ci95"][0] > 0) if judged and b["ci95"] else None,
                      gain_pct=b["gain_pct"], ci95=b["ci95"]),
        C_free=dict(passes=overhead <= MAX_OVERHEAD if overhead is not None else None, overhead=overhead))
    return dict(
        criteria=dict(signal=MAIN, alpha=ALPHA, slack_sigma=SLACK, max_overhead=MAX_OVERHEAD,
                      suites={s: {k: conf[k] for k in ("timeout_only", "timeout", "landmark")}
                              for s, conf in SUITES.items()}),
        smoke=smoke, verdict=verdict,
        checks=dict(episodes=len(eps), missing=missing, path_mismatch=mismatch, replays=replays),
        auc=aucs, gain=gains, against_timeout=against_timeout, rules=rules, timing=timing)


# ---------------------------------------------------------------- отчёт

def load(a: argparse.Namespace, plan: dict[str, list[dict]]) -> tuple[list[dict], int]:
    rows, missing = [], 0
    for suite, items in plan.items():
        for item in items:
            path = cache_path(a.cache, suite, item)
            if path.exists():
                rows.append(json.loads(path.read_text(encoding="utf-8")))
            else:
                missing += 1
    return rows, missing


def write_tables(out: Path, eps: list[dict], rules: dict[str, dict[str, dict]]) -> None:
    import pandas as pd

    episodes, scores = [], []
    for e in eps:
        key = dict(suite=e["suite"], task_id=e["task_id"], state_id=e["state_id"])
        own = {f"{name}_alarm": alarm_step(e, name, rules[f"{name}@{ALPHA:.2f}"][e["suite"]]) for name in (MAIN, CONTROL)}
        episodes.append(dict(**key, group=e["group"], success=int(e["success"]), steps=e["steps"],
                             expected_steps=e["expected_steps"], alarm=e["alarm"], signal=e["signal"], **own,
                             vla_calls=e["vla_calls"], wall_s=e["wall_s"], shadow_s=e["shadow_s"]))
        scores += [dict(**key, step=i * exp005.HORIZON, **{name: e["series"][name][i] for name in SERIES})
                   for i in range(len(e["series"][MAIN]))]
    frame = pd.DataFrame(episodes)
    whole = ["expected_steps", "alarm", *(f"{name}_alarm" for name in (MAIN, CONTROL))]
    frame[whole] = frame[whole].astype("Int64")
    frame.to_csv(out / "episodes.csv", index=False)
    pd.DataFrame(scores).to_csv(out / "scores.csv", index=False)


def read_tables(out: Path) -> list[dict]:
    """Обратно из episodes.csv и scores.csv: по ним вердикт пересчитывается без сырых данных."""
    series: dict[tuple, dict[str, list]] = {}
    for r in tb.read_csv(out / "scores.csv"):
        rows = series.setdefault((r["suite"], r["task_id"], r["state_id"]), {name: [] for name in SERIES})
        for name in SERIES:
            rows[name].append(tb.number(r[name]))

    def whole(text: str) -> int | None:
        return int(text) if text else None

    return [dict(suite=r["suite"], group=r["group"], task_id=int(r["task_id"]), state_id=int(r["state_id"]),
                 success=r["success"] == "1", steps=int(r["steps"]), expected_steps=whole(r["expected_steps"]),
                 alarm=whole(r["alarm"]), signal=r["signal"] or None, vla_calls=int(r["vla_calls"]),
                 wall_s=float(r["wall_s"]), shadow_s=float(r["shadow_s"]),
                 series=series[r["suite"], r["task_id"], r["state_id"]]) for r in tb.read_csv(out / "episodes.csv")]


def show(full: dict) -> None:
    def ci(d: dict, digits: int = 2) -> str:
        return "нет данных" if not d or d["ci95"] is None else \
            f"{d.get('auc', d.get('gain_pct')):+.{digits}f} [{d['ci95'][0]:+.{digits}f}, {d['ci95'][1]:+.{digits}f}]"

    for name in (*SERIES, "control_minus_main"):
        if name in full["auc"]:
            parts = ", ".join(f"{s[7:]} {d['auc']:.2f} ({d['fails']}/{d['successes']})"
                              for s, d in full["auc"][name].get("suites", {}).items())
            print(f"AUC на шаге W  {name:20s} {ci(full['auc'][name])} | {parts}")
    for key, d in full["gain"].items():
        parts = ", ".join(f"{s[7:]} {ci(v, 1)}, поймано {v['caught_before_timeout']}/{v['fails']}, ложных "
                          f"{v['false_alarms']}/{v['successes']}" for s, v in d["suites"].items())
        print(f"прибавка, %    {key:20s} {ci(d, 1)} | {parts}")
    for suite, kinds in full["against_timeout"].items():
        for kind, d in kinds.items():
            print(f"против лучшего тайм-аута {suite:15s} {kind:25s} {ci(d, 1)}")
    print(json.dumps({"verdict": full["verdict"], "checks": full["checks"], "timing": full["timing"]},
                     ensure_ascii=False, indent=1))
    if full["checks"]["path_mismatch"] > MAX_MISMATCH:
        print("ВНИМАНИЕ: записанный путь денойзинга не совпал с исполненным действием.")
    long = full["checks"]["replays"].get("libero_10")
    if long and long["same_as_before"] != long["episodes"]:
        print("ВНИМАНИЕ: повторы Long не совпали с 009 по длине или исходу.")


def write_report(out: Path, rows: list[dict], missing: int, config: dict, timing: dict, *, smoke: bool,
                 results: Path) -> dict:
    eps, scales = score_episodes(rows)
    full = analyze(eps, missing, timing, smoke=smoke, mismatch=max(r["mismatch"] for r in rows), results=results)
    full["scales"] = scales
    out.mkdir(parents=True, exist_ok=True)
    write_tables(out, eps, full["rules"])
    toggles = {f"{r['suite']}_t{r['task_id']}_s{r['state_id']}": r["gripper_toggle_steps"] for r in rows}
    (out / "gripper_toggles.json").write_text(
        "{\n" + ",\n".join(f'"{k}": {json.dumps(v)}' for k, v in toggles.items()) + "\n}\n", encoding="utf-8")
    write_json(out / "verdict.json", full)
    write_json(out / "meta.json", config)
    show(full)
    return full


def recheck(out: Path, results: Path) -> dict:
    stored = json.loads((out / "verdict.json").read_text(encoding="utf-8"))
    checks = stored["checks"]
    full = analyze(read_tables(out), checks["missing"], stored["timing"], smoke=stored["smoke"],
                   mismatch=checks["path_mismatch"], results=results)
    full["scales"] = stored["scales"]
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
        a.cache.mkdir(parents=True, exist_ok=True)
        for suite, items in plan.items():
            first = items[0]
            runner = make_runner(a, suite, [first["task_id"]])
            try:
                runner.configure(first["task_id"], first["state_id"], a.seed + first["state_id"], "fast")
                scene = exp009.check_scene(runner)
                slow, fast = exp009.check_cameras(runner)
                mismatch = check_probe(runner)
                timing = measure(runner)
                write_json(a.cache / f"timing_{suite}.json", timing)
                print(f"{suite}: сцена повторяется ({', '.join(scene)}), кадры совпали, шаг среды {1000 * slow:.0f} → "
                      f"{1000 * fast:.0f} мс; запись скоростей не меняет эпизод, расхождение пути {mismatch:.1e}; вызов "
                      f"{1000 * timing['usual']:.0f} мс, запись {100 * timing['overhead']:+.1f}%, теневые {SHADOW_STEPS} "
                      f"шагов {100 * timing['shadow_overhead']:+.0f}%", flush=True)
            finally:
                exp009.release(runner)
        return

    import torch

    device = torch.device(a.device)
    a.device = str(device)
    src = Path(__file__).parent
    config = dict(
        experiment="010", smoke=a.smoke, policy=POLICY_ID, policy_revision=POLICY_REVISION,
        plan={s: {g: [[i["task_id"], i["state_id"]] for i in items if i["group"] == g] for g in ("calibration", "test")}
              for s, items in plan.items()},
        suites=SUITES, horizon=exp005.HORIZON, variant=exp005.FAST, shadow_steps=SHADOW_STEPS,
        scores={k: [n, p, list(range(DIMS))[d]] for k, (n, p, d) in SCORES.items()}, slack_sigma=SLACK, alpha=ALPHA,
        lazy_cameras=True, scene_fix=True, signals=list(SIGNALS),
        chatter={"rule": "sustained", "G": exp006.GAP, "D": exp006.DURATION}, stall=STALL,
        drift_threshold=exp009.DRIFT_THRESHOLD, seed=a.seed, gripper_deadband=GRIPPER_DEADBAND,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cuda=torch.version.cuda, python=platform.python_version(), render=os.environ.get("MUJOCO_GL"),
        versions={n: metadata.version(n) for n in
                  ("lerobot", "torch", "transformers", "mujoco", "robosuite", "gymnasium", "hf-libero")},
        source_sha256={n: hashlib.sha256((src / n).read_bytes()).hexdigest()
                       for n in ("exp010.py", "denoise_probe.py", "equal_cost.py", "timeout_baseline.py", "exp009.py",
                                 "backtrack.py", "exp007.py", "exp006.py", "exp005.py", "detector.py", "loop.py",
                                 "lerobot_rollout.py", "lazy_cameras.py", "render.py")},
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
        timing = {p.stem.removeprefix("timing_"): json.loads(p.read_text(encoding="utf-8"))
                  for p in sorted(a.cache.glob("timing_*.json"))}
        write_report(a.out, rows, missing, config, timing, smoke=a.smoke, results=a.results)


if __name__ == "__main__":
    main()
