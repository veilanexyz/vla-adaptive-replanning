"""Эксперимент 005. Переносится ли детектор неудачи на другие наборы LIBERO.

Политика fast_10 (fp16, 3 шага денойзинга, горизонт 10), без реакций. Детектор
sustained(G=30, D=80) с параметрами, замороженными по 003b (подобраны на libero_object, лимит 280 шагов),
только записывает момент тревоги. Наборы: libero_spatial (лимит 220 шагов), libero_goal (300) —
там есть задачи без захвата предмета (ящик, плита), libero_10 (520, длинные задачи с несколькими захватами).

Дополнительно пишется траектория (норма команды перемещения и положение схвата на каждом шаге):
данные для второго признака — «зависания» без дребезга, который детектор 004 пропустил.

    python -m vla_replan.exp005 --out results/005_detector_transfer
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import os
import platform
import statistics
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

from .exp003 import wilson
from .lerobot_rollout import LEROBOT_VERSION, POLICY_ID, POLICY_REVISION, LiberoRollout
from .loop import RolloutProfile, SustainedMonitor, run_episode
from .pilot import GRIPPER_DEADBAND, write_json
from .render import pick_render_env

SUITES = ("libero_spatial", "libero_goal", "libero_10", "libero_object")
HORIZON = 10
FAST = {"precision": "fp16", "num_steps": 3}
DEFAULT_PLAN = "libero_spatial:0-9:0-4,libero_goal:0-9:0-2,libero_10:0-9:0-2"
# Заранее заданный критерий переноса (см. docs/plan.md): в наборе не меньше MIN_FAILS неудач,
# детектор ловит не меньше MIN_TPR из них и даёт ложные тревоги не больше чем на MAX_FPR успехов.
MIN_FAILS = 5
MIN_TPR = 0.6
MAX_FPR = 0.10
# Чувствительность к D (описательно, не для выбора параметров).
D_GRID = (40, 60, 80, 120, 160)


def parse_plan(text: str) -> dict[str, dict[int, list[int]]]:
    """'libero_spatial:0-9:0-4,libero_10:0-1:0-2' -> {suite: {task: [states]}}."""
    plan: dict[str, dict[int, list[int]]] = {}
    for part in text.split(","):
        try:
            suite, tasks, states = part.split(":")
            t_lo, t_hi = (int(x) for x in tasks.split("-"))
            s_lo, s_hi = (int(x) for x in states.split("-"))
        except ValueError:
            raise ValueError(f"плохой фрагмент плана {part!r}") from None
        if suite not in SUITES or not 0 <= t_lo <= t_hi <= 9 or not 0 <= s_lo <= s_hi <= 49:
            raise ValueError(f"плохой фрагмент плана {part!r}")
        if suite in plan:
            raise ValueError(f"набор {suite} указан дважды")
        plan[suite] = {t: list(range(s_lo, s_hi + 1)) for t in range(t_lo, t_hi + 1)}
    return plan


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, help="папка для возобновления (по умолчанию runs/<out>)")
    p.add_argument("--plan", default=DEFAULT_PLAN, help="набор:задачи:состояния через запятую")
    p.add_argument("--gap", type=int, default=30, help="G детектора sustained")
    p.add_argument("--duration", type=int, default=80, help="D детектора sustained")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-steps", type=int, help="короткий прогон для проверки (иначе лимит набора)")
    a = p.parse_args(argv)
    try:
        a.plan_map = parse_plan(a.plan)
    except ValueError as e:
        p.error(f"--plan: {e}")
    if a.max_steps is not None and not 10 <= a.max_steps <= 520:
        p.error("--max-steps: от 10 до 520")
    if a.cache is None:
        a.cache = Path("runs") / a.out.resolve().name
    if a.out.resolve() == a.cache.resolve():
        p.error("--out и --cache должны быть разными папками")
    return a


def collect(a: argparse.Namespace, *, profile: bool = False, samples: int = 1) -> list[dict]:
    rows = []
    for suite, tasks in a.plan_map.items():
        runner = None
        try:
            for task_id, states in tasks.items():
                for state_id in states:
                    path = a.cache / f"{suite}_t{task_id}_s{state_id}.json"
                    if path.exists():
                        rows.append(json.loads(path.read_text(encoding="utf-8")))
                        continue
                    if runner is None:
                        extra = {"samples": samples} if samples > 1 else {}
                        runner = LiberoRollout(device=a.device, task_ids=sorted(tasks),
                                               max_steps=a.max_steps, variants={"fast": FAST}, suite=suite,
                                               **extra)
                    seed = a.seed + state_id
                    runner.configure(task_id, state_id, seed, "fast")
                    timing = a.cache / f"timing_{suite}.json"
                    if samples > 1 and hasattr(runner, "benchmark") and not timing.exists():
                        write_json(timing, runner.benchmark())
                    profile_data = RolloutProfile(overlap_steps=HORIZON) if profile else None
                    m = run_episode(runner, max_steps=runner.max_steps, horizon=HORIZON,
                                    initial_gripper=runner.initial_gripper, deadband=GRIPPER_DEADBAND,
                                    monitor=SustainedMonitor(a.gap, a.duration), reaction="none",
                                    trace=True, profile=profile_data)
                    row = dict(suite=suite, task_id=task_id, task=runner.task, state_id=state_id, seed=seed,
                               max_steps=runner.max_steps, horizon=HORIZON, **runner.variant_info["fast"],
                               **asdict(m))
                    if profile_data is not None:
                        row.update(step_wall_s=profile_data.step_wall_s,
                                   chunk_drift=profile_data.chunk_drift)
                        if samples > 1:
                            row.update(chunk_spread=profile_data.chunk_spread, samples=samples)
                    write_json(path, row)
                    rows.append(row)
                    first = m.alarm_steps[0] if m.alarm_steps else None
                    print(f"{suite} task={task_id} state={state_id}: success={m.success}, "
                          f"steps={m.steps}/{runner.max_steps}, toggles={len(m.gripper_toggle_steps)}, "
                          f"alarm={first}, wall={m.wall_s:.1f}s", flush=True)
        finally:
            if runner is not None:
                runner.close()
                del runner
                gc.collect()
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
    return rows


def sustained_alarm(toggles: list[int], gap: int, duration: int) -> int | None:
    m = SustainedMonitor(gap, duration)
    for t in toggles:
        if m.update(t):
            return t
    return None


def longest_run(toggles: list[int], gap: int) -> int:
    """Самая долгая серия переключений с паузами ≤ gap (в шагах): непрерывная оценка дребезга."""
    best, start, prev = 0, None, None
    for t in toggles:
        if prev is None or t - prev > gap:
            start = t
        best = max(best, t - start)
        prev = t
    return best


def auc(pos: list[float], neg: list[float]) -> float | None:
    """Площадь под ROC (Манн — Уитни): вероятность, что у неудачи оценка выше, чем у успеха."""
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def detector_stats(eps: list[dict], gap: int, duration: int) -> dict:
    fails = [e for e in eps if not e["success"]]
    succ = [e for e in eps if e["success"]]
    caught = [(e, sustained_alarm(e["gripper_toggle_steps"], gap, duration)) for e in fails]
    caught = [(e, a) for e, a in caught if a is not None]
    false_alarms = [e for e in succ if sustained_alarm(e["gripper_toggle_steps"], gap, duration) is not None]
    steps_saved = sum(e["steps"] - a for e, a in caught)
    steps_total = sum(e["steps"] for e in eps)
    return dict(
        episodes=len(eps), fails=len(fails), successes=len(succ), caught=len(caught),
        false_alarms=len(false_alarms),
        tpr=len(caught) / len(fails) if fails else None,
        fpr=len(false_alarms) / len(succ) if succ else None,
        median_alarm_on_fail=float(statistics.median(a for _, a in caught)) if caught else None,
        median_alarm_on_fail_frac=(statistics.median(a / e["max_steps"] for e, a in caught)
                                   if caught else None),
        steps_saved=steps_saved, steps_total=steps_total,
        success_pct_with_stop=100 * (len(succ) - len(false_alarms)) / len(eps) if eps else None,
        auc_longest_run=auc([longest_run(e["gripper_toggle_steps"], gap) for e in fails],
                            [longest_run(e["gripper_toggle_steps"], gap) for e in succ]),
    )


def verdict(stats: dict) -> dict:
    if stats["fails"] < MIN_FAILS:
        return dict(transfers=None, reason=f"меньше {MIN_FAILS} неудач — вывод не делается")
    ok = stats["tpr"] >= MIN_TPR and stats["fpr"] is not None and stats["fpr"] <= MAX_FPR
    return dict(transfers=bool(ok), tpr=stats["tpr"], fpr=stats["fpr"])


def write_report(out: Path, rows: list[dict], config: dict, gap: int, duration: int) -> dict:
    import pandas as pd

    def save_csv(name: str, frame) -> None:
        temp = out / f"{name}.tmp"
        frame.to_csv(temp, index=False)
        temp.replace(out / f"{name}.csv")

    suites = list(dict.fromkeys(r["suite"] for r in rows))
    summary, sensitivity, per_task, report = [], [], [], {}
    for suite in suites:
        eps = [r for r in rows if r["suite"] == suite]
        st = detector_stats(eps, gap, duration)
        k, n = st["successes"], st["episodes"]
        lo, hi = wilson(k, n)
        summary.append(dict(suite=suite, max_steps=eps[0]["max_steps"], success_pct=100 * k / n,
                            ci95_lo=lo, ci95_hi=hi,
                            steps_per_episode=sum(e["steps"] for e in eps) / n,
                            toggles_per_episode=sum(len(e["gripper_toggle_steps"]) for e in eps) / n,
                            wall_s_per_episode=sum(e["wall_s"] for e in eps) / n,
                            **{key: v for key, v in st.items() if key not in ("steps_total",)}))
        report[suite] = dict(stats=st, verdict=verdict(st))
        for d in D_GRID:
            s = detector_stats(eps, gap, d)
            sensitivity.append(dict(suite=suite, G=gap, D=d, caught=s["caught"], fails=s["fails"],
                                    false_alarms=s["false_alarms"], successes=s["successes"]))
        for task_id in sorted({e["task_id"] for e in eps}):
            te = [e for e in eps if e["task_id"] == task_id]
            s = detector_stats(te, gap, duration)
            per_task.append(dict(suite=suite, task_id=task_id, task=te[0]["task"], episodes=len(te),
                                 successes=s["successes"], caught=s["caught"],
                                 false_alarms=s["false_alarms"],
                                 toggles_per_episode=sum(len(e["gripper_toggle_steps"]) for e in te) / len(te)))
    full = dict(criterion=dict(min_fails=MIN_FAILS, min_tpr=MIN_TPR, max_fpr=MAX_FPR,
                               detector={"rule": "sustained", "G": gap, "D": duration}),
                suites=report)

    eps_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("action_norms", "eef_xyz")} for r in rows])
    eps_df["first_alarm"] = eps_df.alarm_steps.map(lambda a: a[0] if a else None)
    for key in ("executed_horizons", "completed_horizons", "gripper_toggle_steps", "alarm_steps",
                "retreat_heights"):
        eps_df[key] = eps_df[key].map(json.dumps)
    out.mkdir(parents=True, exist_ok=True)
    save_csv("episodes", eps_df)
    save_csv("summary", pd.DataFrame(summary))
    save_csv("sensitivity", pd.DataFrame(sensitivity))
    save_csv("per_task", pd.DataFrame(per_task))
    # Траектории отдельно и компактно: на каждый эпизод — норма команды и положение схвата по шагам.
    traces = {f"{r['suite']}_t{r['task_id']}_s{r['state_id']}": dict(
        success=r["success"], toggles=r["gripper_toggle_steps"], action_norms=r["action_norms"],
        eef_xyz=r["eef_xyz"]) for r in rows}
    temp = out / "traces.tmp"
    temp.write_text(json.dumps(traces, separators=(",", ":")), encoding="utf-8")
    temp.replace(out / "traces.json")
    write_json(out / "verdict.json", full)
    write_json(out / "meta.json", config)
    print(pd.DataFrame(summary)[["suite", "success_pct", "fails", "caught", "false_alarms",
                                 "median_alarm_on_fail", "auc_longest_run"]].round(3).to_string(index=False))
    print(json.dumps(full, ensure_ascii=False, indent=1))
    return full


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    version = metadata.version("lerobot")
    if version != LEROBOT_VERSION:
        raise RuntimeError(f"Нужен LeRobot {LEROBOT_VERSION}, установлен {version}.")
    os.environ.update(pick_render_env())
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch

    device = torch.device(a.device)
    a.device = str(device)
    src = Path(__file__).parent
    config = dict(
        experiment="005", policy=POLICY_ID, policy_revision=POLICY_REVISION,
        plan={s: {str(t): v for t, v in tasks.items()} for s, tasks in a.plan_map.items()},
        horizon=HORIZON, variant=FAST, detector={"rule": "sustained", "G": a.gap, "D": a.duration},
        seed=a.seed, max_steps=a.max_steps, gripper_deadband=GRIPPER_DEADBAND,
        device=a.device, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cuda=torch.version.cuda, python=platform.python_version(), render=os.environ.get("MUJOCO_GL"),
        versions={n: metadata.version(n) for n in
                  ("lerobot", "torch", "transformers", "mujoco", "robosuite", "gymnasium", "hf-libero")},
        source_sha256={n: hashlib.sha256((src / n).read_bytes()).hexdigest()
                       for n in ("exp005.py", "exp003.py", "loop.py", "lerobot_rollout.py", "render.py")},
    )
    a.cache.mkdir(parents=True, exist_ok=True)
    with (a.cache / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Другой процесс уже пишет в {a.cache}.") from None
        for path in (a.cache / "meta.json", a.out / "meta.json"):
            if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
                raise ValueError(f"Конфигурация отличается от {path}. Выберите новую папку.")
        write_json(a.cache / "meta.json", config)
        rows = collect(a)
        write_report(a.out, rows, config, a.gap, a.duration)


if __name__ == "__main__":
    main()
