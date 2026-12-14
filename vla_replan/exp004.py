"""Эксперимент 004. Детектор неудачи в петле и реакция на тревогу.

Политика fast_10 из 003 (fp16, 3 шага денойзинга, горизонт 10). Онлайн-детектор
sustained(G=30, D=80) — параметры заморожены по анализу 003b. Методы (реакции на тревогу):
- none     — только записать момент первой тревоги (контроль);
- resample — сменить seed шума и перепланировать с горизонтом 1 в течение 20 шагов;
- retreat  — открыть захват и поднять руку (5 + 10 скриптовых шагов), затем перепланировать.
Досрочная остановка (stop) не прогоняется отдельно: она совпадает с none до первой тревоги,
поэтому её эффект считается по эпизодам none.

Начальные состояния новые (13+): по умолчанию 30 для задачи 0 (там больше всего неудач)
и по 10 для задач 1–2. Все методы проходят одни и те же состояния и seed.

    python -m vla_replan.exp004 --out results/004_detector_reactions
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

from .exp003 import mcnemar_exact_p, wilson
from .lerobot_rollout import LEROBOT_VERSION, POLICY_ID, POLICY_REVISION, SUITE, LiberoRollout
from .loop import SustainedMonitor, run_episode
from .pilot import GRIPPER_DEADBAND, write_json
from .render import pick_render_env

METHODS = ("none", "resample", "retreat")
HORIZON = 10
FAST = {"precision": "fp16", "num_steps": 3}
DEFAULT_PLAN = "0:13-42,1:13-22,2:13-22"
# Заранее заданный критерий полезности реакции (см. docs/plan.md).
MIN_GAIN_TASK0_PP = 10.0
MAX_LOST_TASKS12 = 1


def parse_plan(text: str) -> dict[int, list[int]]:
    """'0:13-42,1:13-22' -> {0: [13..42], 1: [13..22]}."""
    plan = {}
    for part in text.split(","):
        task, rng = part.split(":")
        lo, hi = (int(x) for x in rng.split("-"))
        if not 0 <= int(task) <= 9 or not 0 <= lo <= hi <= 49:
            raise ValueError(f"плохой фрагмент плана {part!r}")
        plan[int(task)] = list(range(lo, hi + 1))
    return plan


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, help="папка для возобновления (по умолчанию runs/<out>)")
    p.add_argument("--plan", default=DEFAULT_PLAN, help="задача:состояния, напр. 0:13-42,1:13-22")
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--gap", type=int, default=30, help="G детектора sustained")
    p.add_argument("--duration", type=int, default=80, help="D детектора sustained")
    p.add_argument("--max-reactions", type=int, default=2)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-steps", type=int, help="короткий прогон для проверки, от 10 шагов")
    a = p.parse_args(argv)
    try:
        a.plan_map = parse_plan(a.plan)
    except ValueError as e:
        p.error(f"--plan: {e}")
    if len(set(a.methods)) != len(a.methods):
        p.error("--methods: методы не должны повторяться")
    if a.max_steps is not None and not 10 <= a.max_steps <= 280:
        p.error("--max-steps: от 10 до 280")
    if a.cache is None:
        a.cache = Path("runs") / a.out.resolve().name
    if a.out.resolve() == a.cache.resolve():
        p.error("--out и --cache должны быть разными папками")
    return a


def collect(a: argparse.Namespace) -> list[dict]:
    rows, runner = [], None
    try:
        for task_id, states in a.plan_map.items():
            for index, state_id in enumerate(states):
                offset = (index + task_id) % len(a.methods)
                for method in a.methods[offset:] + a.methods[:offset]:
                    path = a.cache / f"t{task_id}_s{state_id}_{method}.json"
                    if path.exists():
                        rows.append(json.loads(path.read_text(encoding="utf-8")))
                        continue
                    if runner is None:
                        runner = LiberoRollout(device=a.device, task_ids=sorted(a.plan_map),
                                               max_steps=a.max_steps, variants={"fast": FAST})
                    seed = a.seed + state_id
                    runner.configure(task_id, state_id, seed, "fast")
                    m = run_episode(runner, max_steps=runner.max_steps, horizon=HORIZON,
                                    initial_gripper=runner.initial_gripper, deadband=GRIPPER_DEADBAND,
                                    monitor=SustainedMonitor(a.gap, a.duration), reaction=method,
                                    max_reactions=a.max_reactions, reseed_base=0)
                    row = dict(suite=SUITE, task_id=task_id, task=runner.task, state_id=state_id,
                               seed=seed, method=method, horizon=HORIZON, **runner.variant_info["fast"],
                               **asdict(m))
                    write_json(path, row)
                    rows.append(row)
                    first = m.alarm_steps[0] if m.alarm_steps else None
                    print(f"task={task_id} state={state_id} {method}: success={m.success}, "
                          f"steps={m.steps}, alarm={first}, reactions={m.reactions}, "
                          f"heights={m.retreat_heights}, wall={m.wall_s:.1f}s", flush=True)
    finally:
        if runner is not None:
            runner.close()
    return rows


def stop_effect(none_eps) -> dict:
    """Что дала бы досрочная остановка по первой тревоге (считается по эпизодам none)."""
    alarmed = none_eps[none_eps.first_alarm.notna()]
    fails = none_eps[~none_eps.success]
    caught = alarmed[~alarmed.success]
    false_alarms = alarmed[alarmed.success]
    return dict(
        episodes=len(none_eps), fails=len(fails), successes=int(none_eps.success.sum()),
        caught=len(caught), false_alarms=len(false_alarms),
        tpr=len(caught) / len(fails) if len(fails) else None,
        fpr=len(false_alarms) / int(none_eps.success.sum()) if none_eps.success.sum() else None,
        median_alarm_on_fail=float(caught.first_alarm.median()) if len(caught) else None,
        steps_saved=int((caught.steps - caught.first_alarm).sum()),
        steps_total=int(none_eps.steps.sum()),
        success_pct_with_stop=100 * (int(none_eps.success.sum()) - len(false_alarms)) / len(none_eps),
        success_pct_without_stop=100 * float(none_eps.success.mean()),
    )


def write_report(out: Path, rows: list[dict], config: dict, methods: list[str]) -> dict:
    import pandas as pd

    def save_csv(name: str, frame) -> None:
        temp = out / f"{name}.tmp"
        frame.to_csv(temp, index=False)
        temp.replace(out / f"{name}.csv")

    eps = pd.DataFrame(rows)
    eps["first_alarm"] = eps.alarm_steps.map(lambda a: a[0] if a else None)
    eps["inference_s"] = eps.prediction_s + eps.action_processing_s

    summary = []
    for scope, frame in [("all", eps)] + [(f"task_{t}", g) for t, g in eps.groupby("task_id")]:
        for method in methods:
            g = frame[frame.method == method]
            if g.empty:
                continue
            k, n = int(g.success.sum()), len(g)
            lo, hi = wilson(k, n)
            summary.append(dict(
                scope=scope, method=method, episodes=n, successes=k, success_pct=100 * k / n,
                ci95_lo=lo, ci95_hi=hi, alarm_rate=float(g.first_alarm.notna().mean()),
                reactions_per_episode=g.reactions.mean(), steps_per_episode=g.steps.mean(),
                calls_per_episode=g.vla_calls.mean(), inference_s_per_episode=g.inference_s.mean(),
                wall_s_per_episode=g.wall_s.mean()))
    summary = pd.DataFrame(summary)

    paired = []
    cols = ["task_id", "state_id", "success", "steps", "wall_s"]
    ref = eps.loc[eps.method == "none", cols]
    for method in methods:
        if method == "none":
            continue
        m = eps.loc[eps.method == method, cols]
        pairs = m.merge(ref, on=["task_id", "state_id"], validate="one_to_one", suffixes=("_m", "_none"))
        for scope, frame in [("all", pairs), ("task_0", pairs[pairs.task_id == 0]),
                             ("tasks_1_2", pairs[pairs.task_id != 0])]:
            if frame.empty:
                continue
            b = int((frame.success_m & ~frame.success_none).sum())
            c = int((~frame.success_m & frame.success_none).sum())
            paired.append(dict(scope=scope, method=method, pairs=len(frame), gained=b, lost=c,
                               success_diff_pp=100 * (b - c) / len(frame),
                               mcnemar_p=mcnemar_exact_p(b, c),
                               wall_s_diff=(frame.wall_s_m - frame.wall_s_none).mean()))
    paired_df = pd.DataFrame(paired)

    verdict = {}
    for method in methods:
        if method == "none" or paired_df.empty:
            continue
        t0 = paired_df[(paired_df.method == method) & (paired_df.scope == "task_0")]
        t12 = paired_df[(paired_df.method == method) & (paired_df.scope == "tasks_1_2")]
        gain = float(t0.success_diff_pp.iloc[0]) if len(t0) else None
        lost = int(t12.lost.iloc[0]) if len(t12) else None
        verdict[method] = dict(
            task0_gain_pp=gain, tasks12_lost=lost,
            useful=(gain is not None and gain >= MIN_GAIN_TASK0_PP and lost is not None
                    and lost <= MAX_LOST_TASKS12))
    none_eps = eps[eps.method == "none"]
    report = dict(criterion=dict(min_gain_task0_pp=MIN_GAIN_TASK0_PP, max_lost_tasks12=MAX_LOST_TASKS12),
                  verdict=verdict, stop=stop_effect(none_eps) if len(none_eps) else None)

    for key in ("executed_horizons", "completed_horizons", "gripper_toggle_steps", "alarm_steps",
                "retreat_heights"):
        eps[key] = eps[key].map(json.dumps)
    out.mkdir(parents=True, exist_ok=True)
    save_csv("episodes", eps)
    save_csv("summary", summary)
    save_csv("paired", paired_df)
    write_json(out / "verdict.json", report)
    write_json(out / "meta.json", config)
    print(summary[summary.scope == "all"][["method", "success_pct", "alarm_rate", "reactions_per_episode",
                                           "wall_s_per_episode"]].round(3).to_string(index=False))
    if not paired_df.empty:
        print(paired_df.round(3).to_string(index=False))
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return report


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
        experiment="004", suite=SUITE, policy=POLICY_ID, policy_revision=POLICY_REVISION,
        plan={str(k): v for k, v in a.plan_map.items()}, methods=list(a.methods), horizon=HORIZON,
        variant=FAST, detector={"rule": "sustained", "G": a.gap, "D": a.duration},
        max_reactions=a.max_reactions, seed=a.seed, max_steps=a.max_steps or 280,
        gripper_deadband=GRIPPER_DEADBAND,
        device=a.device, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cuda=torch.version.cuda, python=platform.python_version(), render=os.environ.get("MUJOCO_GL"),
        versions={n: metadata.version(n) for n in
                  ("lerobot", "torch", "transformers", "mujoco", "robosuite", "gymnasium", "hf-libero")},
        source_sha256={n: hashlib.sha256((src / n).read_bytes()).hexdigest()
                       for n in ("exp004.py", "exp003.py", "loop.py", "lerobot_rollout.py", "render.py")},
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
        write_report(a.out, rows, config, list(a.methods))


if __name__ == "__main__":
    main()
