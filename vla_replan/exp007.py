"""Эксперимент 007. Монитор и тайм-аут на одних траекториях SmolVLA."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
from importlib import metadata
from pathlib import Path

from . import exp005, exp006
from .detector import STALL
from .lerobot_rollout import LEROBOT_VERSION, POLICY_ID, POLICY_REVISION
from .pilot import GRIPPER_DEADBAND, write_json
from .render import pick_render_env

# Последний шаг успешного эпизода в каждом наборе 005. Заморожены до прогона 007.
TIMEOUTS = {"libero_spatial": 138, "libero_goal": 182, "libero_10": 399}
DEFAULT_PLAN = ",".join(f"{suite}:0-9:10-14" for suite in TIMEOUTS)
DRIFT_SUITES = ("libero_spatial", "libero_goal")
DRIFT_CALIBRATION_STATES = (10, 11)
METHODS = ("full", "timeout", "monitor", "hybrid")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--plan", default=DEFAULT_PLAN)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, help="короткий прогон для проверки, от 21 шага")
    args = parser.parse_args(argv)
    try:
        args.plan_map = exp005.parse_plan(args.plan)
    except ValueError as exc:
        parser.error(str(exc))
    for suite, tasks in args.plan_map.items():
        if suite not in TIMEOUTS:
            parser.error(f"Для {suite} нет замороженного тайм-аута")
        if any(state < 10 for states in tasks.values() for state in states):
            parser.error("Для 007 используйте начальные состояния от 10")
    if args.max_steps is not None and not 21 <= args.max_steps <= 520:
        parser.error("--max-steps: от 21 до 520")
    if args.cache is None:
        args.cache = Path("runs") / args.out.resolve().name
    if args.cache.resolve() == args.out.resolve():
        parser.error("--out и --cache должны быть разными папками")
    args.gap, args.duration = exp006.GAP, exp006.DURATION
    return args


def stop_steps(length: int, timeout: int, alarm: int | None) -> dict[str, int]:
    timed = min(length, timeout)
    monitored = min(length, alarm) if alarm is not None else length
    return dict(full=length, timeout=timed, monitor=monitored, hybrid=min(timed, monitored))


def stop_records(row: dict, alarms: dict) -> list[dict]:
    length = row["steps"]
    ends = stop_steps(length, TIMEOUTS[row["suite"]], alarms["either"])
    return [dict(method=method, steps=step,
                 success=bool(row["success"] and step == length),
                 lost_success=bool(row["success"] and step < length),
                 vla_calls=row["vla_calls"] if step == length else math.ceil(step / exp005.HORIZON),
                 wall_s=row["wall_s"] if step == length else row["step_wall_s"][step - 1])
            for method, step in ends.items()]


def sustained_drift(scores: list) -> list[tuple[int, float]]:
    """Оценка на текущем запросе при двух подряд доступных сравнениях чанков."""
    return [(step, min(old, new)) for (prev, old), (step, new) in zip(scores, scores[1:])
            if step - prev == exp005.HORIZON]


def detection_stats(rows: list[dict], threshold: float | None) -> dict:
    counts = dict(fails=0, successes=0, caught=0, false_alarms=0,
                  additional_caught=0, additional_false_alarms=0)
    for row in rows:
        alarm = row["monitor_alarm"]
        monitor = alarm is not None and alarm < row["steps"]
        drift = threshold is not None and any(step < row["steps"] and score >= threshold
                                              for step, score in row["sustained_drift"])
        if row["success"]:
            counts["successes"] += 1
            counts["false_alarms"] += monitor or drift
            counts["additional_false_alarms"] += drift and not monitor
        else:
            counts["fails"] += 1
            counts["caught"] += monitor or drift
            counts["additional_caught"] += drift and not monitor
    counts["tpr"] = counts["caught"] / counts["fails"] if counts["fails"] else None
    counts["fpr"] = counts["false_alarms"] / counts["successes"] if counts["successes"] else None
    return counts


def select_drift_threshold(rows: list[dict]) -> float | None:
    baseline = detection_stats(rows, None)
    if not baseline["fails"] or baseline["fpr"] is None or baseline["fpr"] > exp006.MAX_FPR:
        return None
    peaks = {max((score for step, score in row["sustained_drift"] if step < row["steps"]),
                 default=-math.inf) for row in rows}
    best = None
    for threshold in sorted(peaks - {-math.inf}):
        stats = detection_stats(rows, threshold)
        if stats["fpr"] > exp006.MAX_FPR or stats["additional_caught"] == 0:
            continue
        key = (stats["additional_caught"], -stats["additional_false_alarms"], threshold)
        if best is None or key > best:
            best = key
    return best[2] if best is not None else None


def drift_report(rows: list[dict]) -> dict:
    candidate = [r for r in rows if r["suite"] in DRIFT_SUITES]
    calibration = [r for r in candidate if r["state_id"] in DRIFT_CALIBRATION_STATES]
    held = [r for r in candidate if r["state_id"] not in DRIFT_CALIBRATION_STATES]
    threshold = select_drift_threshold(calibration)
    scopes = {suite: [r for r in held if r["suite"] == suite] for suite in DRIFT_SUITES}
    scopes["all"] = held
    return dict(calibration_states=list(DRIFT_CALIBRATION_STATES),
                held_out_states=sorted({r["state_id"] for r in held}),
                max_fpr=exp006.MAX_FPR, threshold=threshold, method_selected=threshold is not None,
                calibration=detection_stats(calibration, threshold),
                held_out={scope: dict(monitor=detection_stats(eps, None),
                                      monitor_and_drift=detection_stats(eps, threshold))
                          for scope, eps in scopes.items() if eps})


def write_report(out: Path, rows: list[dict], config: dict) -> None:
    import pandas as pd

    out.mkdir(parents=True, exist_ok=True)
    episodes, decisions, overlap, prefix_times = [], [], [], {}
    for row in rows:
        key = {name: row[name] for name in ("suite", "task_id", "state_id")}
        alarms = exp006.alarms(row)
        scores = row["chunk_drift"]
        sustained = sustained_drift(scores)
        episodes.append(dict(**key, success=row["success"], steps=row["steps"],
                             monitor_alarm=alarms["either"], sustained_drift=sustained))
        decisions.extend(dict(**key, **record, chatter_alarm=alarms["chatter"],
                              stall_alarm=alarms["stall"]) for record in stop_records(row, alarms))
        overlap.extend(dict(**key, success=row["success"], step=step, rms=score) for step, score in scores)
        episode_id = f"{row['suite']}_t{row['task_id']}_s{row['state_id']}"
        prefix_times[episode_id] = [round(seconds, 4) for seconds in row["step_wall_s"]]

    decisions_df = pd.DataFrame(decisions)
    summary = []
    for scope in [*decisions_df.suite.unique(), "all"]:
        group = decisions_df if scope == "all" else decisions_df[decisions_df.suite == scope]
        base = group[group.method == "full"]
        for method in METHODS:
            eps = group[group.method == method]
            wall_s, steps = eps.wall_s.sum(), eps.steps.sum()
            summary.append(dict(scope=scope, method=method, episodes=len(eps), successes=eps.success.sum(),
                                lost_successes=eps.lost_success.sum(), success_pct=100 * eps.success.mean(),
                                steps=steps, steps_saved_pct=100 * (1 - steps / base.steps.sum()),
                                vla_calls=eps.vla_calls.sum(), wall_s=wall_s,
                                wall_saved_pct=100 * (1 - wall_s / base.wall_s.sum()),
                                successes_per_hour=3600 * eps.success.sum() / wall_s))

    summary_df = pd.DataFrame(summary)
    overlap_df = pd.DataFrame(overlap, columns=["suite", "task_id", "state_id", "success", "step", "rms"])
    for name, frame in (("summary", summary_df), ("stop_decisions", decisions_df), ("chunk_overlap", overlap_df)):
        temp = out / f"{name}.tmp"
        frame.to_csv(temp, index=False)
        temp.replace(out / f"{name}.csv")
    write_json(out / "drift_report.json", drift_report(episodes))
    (out / "prefix_wall_s.tmp").write_text(json.dumps(prefix_times, separators=(",", ":")), encoding="utf-8")
    (out / "prefix_wall_s.tmp").replace(out / "prefix_wall_s.json")
    write_json(out / "meta.json", config)
    print(summary_df[["scope", "method", "successes", "lost_successes", "steps_saved_pct",
                      "wall_saved_pct", "successes_per_hour"]].round(2).to_string(index=False), flush=True)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    version = metadata.version("lerobot")
    if version != LEROBOT_VERSION:
        raise RuntimeError(f"Нужен LeRobot {LEROBOT_VERSION}, установлен {version}.")
    os.environ.update(pick_render_env())
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch

    device = torch.device(args.device)
    args.device = str(device)
    src = Path(__file__).parent
    config = dict(
        experiment="007", policy=POLICY_ID, policy_revision=POLICY_REVISION,
        plan={s: {str(t): v for t, v in tasks.items()} for s, tasks in args.plan_map.items()},
        horizon=exp005.HORIZON, variant=exp005.FAST, timeouts=TIMEOUTS,
        chatter={"rule": "sustained", "G": exp006.GAP, "D": exp006.DURATION}, stall=STALL,
        drift=dict(suites=list(DRIFT_SUITES), calibration_states=list(DRIFT_CALIBRATION_STATES),
                   overlap_steps=exp005.HORIZON, consecutive_scores=2, max_fpr=exp006.MAX_FPR),
        seed=args.seed, max_steps=args.max_steps, gripper_deadband=GRIPPER_DEADBAND,
        device=args.device, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cuda=torch.version.cuda, python=platform.python_version(), render=os.environ.get("MUJOCO_GL"),
        versions={n: metadata.version(n) for n in
                  ("lerobot", "torch", "transformers", "mujoco", "robosuite", "gymnasium", "hf-libero")},
        source_sha256={n: hashlib.sha256((src / n).read_bytes()).hexdigest()
                       for n in ("exp007.py", "exp006.py", "exp005.py", "detector.py", "loop.py",
                                 "lerobot_rollout.py", "render.py")},
    )
    args.cache.mkdir(parents=True, exist_ok=True)
    with (args.cache / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Другой процесс уже пишет в {args.cache}.") from None
        for path in (args.cache / "meta.json", args.out / "meta.json"):
            if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
                raise ValueError(f"Конфигурация отличается от {path}. Выберите новую папку.")
        write_json(args.cache / "meta.json", config)
        rows = exp005.collect(args, profile=True)
        write_report(args.out, rows, config)


if __name__ == "__main__":
    main()
