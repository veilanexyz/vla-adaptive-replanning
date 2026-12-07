"""Эксперимент 002. Парное сравнение горизонтов SmolVLA на LIBERO-Object."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
from collections import Counter
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from random import Random

from .lerobot_rollout import LEROBOT_VERSION, POLICY_ID, POLICY_REVISION, SUITE, LiberoRollout
from .loop import run_episode
from .render import pick_render_env

FIXED = {f"fixed_{n}": n for n in (1, 3, 5, 10)}
GRIPPER = "gripper"
RANDOM = "random"
METHODS = (*FIXED, GRIPPER, RANDOM)
MAX_HORIZON = 10
GRIPPER_DEADBAND = 0.2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="папка компактных результатов")
    parser.add_argument("--cache", type=Path, help="папка для возобновления (по умолчанию runs/<out>)")
    parser.add_argument("--task-ids", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--calibration-states", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--eval-states", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, help="короткий прогон для проверки, от 10 шагов")
    args = parser.parse_args(argv)
    for label, ids in (("--task-ids", args.task_ids), ("--calibration-states", args.calibration_states),
                       ("--eval-states", args.eval_states)):
        if min(ids) < 0 or len(set(ids)) != len(ids):
            parser.error(f"{label}: нужны уникальные неотрицательные индексы")
    if max(args.task_ids) > 9:
        parser.error("--task-ids: в LIBERO-Object задачи имеют индексы 0–9")
    if set(args.calibration_states) & set(args.eval_states):
        parser.error("Калибровочные и оценочные начальные состояния должны различаться.")
    if not 0 <= args.seed <= 2**32 - 51:
        parser.error("--seed: нужен неотрицательный seed с запасом на 50 начальных состояний")
    if max(*args.calibration_states, *args.eval_states) > 49:
        parser.error("LIBERO-Object: индексы начальных состояний должны быть в диапазоне 0–49")
    if args.max_steps is not None and not MAX_HORIZON <= args.max_steps <= 280:
        parser.error(f"--max-steps: укажите от {MAX_HORIZON} до 280 шагов")
    if args.cache is None:
        args.cache = Path("runs") / args.out.resolve().name
    if args.out.resolve() == args.cache.resolve():
        parser.error("--out и --cache должны быть разными папками")
    return args


def write_json(path: Path, data) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def collect(args: argparse.Namespace) -> tuple[list[dict], dict[int, dict[int, int]]]:
    rows = []
    calibration = {}
    runner = None

    def episode(task_id: int, state_id: int, split: str, method: str, horizons=()) -> dict:
        nonlocal runner
        path = args.cache / f"{split}_t{task_id}_s{state_id}_{method}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        if runner is None:
            runner = LiberoRollout(device=args.device, task_ids=args.task_ids, max_steps=args.max_steps)
        seed = args.seed + state_id
        runner.configure(task_id, state_id, seed)
        metrics = run_episode(
            runner, max_steps=runner.max_steps, horizon=FIXED.get(method, MAX_HORIZON),
            gripper_trigger=method == GRIPPER, initial_gripper=runner.initial_gripper,
            deadband=GRIPPER_DEADBAND, random_horizons=horizons,
            rng=Random(f"{seed}:{task_id}:horizon") if method == RANDOM else None,
        )
        row = dict(suite=SUITE, task_id=task_id, task=runner.task, state_id=state_id,
                   seed=seed, split=split, method=method, **asdict(metrics))
        write_json(path, row)
        print(f"[{split}] task={task_id} state={state_id} {method}: "
              f"success={metrics.success}, steps={metrics.steps}, calls={metrics.vla_calls}, "
              f"wall={metrics.wall_s:.1f}s", flush=True)
        return row

    try:
        for task_id in args.task_ids:
            lengths = []
            for state_id in args.calibration_states:
                row = episode(task_id, state_id, "calibration", GRIPPER)
                rows.append(row)
                lengths.extend(row["completed_horizons"])
            if not lengths:
                raise RuntimeError(f"Задача {task_id}: калибровка не дала ни одного полного горизонта.")
            # Canonical order keeps the random control identical after a resume.
            horizons = tuple(sorted(lengths))
            calibration[task_id] = dict(Counter(horizons))
            for index, state_id in enumerate(args.eval_states):
                offset = (index + task_id) % len(METHODS)
                for method in METHODS[offset:] + METHODS[:offset]:
                    rows.append(episode(task_id, state_id, "evaluation", method, horizons))
    finally:
        if runner is not None:
            runner.close()
    return rows, calibration


def write_report(out: Path, rows: list[dict], calibration: dict, config: dict) -> None:
    import pandas as pd

    def save_csv(name, frame):
        temp = out / f"{name}.tmp"
        frame.to_csv(temp, index=False)
        temp.replace(out / f"{name}.csv")

    all_episodes = pd.DataFrame(rows)
    all_episodes["inference_s"] = all_episodes.prediction_s + all_episodes.action_processing_s
    evaluation = all_episodes[all_episodes.split == "evaluation"]
    summary = evaluation.groupby("method", sort=False).agg(
        episodes=("success", "size"), successes=("success", "sum"),
        success_rate=("success", "mean"), steps_per_episode=("steps", "mean"),
        calls_per_episode=("vla_calls", "mean"), cuts_per_episode=("gripper_cuts", "mean"),
        prediction_s_per_episode=("prediction_s", "mean"),
        inference_s_per_episode=("inference_s", "mean"), env_s_per_episode=("env_s", "mean"),
        wall_s_per_episode=("wall_s", "mean"),
    ).loc[list(METHODS)].reset_index()
    summary["success_%"] = 100 * summary.pop("success_rate")

    paired = []
    columns = ["task_id", "state_id", "success", "vla_calls", "inference_s"]
    gripper = evaluation.loc[evaluation.method == GRIPPER, columns]
    for method in (*FIXED, RANDOM):
        comparator = evaluation.loc[evaluation.method == method, columns]
        pairs = gripper.merge(comparator, on=["task_id", "state_id"], validate="one_to_one",
                              suffixes=("_gripper", "_control"))
        if len(pairs) != len(gripper) or len(pairs) != len(comparator):
            raise ValueError(f"Неполное парное сравнение для {method}")
        wins = (pairs.success_gripper & ~pairs.success_control).sum()
        losses = (~pairs.success_gripper & pairs.success_control).sum()
        paired.append(dict(control=method, pairs=len(pairs), gripper_only=wins, control_only=losses,
                           gripper_minus_control_success_pp=100 * (wins - losses) / len(pairs),
                           gripper_minus_control_calls=(pairs.vla_calls_gripper - pairs.vla_calls_control).mean(),
                           gripper_minus_control_inference_s=(pairs.inference_s_gripper - pairs.inference_s_control).mean()))

    for key in ("executed_horizons", "completed_horizons"):
        all_episodes[key] = all_episodes[key].map(json.dumps)
    out.mkdir(parents=True, exist_ok=True)
    save_csv("episodes", all_episodes)
    save_csv("summary", summary)
    save_csv("paired", pd.DataFrame(paired))
    write_json(out / "calibration.json", calibration)
    write_json(out / "meta.json", config)
    print(summary[["method", "success_%", "calls_per_episode", "inference_s_per_episode"]]
          .round(2).to_string(index=False), flush=True)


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
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    source_dir = Path(__file__).parent
    source_hashes = {name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
                     for name in ("pilot.py", "loop.py", "lerobot_rollout.py", "render.py")}
    config = dict(suite=SUITE, policy=POLICY_ID, policy_revision=POLICY_REVISION,
                  task_ids=args.task_ids, calibration_states=args.calibration_states,
                  eval_states=args.eval_states, seed=args.seed, max_steps=args.max_steps or 280,
                  fixed_horizons=FIXED, max_horizon=MAX_HORIZON, gripper_deadband=GRIPPER_DEADBAND,
                  device=args.device, gpu=gpu, cuda=torch.version.cuda,
                  python=platform.python_version(), render=os.environ.get("MUJOCO_GL"),
                  versions={name: metadata.version(name) for name in
                            ("lerobot", "torch", "transformers", "mujoco", "robosuite", "gymnasium", "hf-libero")},
                  source_sha256=source_hashes)
    args.cache.mkdir(parents=True, exist_ok=True)
    with (args.cache / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Другой процесс уже пишет в {args.cache}.") from None

        manifest = args.cache / "meta.json"
        saved = args.out / "meta.json"
        for path in (manifest, saved):
            if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
                raise ValueError(f"Конфигурация отличается от {path}. Выберите новую папку для этого прогона.")
        write_json(manifest, config)
        rows, calibration = collect(args)
        write_report(args.out, rows, calibration, config)


if __name__ == "__main__":
    main()
