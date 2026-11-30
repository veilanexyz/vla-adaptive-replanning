"""Прогон `lerobot-eval` для нескольких значений n_action_steps.

Пример:
    python -m vla_replan.sweep --out runs/001 --suite libero_object --n 50 25 10 5 --episodes 5

Структура результата (возобновляемая — готовые конфиги пропускаются):
    <out>/<suite>[_t<ids>]_n<n>/
        lerobot_out/eval_info.json   # метрики LeRobot
        lerobot_out/videos/...       # видео эпизодов (по ним считаются длины эпизодов)
        eval.log                     # полный лог
        wall_time.json               # время прогона
        meta.json                    # GPU, бэкенд рендеринга, версия lerobot, команда
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from importlib import metadata
from pathlib import Path

from .render import pick_render_env


def run_name(suite: str, n: int, task_ids: list[int] | None) -> str:
    tag = "" if not task_ids else "_t" + "-".join(map(str, task_ids))
    return f"{suite}{tag}_n{n}"


def find_eval_info(d: Path) -> Path | None:
    hits = sorted(d.rglob("eval_info.json")) if d.exists() else []
    return hits[0] if hits else None


def gpu_name() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return out or "none"
    except Exception:
        return "none"


def build_cmd(a: argparse.Namespace, n: int, out_dir: Path) -> list[str]:
    cmd = [
        "lerobot-eval",
        f"--policy.path={a.policy}",
        f"--policy.n_action_steps={n}",
        f"--policy.device={a.device}",
        "--env.type=libero",
        f"--env.task={a.suite}",
        f"--eval.n_episodes={a.episodes}",
        f"--eval.batch_size={a.batch_size}",
        f"--seed={a.seed}",
        "--env.max_parallel_tasks=1",
        f"--output_dir={out_dir}",
    ]
    if a.task_ids:
        cmd.append(f"--env.task_ids=[{','.join(map(str, a.task_ids))}]")
    if a.compile:
        cmd.append("--policy.compile_model=true")
    return cmd + list(a.extra)


def run_one(a: argparse.Namespace, n: int, render_env: dict[str, str]) -> Path:
    run_dir = Path(a.out) / run_name(a.suite, n, a.task_ids)
    done = find_eval_info(run_dir)
    if done:
        print(f"[n={n}] уже посчитано: {done}")
        return run_dir
    if run_dir.exists():  # недосчитанный прогон (оборвалась сессия)
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    cmd = build_cmd(a, n, run_dir / "lerobot_out")
    try:
        lerobot_version = metadata.version("lerobot")
    except metadata.PackageNotFoundError:
        lerobot_version = "unknown"
    meta = {
        "suite": a.suite, "n_action_steps": n, "episodes_per_task": a.episodes,
        "task_ids": a.task_ids, "policy": a.policy, "seed": a.seed, "compile": a.compile,
        "device": a.device, "gpu": gpu_name(), "render_env": render_env,
        "lerobot_version": lerobot_version, "cmd": cmd,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(f"[n={n}] запуск: {' '.join(cmd)}")

    env = dict(os.environ, **render_env, TOKENIZERS_PARALLELISM="false")
    t0 = time.time()
    with open(run_dir / "eval.log", "w") as log:
        # input: LIBERO при первом запуске может спросить про кастомный путь к датасетам
        proc = subprocess.run(cmd, input="N\n" * 5, text=True, stdout=log,
                              stderr=subprocess.STDOUT, env=env)
    wall = time.time() - t0
    (run_dir / "wall_time.json").write_text(json.dumps({"wall_s": wall, "returncode": proc.returncode}))
    if proc.returncode != 0:
        tail = "".join(open(run_dir / "eval.log", errors="replace").readlines()[-40:])
        raise RuntimeError(f"lerobot-eval упал для n={n} (код {proc.returncode}). Хвост лога:\n{tail}")
    print(f"[n={n}] готово за {wall / 60:.1f} мин")
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="папка для прогонов")
    p.add_argument("--policy", default="HuggingFaceVLA/smolvla_libero")
    p.add_argument("--suite", default="libero_object",
                   help="libero_spatial | libero_object | libero_goal | libero_10")
    p.add_argument("--n", type=int, nargs="+", default=[50, 25, 10, 5], help="значения n_action_steps")
    p.add_argument("--episodes", type=int, default=5, help="эпизодов на задачу")
    p.add_argument("--task-ids", type=int, nargs="*", default=None, help="подмножество задач, напр. 0 1")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--compile", action="store_true", help="--policy.compile_model=true")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                   help="любые доп. флаги lerobot-eval (ставить последним)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    render_env = pick_render_env()
    for n in a.n:
        run_one(a, n, render_env)


if __name__ == "__main__":
    main()
