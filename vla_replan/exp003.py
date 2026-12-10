"""Эксперимент 003. «Часто и дёшево» против «редко»: ускоренный вызов SmolVLA на LIBERO-Object.

Ускоренный вариант: VLM и action expert в fp16, 3 шага денойзинга (как в Efficient VLA).
Обычный вариант: чекпойнт как есть (bfloat16, 10 шагов). Все методы проходят одни и те же
начальные состояния с одинаковым seed, порядок методов чередуется по состояниям.
Команда захвата пишется на каждом шаге для всех методов — для проверки детектора неудачи.

Пример:
    python -m vla_replan.exp003 --out results/003_fast_replanning
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

from .lerobot_rollout import LEROBOT_VERSION, POLICY_ID, POLICY_REVISION, SUITE, LiberoRollout
from .loop import run_episode
from .pilot import GRIPPER_DEADBAND, write_json
from .render import pick_render_env

# Метод -> (вариант политики, горизонт исполнения).
METHODS = {
    "base_10": ("base", 10),
    "base_5": ("base", 5),
    "fast_1": ("fast", 1),
    "fast_3": ("fast", 3),
    "fast_5": ("fast", 5),
    "fast_10": ("fast", 10),
}
REFERENCES = ("base_10", "base_5")
DETECTOR_WINDOW = 60  # переключений захвата за столько шагов после первого (признак из 002)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="папка компактных результатов")
    p.add_argument("--cache", type=Path, help="папка для возобновления (по умолчанию runs/<out>)")
    p.add_argument("--task-ids", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--eval-states", type=int, nargs="+", default=list(range(3, 13)),
                   help="начальные состояния (по умолчанию 3–12: не пересекаются с калибровкой 002)")
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--fast-precision", default="fp16", choices=["fp16", "fp32", "native"])
    p.add_argument("--fast-steps", type=int, default=3, help="шагов денойзинга у ускоренного варианта")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-steps", type=int, help="короткий прогон для проверки, от 10 шагов")
    a = p.parse_args(argv)
    for label, ids in (("--task-ids", a.task_ids), ("--eval-states", a.eval_states)):
        if min(ids) < 0 or len(set(ids)) != len(ids):
            p.error(f"{label}: нужны уникальные неотрицательные индексы")
    if max(a.task_ids) > 9:
        p.error("--task-ids: в LIBERO-Object задачи имеют индексы 0–9")
    if max(a.eval_states) > 49:
        p.error("--eval-states: в LIBERO-Object начальные состояния 0–49")
    if len(set(a.methods)) != len(a.methods):
        p.error("--methods: методы не должны повторяться")
    if not 1 <= a.fast_steps <= 10:
        p.error("--fast-steps: от 1 до 10")
    if a.max_steps is not None and not 10 <= a.max_steps <= 280:
        p.error("--max-steps: от 10 до 280")
    if a.cache is None:
        a.cache = Path("runs") / a.out.resolve().name
    if a.out.resolve() == a.cache.resolve():
        p.error("--out и --cache должны быть разными папками")
    return a


def variants(a: argparse.Namespace) -> dict[str, dict]:
    used = {METHODS[m][0] for m in a.methods}
    spec = {"base": {"precision": "native", "num_steps": None},
            "fast": {"precision": a.fast_precision, "num_steps": a.fast_steps}}
    return {name: spec[name] for name in ("base", "fast") if name in used}


def toggle_features(toggles: list[int], window: int = DETECTOR_WINDOW) -> dict:
    """Признаки дребезга захвата: первое переключение и темп после него."""
    if not toggles:
        return {"first_toggle": None, "toggles_total": 0, f"toggles_{window}_after_first": 0,
                "detector_step": None}
    first = toggles[0]
    after = [t for t in toggles if first < t <= first + window]
    return {"first_toggle": first, "toggles_total": len(toggles),
            f"toggles_{window}_after_first": len(after), "detector_step": first + window}


def mcnemar_exact_p(b: int, c: int) -> float:
    """Двусторонний точный тест Макнемара по числу несовпадающих пар b и c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def collect(a: argparse.Namespace) -> list[dict]:
    rows, runner = [], None
    specs = variants(a)
    try:
        for task_id in a.task_ids:
            for index, state_id in enumerate(a.eval_states):
                offset = (index + task_id) % len(a.methods)
                for method in a.methods[offset:] + a.methods[:offset]:
                    path = a.cache / f"t{task_id}_s{state_id}_{method}.json"
                    if path.exists():
                        rows.append(json.loads(path.read_text(encoding="utf-8")))
                        continue
                    if runner is None:
                        runner = LiberoRollout(device=a.device, task_ids=a.task_ids,
                                               max_steps=a.max_steps, variants=specs)
                    variant, horizon = METHODS[method]
                    seed = a.seed + state_id
                    runner.configure(task_id, state_id, seed, variant)
                    m = run_episode(runner, max_steps=runner.max_steps, horizon=horizon,
                                    initial_gripper=runner.initial_gripper, deadband=GRIPPER_DEADBAND)
                    row = dict(suite=SUITE, task_id=task_id, task=runner.task, state_id=state_id,
                               seed=seed, method=method, variant=variant, horizon=horizon,
                               **runner.variant_info[variant], **asdict(m))
                    write_json(path, row)
                    rows.append(row)
                    print(f"task={task_id} state={state_id} {method}: success={m.success}, "
                          f"steps={m.steps}, calls={m.vla_calls}, "
                          f"s/call={m.prediction_s / max(m.vla_calls, 1):.3f}, wall={m.wall_s:.1f}s",
                          flush=True)
    finally:
        if runner is not None:
            runner.close()
    return rows


def write_report(out: Path, rows: list[dict], config: dict, methods: list[str]) -> None:
    import pandas as pd

    def save_csv(name: str, frame) -> None:
        temp = out / f"{name}.tmp"
        frame.to_csv(temp, index=False)
        temp.replace(out / f"{name}.csv")

    eps = pd.DataFrame(rows)
    eps["inference_s"] = eps.prediction_s + eps.action_processing_s
    feats = pd.DataFrame([toggle_features(t) for t in eps.gripper_toggle_steps])
    eps = pd.concat([eps, feats], axis=1)

    summary = []
    for method in methods:
        g = eps[eps.method == method]
        if g.empty:
            continue
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        summary.append(dict(
            method=method, variant=g.variant.iloc[0], horizon=int(g.horizon.iloc[0]),
            precision=g.precision.iloc[0], num_steps=int(g.num_steps.iloc[0]),
            episodes=n, successes=k, success_pct=100 * k / n, ci95_lo=lo, ci95_hi=hi,
            steps_per_episode=g.steps.mean(), calls_per_episode=g.vla_calls.mean(),
            s_per_call=g.prediction_s.sum() / g.vla_calls.sum(),
            inference_s_per_episode=g.inference_s.mean(), env_s_per_episode=g.env_s.mean(),
            wall_s_per_episode=g.wall_s.mean(), toggles_per_episode=g.toggles_total.mean(),
        ))
    summary = pd.DataFrame(summary)

    paired = []
    cols = ["task_id", "state_id", "success", "vla_calls", "inference_s", "wall_s"]
    for ref in REFERENCES:
        if ref not in methods:
            continue
        r = eps.loc[eps.method == ref, cols]
        for method in methods:
            if method == ref:
                continue
            m = eps.loc[eps.method == method, cols]
            pairs = m.merge(r, on=["task_id", "state_id"], validate="one_to_one",
                            suffixes=("_method", "_ref"))
            if pairs.empty:
                continue
            b = int((pairs.success_method & ~pairs.success_ref).sum())
            c = int((~pairs.success_method & pairs.success_ref).sum())
            paired.append(dict(
                method=method, reference=ref, pairs=len(pairs), method_only=b, reference_only=c,
                success_diff_pp=100 * (b - c) / len(pairs), mcnemar_p=mcnemar_exact_p(b, c),
                calls_diff=(pairs.vla_calls_method - pairs.vla_calls_ref).mean(),
                inference_s_diff=(pairs.inference_s_method - pairs.inference_s_ref).mean(),
                wall_s_diff=(pairs.wall_s_method - pairs.wall_s_ref).mean(),
            ))

    for key in ("executed_horizons", "completed_horizons", "gripper_toggle_steps"):
        eps[key] = eps[key].map(json.dumps)
    out.mkdir(parents=True, exist_ok=True)
    save_csv("episodes", eps)
    save_csv("summary", summary)
    save_csv("paired", pd.DataFrame(paired))
    write_json(out / "meta.json", config)
    show = ["method", "success_pct", "calls_per_episode", "s_per_call", "inference_s_per_episode",
            "wall_s_per_episode"]
    print(summary[show].round(3).to_string(index=False), flush=True)
    if paired:
        print(pd.DataFrame(paired)[["method", "reference", "method_only", "reference_only",
                                    "mcnemar_p", "inference_s_diff"]].round(3).to_string(index=False))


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
        experiment="003", suite=SUITE, policy=POLICY_ID, policy_revision=POLICY_REVISION,
        task_ids=a.task_ids, eval_states=a.eval_states, methods={m: list(METHODS[m]) for m in a.methods},
        variants=variants(a), seed=a.seed, max_steps=a.max_steps or 280,
        gripper_deadband=GRIPPER_DEADBAND, detector_window=DETECTOR_WINDOW,
        device=a.device, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cuda=torch.version.cuda, python=platform.python_version(), render=os.environ.get("MUJOCO_GL"),
        versions={n: metadata.version(n) for n in
                  ("lerobot", "torch", "transformers", "mujoco", "robosuite", "gymnasium", "hf-libero")},
        source_sha256={n: hashlib.sha256((src / n).read_bytes()).hexdigest()
                       for n in ("exp003.py", "pilot.py", "loop.py", "lerobot_rollout.py", "render.py")},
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
        write_report(a.out, rows, config, a.methods)


if __name__ == "__main__":
    main()
