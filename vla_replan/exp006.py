"""Эксперимент 006. Монитор неудачи из двух замороженных признаков на новых состояниях.

Политика fast_10 (fp16, 3 шага денойзинга, горизонт 10), без реакций. Признаки заморожены:
- дребезг захвата: sustained(G=30, D=80) — из 003b, записывается онлайн, как в 004–005;
- зависание: схват за 20 шагов смещается < 1 см, и так ≥ 40 шагов подряд — найдено разведочно в 005.
  Правило причинное, считается по записанной траектории (положение схвата после каждого шага).
Монитор «хотя бы один признак» — тревога на первом из двух шагов тревоги.

Наборы и новые состояния: libero_spatial 5–9, libero_goal 3–5, libero_10 3–5, libero_object 43–45
(контроль: набор, на котором подбирался дребезг; проверяем, что зависание не добавляет ложных тревог).

    python -m vla_replan.exp006 --out results/006_two_signal_monitor
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
import statistics
from importlib import metadata
from pathlib import Path

from . import exp005
from .detector import STALL, stall_run
from .exp003 import wilson
from .lerobot_rollout import LEROBOT_VERSION, POLICY_ID, POLICY_REVISION
from .pilot import GRIPPER_DEADBAND, write_json
from .render import pick_render_env

DEFAULT_PLAN = ("libero_spatial:0-9:5-9,libero_goal:0-9:3-5,libero_10:0-9:3-5,"
                "libero_object:0-9:43-45")
GAP, DURATION = 30, 80
# Заранее заданный критерий (docs/plan.md): по каждому набору с ≥ MIN_FAILS неудачами монитор
# «хотя бы один признак» ловит ≥ MIN_TPR неудач при ложных тревогах ≤ MAX_FPR успехов.
MIN_FAILS = 5
MIN_TPR = 0.6
MAX_FPR = 0.10
SIGNALS = ("chatter", "stall", "either")


def alarms(row: dict) -> dict[str, int | None]:
    chatter = row["alarm_steps"][0] if row["alarm_steps"] else None
    _, stall = stall_run(row["eef_xyz"], STALL["window"], STALL["eps"], STALL["min_run"])
    both = [a for a in (chatter, stall) if a is not None]
    return {"chatter": chatter, "stall": stall, "either": min(both) if both else None}


def signal_stats(eps: list[dict], signal: str) -> dict:
    fails = [e for e in eps if not e["success"]]
    succ = [e for e in eps if e["success"]]
    caught = [e for e in fails if e["alarm"][signal] is not None]
    false_alarms = [e for e in succ if e["alarm"][signal] is not None]
    return dict(
        signal=signal, episodes=len(eps), fails=len(fails), successes=len(succ),
        caught=len(caught), false_alarms=len(false_alarms),
        tpr=len(caught) / len(fails) if fails else None,
        fpr=len(false_alarms) / len(succ) if succ else None,
        median_alarm_on_fail=(float(statistics.median(e["alarm"][signal] for e in caught))
                              if caught else None),
        median_alarm_on_fail_frac=(statistics.median(e["alarm"][signal] / e["max_steps"] for e in caught)
                                   if caught else None),
        steps_saved=sum(e["steps"] - e["alarm"][signal] for e in caught),
        steps_total=sum(e["steps"] for e in eps),
    )


def verdict(st: dict) -> dict:
    if st["fails"] < MIN_FAILS:
        return dict(passes=None, reason=f"меньше {MIN_FAILS} неудач — вывод не делается")
    return dict(passes=bool(st["tpr"] >= MIN_TPR and st["fpr"] is not None and st["fpr"] <= MAX_FPR),
                tpr=st["tpr"], fpr=st["fpr"])


def write_report(out: Path, rows: list[dict], config: dict) -> dict:
    import pandas as pd

    eps = []
    for r in rows:
        longest, _ = stall_run(r["eef_xyz"], STALL["window"], STALL["eps"], STALL["min_run"])
        eps.append(dict(r, alarm=alarms(r), stall_longest=longest))
    suites = list(dict.fromkeys(e["suite"] for e in eps))

    summary, report = [], {}
    for scope in suites + ["all"]:
        group = eps if scope == "all" else [e for e in eps if e["suite"] == scope]
        k, n = sum(e["success"] for e in group), len(group)
        lo, hi = wilson(k, n)
        stats = {s: signal_stats(group, s) for s in SIGNALS}
        for s in SIGNALS:
            summary.append(dict(scope=scope, success_pct=100 * k / n, ci95_lo=lo, ci95_hi=hi, **stats[s]))
        if scope != "all":
            report[scope] = dict(stats=stats, verdict=verdict(stats["either"]),
                                 stall_longest_on_success_max=max(
                                     (e["stall_longest"] for e in group if e["success"]), default=None))
    full = dict(criterion=dict(min_fails=MIN_FAILS, min_tpr=MIN_TPR, max_fpr=MAX_FPR, monitor="either",
                               chatter={"rule": "sustained", "G": GAP, "D": DURATION}, stall=STALL),
                suites=report)

    compact = pd.DataFrame([dict(
        suite=e["suite"], task_id=e["task_id"], state_id=e["state_id"], success=int(e["success"]),
        steps=e["steps"], max_steps=e["max_steps"], vla_calls=e["vla_calls"],
        prediction_s=round(e["prediction_s"], 3), wall_s=round(e["wall_s"], 2),
        n_toggles=len(e["gripper_toggle_steps"]), chatter_alarm=e["alarm"]["chatter"],
        stall_longest=e["stall_longest"], stall_alarm=e["alarm"]["stall"],
        either_alarm=e["alarm"]["either"]) for e in eps])
    out.mkdir(parents=True, exist_ok=True)
    compact.to_csv(out / "episodes_compact.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    toggles = {f"{e['suite']}_t{e['task_id']}_s{e['state_id']}": e["gripper_toggle_steps"] for e in eps}
    (out / "gripper_toggles.json").write_text(
        "{\n" + ",\n".join(f'"{k}": {json.dumps(v)}' for k, v in toggles.items()) + "\n}\n", encoding="utf-8")
    traces = {f"{e['suite']}_t{e['task_id']}_s{e['state_id']}": dict(
        success=e["success"], action_norms=e["action_norms"], eef_xyz=e["eef_xyz"]) for e in eps}
    (out / "traces.json").write_text(json.dumps(traces, separators=(",", ":")), encoding="utf-8")
    write_json(out / "verdict.json", full)
    write_json(out / "meta.json", config)
    view = pd.DataFrame(summary)
    print(view[["scope", "signal", "fails", "caught", "successes", "false_alarms",
                "median_alarm_on_fail"]].to_string(index=False))
    print(json.dumps({s: r["verdict"] for s, r in report.items()}, ensure_ascii=False, indent=1))
    return full


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--plan", default=DEFAULT_PLAN)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-steps", type=int)
    raw = p.parse_args(argv)
    args = ["--out", str(raw.out), "--plan", raw.plan, "--gap", str(GAP), "--duration", str(DURATION),
            "--seed", str(raw.seed), "--device", raw.device]
    if raw.cache:
        args += ["--cache", str(raw.cache)]
    if raw.max_steps:
        args += ["--max-steps", str(raw.max_steps)]
    a = exp005.parse_args(args)          # тот же формат плана и проверки аргументов, что в 005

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
        experiment="006", policy=POLICY_ID, policy_revision=POLICY_REVISION,
        plan={s: {str(t): v for t, v in tasks.items()} for s, tasks in a.plan_map.items()},
        horizon=exp005.HORIZON, variant=exp005.FAST,
        chatter={"rule": "sustained", "G": GAP, "D": DURATION}, stall=STALL,
        seed=a.seed, max_steps=a.max_steps, gripper_deadband=GRIPPER_DEADBAND,
        device=a.device, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cuda=torch.version.cuda, python=platform.python_version(), render=os.environ.get("MUJOCO_GL"),
        versions={n: metadata.version(n) for n in
                  ("lerobot", "torch", "transformers", "mujoco", "robosuite", "gymnasium", "hf-libero")},
        source_sha256={n: hashlib.sha256((src / n).read_bytes()).hexdigest()
                       for n in ("exp006.py", "exp005.py", "detector.py", "loop.py", "lerobot_rollout.py",
                                 "render.py")},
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
        rows = exp005.collect(a)
        write_report(a.out, rows, config)


if __name__ == "__main__":
    main()
