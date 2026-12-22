"""Эксперимент 008. Неуверенность самой модели как сигнал неудачи.

Политика fast_10 (fp16, 3 шага денойзинга, горизонт 10), без реакций. На каждом вызове модель
сэмплирует k = 4 чанка пакетом (у каждой копии свой шум), исполняется первый — то есть политика та же,
что в 005–007. Сигналы:
- монитор 006 (дребезг sustained(30, 80) + зависание STALL), заморожен;
- расхождение соседних чанков из 007, порог 1.435 заморожен (две оценки подряд ≥ порога);
- новый: разброс k сэмплов одного вызова (RMS отклонения поступательных команд от среднего по сэмплам
  на первых 10 шагах); порог подбирается на состояниях 15–16, проверяется на 17–19.
Плюс замер стоимости: время вызова при 1 и при k сэмплах (гипотеза H4: k сэмплов заметно дешевле k вызовов).

    python -m vla_replan.exp008 --out results/008_sample_spread
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
from importlib import metadata
from pathlib import Path

from . import exp005, exp006, exp007
from .detector import STALL
from .lerobot_rollout import LEROBOT_VERSION, POLICY_ID, POLICY_REVISION
from .pilot import GRIPPER_DEADBAND, write_json
from .render import pick_render_env

SUITES = ("libero_spatial", "libero_goal", "libero_10")
DEFAULT_PLAN = ",".join(f"{suite}:0-9:15-19" for suite in SUITES)
SAMPLES = 4
DRIFT_THRESHOLD = 1.435004472732544          # заморожен по 007 (drift_report.json)
CALIBRATION_STATES = (15, 16)
MAX_FPR = 0.10
# Заранее заданные критерии (docs/plan.md):
# A. расхождение подтверждается, если на всех 150 эпизодах «монитор + расхождение» ловит больше неудач,
#    чем монитор, а доля ложных тревог «монитор + расхождение» ≤ MAX_FPR в каждом наборе;
# B. разброс сэмплов полезен, если на отложенных состояниях «монитор + расхождение + разброс» поднимает
#    охват над «монитор + расхождение» хотя бы на MIN_GAIN_PP п.п. при общей доле ложных тревог ≤ MAX_FPR;
# C. сэмплы дёшевы (H4), если вызов с k сэмплами дороже одиночного меньше чем в k / 2 раза.
MIN_GAIN_PP = 10.0


def sustained(scores: list) -> list[tuple[int, float]]:
    """Две оценки на соседних вызовах (шаг 10): минимум из двух — как в 007."""
    return exp007.sustained_drift([tuple(s) for s in scores])


def first_crossing(scores: list[tuple[int, float]], threshold: float | None, end: int) -> int | None:
    if threshold is None:
        return None
    for step, score in scores:
        if step < end and score >= threshold:
            return step
    return None


def episode_signals(row: dict) -> dict:
    alarms = exp006.alarms(row)
    end = row["steps"]
    monitor = alarms["either"] if alarms["either"] is not None and alarms["either"] < end else None
    drift = sustained(row.get("chunk_drift", []))
    spread = sustained(row.get("chunk_spread", []))
    return dict(suite=row["suite"], task_id=row["task_id"], state_id=row["state_id"],
                success=bool(row["success"]), steps=end, max_steps=row["max_steps"],
                monitor=monitor, drift=first_crossing(drift, DRIFT_THRESHOLD, end),
                spread_scores=[(s, v) for s, v in spread if s < end],
                drift_peak=max((v for s, v in drift if s < end), default=None),
                spread_peak=max((v for s, v in spread if s < end), default=None))


def caught(e: dict, signals: tuple[str, ...], spread_threshold: float | None) -> bool:
    for name in signals:
        if name == "spread":
            if first_crossing(e["spread_scores"], spread_threshold, e["steps"]) is not None:
                return True
        elif e[name] is not None:
            return True
    return False


def stats(eps: list[dict], signals: tuple[str, ...], spread_threshold: float | None = None) -> dict:
    fails = [e for e in eps if not e["success"]]
    succ = [e for e in eps if e["success"]]
    c = sum(caught(e, signals, spread_threshold) for e in fails)
    fa = sum(caught(e, signals, spread_threshold) for e in succ)
    return dict(signals="+".join(signals), fails=len(fails), successes=len(succ), caught=c, false_alarms=fa,
                tpr=c / len(fails) if fails else None, fpr=fa / len(succ) if succ else None)


def select_spread_threshold(eps: list[dict]) -> float | None:
    """Порог разброса: максимум неудач, пойманных сверх «монитор + расхождение», при общей FPR ≤ MAX_FPR;
    при равенстве — меньше ложных тревог, затем более высокий порог."""
    base = ("monitor", "drift")
    peaks = sorted({e["spread_peak"] for e in eps if e["spread_peak"] is not None})
    best = None
    ref = stats(eps, base)
    for threshold in peaks:
        s = stats(eps, base + ("spread",), threshold)
        if s["fpr"] is None or s["fpr"] > MAX_FPR:
            continue
        gain = s["caught"] - ref["caught"]
        if gain <= 0:
            continue
        key = (gain, -s["false_alarms"], threshold)
        if best is None or key > best:
            best = key
    return best[2] if best else None


def auc(pos: list, neg: list) -> float | None:
    pos = [p for p in pos if p is not None]
    neg = [n for n in neg if n is not None]
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def report(rows: list[dict], timing: dict) -> dict:
    eps = [episode_signals(r) for r in rows]
    calib = [e for e in eps if e["state_id"] in CALIBRATION_STATES]
    held = [e for e in eps if e["state_id"] not in CALIBRATION_STATES]
    threshold = select_spread_threshold(calib)
    suites = list(dict.fromkeys(e["suite"] for e in eps))

    def scoped(group: list[dict]) -> dict:
        return {name: stats(group, sig, threshold) for name, sig in (
            ("monitor", ("monitor",)), ("drift", ("drift",)), ("spread", ("spread",)),
            ("monitor+drift", ("monitor", "drift")), ("monitor+drift+spread", ("monitor", "drift", "spread")))}

    all_eps = {s: scoped([e for e in eps if e["suite"] == s]) for s in suites} | {"all": scoped(eps)}
    held_eps = {s: scoped([e for e in held if e["suite"] == s]) for s in suites} | {"all": scoped(held)}
    aucs = {s: dict(drift=auc([e["drift_peak"] for e in eps if e["suite"] == s and not e["success"]],
                              [e["drift_peak"] for e in eps if e["suite"] == s and e["success"]]),
                    spread=auc([e["spread_peak"] for e in eps if e["suite"] == s and not e["success"]],
                               [e["spread_peak"] for e in eps if e["suite"] == s and e["success"]]))
            for s in suites}

    a_more = all_eps["all"]["monitor+drift"]["caught"] > all_eps["all"]["monitor"]["caught"]
    a_fpr = all((all_eps[s]["monitor+drift"]["fpr"] or 0) <= MAX_FPR for s in suites)
    hb, hc = held_eps["all"]["monitor+drift"], held_eps["all"]["monitor+drift+spread"]
    gain_pp = 100 * (hc["caught"] - hb["caught"]) / hc["fails"] if hc["fails"] else None
    b_ok = (threshold is not None and gain_pp is not None and gain_pp >= MIN_GAIN_PP
            and hc["fpr"] is not None and hc["fpr"] <= MAX_FPR)
    ratios = [t[str(SAMPLES)] / t["1"] for t in timing.values() if "1" in t and str(SAMPLES) in t]
    ratio = sum(ratios) / len(ratios) if ratios else None
    return dict(
        criteria=dict(drift_threshold=DRIFT_THRESHOLD, max_fpr=MAX_FPR, min_gain_pp=MIN_GAIN_PP,
                      samples=SAMPLES, calibration_states=list(CALIBRATION_STATES)),
        spread_threshold=threshold,
        verdict=dict(
            A_drift_confirmed=dict(passes=bool(a_more and a_fpr), more_caught=a_more, fpr_ok_every_suite=a_fpr),
            B_spread_useful=dict(passes=bool(b_ok), gain_pp=gain_pp, held_out_fpr=hc["fpr"]),
            C_samples_cheap=dict(passes=ratio is not None and ratio < SAMPLES / 2, cost_ratio=ratio)),
        all_episodes=all_eps, held_out=held_eps, auc=aucs, timing=timing,
        calibration=dict(**{k: v for k, v in stats(calib, ("monitor", "drift", "spread"), threshold).items()}),
    ), eps


def write_report(out: Path, rows: list[dict], config: dict, timing: dict) -> dict:
    import pandas as pd

    full, eps = report(rows, timing)
    out.mkdir(parents=True, exist_ok=True)
    thr = full["spread_threshold"]
    compact = pd.DataFrame([dict(
        suite=e["suite"], task_id=e["task_id"], state_id=e["state_id"], success=int(e["success"]),
        steps=e["steps"], max_steps=e["max_steps"], monitor_alarm=e["monitor"], drift_alarm=e["drift"],
        spread_alarm=first_crossing(e["spread_scores"], thr, e["steps"]),
        drift_peak=e["drift_peak"], spread_peak=e["spread_peak"]) for e in eps])
    compact.to_csv(out / "episodes_compact.csv", index=False)
    series = []
    for r in rows:
        key = dict(suite=r["suite"], task_id=r["task_id"], state_id=r["state_id"], success=int(r["success"]))
        drift = dict(r.get("chunk_drift", []))
        for step, value in r.get("chunk_spread", []):
            series.append(dict(**key, step=step, spread=round(value, 5),
                               drift=round(drift[step], 5) if step in drift else None))
    pd.DataFrame(series).to_csv(out / "chunk_scores.csv", index=False)
    toggles = {f"{r['suite']}_t{r['task_id']}_s{r['state_id']}": r["gripper_toggle_steps"] for r in rows}
    (out / "gripper_toggles.json").write_text(
        "{\n" + ",\n".join(f'"{k}": {json.dumps(v)}' for k, v in toggles.items()) + "\n}\n", encoding="utf-8")
    cost = []
    for r in rows:
        cost.append(dict(suite=r["suite"], task_id=r["task_id"], state_id=r["state_id"],
                         vla_calls=r["vla_calls"], prediction_s=round(r["prediction_s"], 3),
                         wall_s=round(r["wall_s"], 2)))
    pd.DataFrame(cost).to_csv(out / "cost.csv", index=False)
    write_json(out / "verdict.json", full)
    write_json(out / "meta.json", config)
    for scope in ("all",):
        for name, s in full["held_out"][scope].items():
            print(f"held-out {scope:5s} {name:22s} {s['caught']}/{s['fails']} неудач, "
                  f"{s['false_alarms']}/{s['successes']} ложных")
    print(json.dumps(full["verdict"], ensure_ascii=False, indent=1))
    print(json.dumps({"spread_threshold": thr, "auc": full["auc"], "timing": timing}, ensure_ascii=False))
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
    args = ["--out", str(raw.out), "--plan", raw.plan, "--gap", str(exp006.GAP),
            "--duration", str(exp006.DURATION), "--seed", str(raw.seed), "--device", raw.device]
    if raw.cache:
        args += ["--cache", str(raw.cache)]
    if raw.max_steps:
        args += ["--max-steps", str(raw.max_steps)]
    a = exp005.parse_args(args)
    if any(s < 15 for tasks in a.plan_map.values() for states in tasks.values() for s in states):
        p.error("Для 008 используйте начальные состояния от 15 (0–14 заняты в 005–007)")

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
        experiment="008", policy=POLICY_ID, policy_revision=POLICY_REVISION,
        plan={s: {str(t): v for t, v in tasks.items()} for s, tasks in a.plan_map.items()},
        horizon=exp005.HORIZON, variant=exp005.FAST, samples=SAMPLES,
        chatter={"rule": "sustained", "G": exp006.GAP, "D": exp006.DURATION}, stall=STALL,
        drift_threshold=DRIFT_THRESHOLD, calibration_states=list(CALIBRATION_STATES), max_fpr=MAX_FPR,
        seed=a.seed, max_steps=a.max_steps, gripper_deadband=GRIPPER_DEADBAND,
        device=a.device, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cuda=torch.version.cuda, python=platform.python_version(), render=os.environ.get("MUJOCO_GL"),
        versions={n: metadata.version(n) for n in
                  ("lerobot", "torch", "transformers", "mujoco", "robosuite", "gymnasium", "hf-libero")},
        source_sha256={n: hashlib.sha256((src / n).read_bytes()).hexdigest()
                       for n in ("exp008.py", "exp007.py", "exp006.py", "exp005.py", "detector.py", "loop.py",
                                 "lerobot_rollout.py", "render.py")},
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
        rows = exp005.collect(a, profile=True, samples=SAMPLES)
        timing = {path.stem.removeprefix("timing_"): json.loads(path.read_text(encoding="utf-8"))
                  for path in sorted(a.cache.glob("timing_*.json"))}
        write_report(a.out, rows, config, timing)


if __name__ == "__main__":
    main()
