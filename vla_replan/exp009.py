"""Эксперимент 009. Длинный откат по бесплатному сигналу неудачи.

Политика fast_10 (fp16, 3 шага денойзинга, горизонт 10) на Long и Object, лимит шагов почти удвоен.
Три варианта на одних начальных состояниях и seed:
- none  — без вмешательства;
- alarm — откат на 100 шагов по пройденному пути на тревоге замороженных сигналов;
- timer — такой же откат по тайм-ауту из 007b, без сигналов.

Кадры камер рисуются только для вызовов модели (lazy_cameras.py): на Kaggle это в разы быстрее.

До первого отката варианты совпадают. Поэтому если в none тревоги не было, alarm отдельно не запускается
(результат тот же), а timer не запускается, если none закончился до тайм-аута.

    python -m vla_replan.exp009 --prepare                                    # скачать модель и сцены
    python -m vla_replan.exp009 --out results/009_backtrack --shard 0/2      # на первой видеокарте
    python -m vla_replan.exp009 --out results/009_backtrack --shard 1/2      # на второй
    python -m vla_replan.exp009 --out results/009_backtrack --report         # отчёт по кэшу
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import os
import platform
import random
import time
from contextlib import contextmanager
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import numpy as np

from . import backtrack, exp005, exp006, exp007
from .backtrack import POSITION_SCALE, ROTATION_SCALE, Forced, Monitor, Timer, run_trial
from .detector import STALL, alarm_step, stall_run
from .exp003 import mcnemar_exact_p, wilson
from .lerobot_rollout import LEROBOT_VERSION, POLICY_ID, POLICY_REVISION, LiberoRollout
from .pilot import GRIPPER_DEADBAND, write_json
from .render import pick_render_env

# limit    — лимит шагов. Backtrack удваивает лимит (1040 и 560), но среда LIBERO сама заканчивает эпизод
#            на 1000 шагах, из них 10 уходят на сброс, поэтому на Long берём 980;
# standard — штатный лимит набора: успех при нём считается по тем же эпизодам;
# timeout  — 95-й перцентиль длины успехов 005–007 на Long, самый длинный успех 003 на Object (007b);
# signals  — на Object порог расхождения чанков не проверялся, поэтому там он только записывается.
SUITES = {
    "libero_object": dict(limit=560, standard=280, timeout=252, signals=("chatter", "stall")),
    "libero_10": dict(limit=980, standard=520, timeout=372, signals=("chatter", "stall", "drift")),
}
DEFAULT_PLAN = "libero_object:0-9:46-49,libero_10:0-9:20-39"
MAIN_SUITE = "libero_10"
METHODS = ("none", "alarm", "timer")
DRIFT_THRESHOLD = 1.435004472732544          # заморожен по 007, подтверждён критерием D в 008
FIRST_FREE_STATE = {"libero_object": 46, "libero_10": 20}
# Заранее заданные критерии (docs/plan.md).
MIN_NET_PP = 5.0
ALPHA = 0.05
MAX_BROKEN = 0.05
RETURN_ERROR_M = 0.02
MIN_RETURNED = 0.90
# Короткая проверка: тревога на заданном шаге, чтобы увидеть отвод в каждом эпизоде.
SMOKE = dict(limit=240, alarm=110, timeout=130)
SMOKE_PLAN = "libero_object:0-0:46-47,libero_10:0-0:20-21"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("results/009_backtrack"))
    p.add_argument("--cache", type=Path, help="папка для возобновления (по умолчанию runs/<out>)")
    p.add_argument("--plan", help="набор:задачи:состояния через запятую")
    p.add_argument("--tasks", help="только эти задачи плана, например 3,8,9")
    p.add_argument("--shard", default="0/1", help="i/n: доля эпизодов этого процесса")
    p.add_argument("--hours", type=float, default=10.5, help="не начинать новый эпизод после стольких часов")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", action="store_true", help="короткий прогон с принудительной тревогой")
    p.add_argument("--prepare", action="store_true", help="скачать модель и сцены, проверить контроллер")
    p.add_argument("--report", action="store_true", help="только отчёт по готовому кэшу")
    a = p.parse_args(argv)
    try:
        a.plan_map = exp005.parse_plan(a.plan or (SMOKE_PLAN if a.smoke else DEFAULT_PLAN))
    except ValueError as e:
        p.error(f"--plan: {e}")
    for suite, tasks in a.plan_map.items():
        if suite not in SUITES:
            p.error(f"--plan: в 009 только наборы {', '.join(SUITES)}")
        if any(s < FIRST_FREE_STATE[suite] for states in tasks.values() for s in states):
            p.error(f"--plan: состояния {suite} до {FIRST_FREE_STATE[suite]} уже использованы")
    if a.tasks:
        chosen = {int(t) for t in a.tasks.split(",")}
        a.plan_map = {s: {t: v for t, v in tasks.items() if t in chosen} for s, tasks in a.plan_map.items()}
        if not all(a.plan_map.values()):
            p.error("--tasks: в плане нет таких задач")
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


def settings(suite: str, smoke: bool) -> dict:
    s = dict(SUITES[suite])
    if smoke:
        s.update(limit=SMOKE["limit"], timeout=SMOKE["timeout"])
    return s


def make_trigger(method: str, conf: dict, smoke: bool):
    if method == "timer":
        return Timer(conf["timeout"])
    if smoke:
        return Forced(SMOKE["alarm"])
    return Monitor(conf["signals"], gap=exp006.GAP, duration=exp006.DURATION,
                   drift_threshold=DRIFT_THRESHOLD, horizon=exp005.HORIZON)


def needed(none: dict, timeout: int) -> tuple[str, ...]:
    """Варианты, которые могут отличаться от none и требуют отдельного прогона."""
    return (("alarm",) if none["alarms"] else ()) + (("timer",) if none["steps"] > timeout else ())


def cache_path(cache: Path, suite: str, task_id: int, state_id: int, method: str) -> Path:
    return cache / f"{suite}_t{task_id}_s{state_id}_{method}.json"


def episodes(a: argparse.Namespace, suite: str) -> list[tuple[int, int]]:
    """Сначала все задачи одного состояния: если время кончится, выборка останется ровной по задачам."""
    tasks = a.plan_map[suite]
    pairs = sorted(((s, t) for t, states in tasks.items() for s in states))
    return [(t, s) for s, t in pairs if (t + s) % a.shard_count == a.shard_index]


def check_scale(runner) -> None:
    scale = runner.action_scale()
    expected = [POSITION_SCALE] * 3 + [ROTATION_SCALE] * 3
    if any(abs(x - y) > 1e-9 for x, y in zip(scale, expected)) or len(scale) != len(expected):
        raise RuntimeError(f"Масштаб команд контроллера {scale}, а отвод рассчитан на {expected}.")


def check_cameras(runner, chunks: int = 6) -> tuple[float, float]:
    """Кадры по требованию обязаны совпасть с обычными, траектория тоже. Возвращает секунды на шаг среды."""
    runs = []
    for lazy in (False, True):
        runner.lazy_cameras = lazy
        observation = runner.reset()
        frames, seconds = [], 0.0
        for _ in range(chunks):
            chunk = runner.predict_chunk(observation)
            for index in range(exp005.HORIZON):
                action = runner.action_for_env(chunk, index)
                start = time.perf_counter()
                observation, done, _ = runner.step(action)
                seconds += time.perf_counter() - start
                if done:
                    raise RuntimeError("Эпизод закончился во время проверки камер.")
            start = time.perf_counter()
            pixels = runner.with_images(observation)["pixels"]
            seconds += time.perf_counter() - start
            frames.append({name: image.copy() for name, image in pixels.items()})
        runs.append((frames, runner.eef_pose(observation), seconds / (chunks * exp005.HORIZON)))
    (usual, pose, slow), (lazy_frames, lazy_pose, fast) = runs
    same = all(np.array_equal(a[name], b[name]) and a[name].any() for a, b in zip(usual, lazy_frames) for name in a)
    if not same or not all(np.array_equal(a, b) for a, b in zip(pose, lazy_pose)):
        raise RuntimeError("Кадры по требованию отличаются от обычных: прогон остановлен.")
    return slow, fast


def check_scene(runner) -> dict:
    """Два сброса одного состояния обязаны дать одну и ту же сцену."""
    runner.reset()
    first = runner.fixtures()
    runner.reset()
    if runner.fixtures() != first:
        raise RuntimeError(f"Сцена меняется от сброса к сбросу: {first} и {runner.fixtures()}.")
    return first


def make_runner(a: argparse.Namespace, suite: str, task_ids: list[int]):
    return LiberoRollout(device=a.device, task_ids=task_ids, max_steps=settings(suite, a.smoke)["limit"],
                         variants={"fast": exp005.FAST}, suite=suite, lazy_cameras=True)


def release(runner) -> None:
    runner.close()
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def collect(a: argparse.Namespace, started: float) -> bool:
    """Докачивает кэш своей доли. Возвращает False, если остановился по времени."""
    for suite in a.plan_map:
        conf = settings(suite, a.smoke)
        runner = None
        try:
            for task_id, state_id in episodes(a, suite):
                if time.monotonic() - started > a.hours * 3600:
                    print(f"Время вышло ({a.hours} ч): остальные эпизоды пропущены.", flush=True)
                    return False
                none = None
                queue = ["none"]
                while queue:
                    method = queue.pop(0)
                    path = cache_path(a.cache, suite, task_id, state_id, method)
                    if path.exists():
                        row = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        if runner is None:
                            runner = make_runner(a, suite, sorted(a.plan_map[suite]))
                            runner.configure(task_id, state_id, a.seed + state_id, "fast")
                            check_scale(runner)
                        seed = a.seed + state_id
                        runner.configure(task_id, state_id, seed, "fast")
                        trial = run_trial(runner, max_steps=conf["limit"], horizon=exp005.HORIZON,
                                          trigger=make_trigger(method, conf, a.smoke), react=method != "none",
                                          initial_gripper=runner.initial_gripper, deadband=GRIPPER_DEADBAND)
                        row = dict(suite=suite, task_id=task_id, task=runner.task, state_id=state_id, seed=seed,
                                   method=method, limit=conf["limit"], **runner.variant_info["fast"],
                                   fixtures=runner.fixtures(), **asdict(trial))
                        if none is not None and row["fixtures"] != none["fixtures"]:
                            raise RuntimeError(f"{suite} {task_id}/{state_id}: сцена {method} отличается от none.")
                        write_json(path, row)
                        back = "; ".join(f"{r['signal']}@{r['step']} {100 * r['start_m']:.0f}→"
                                         f"{100 * r['error_m']:.1f} см за {r['steps']}" for r in row["retreats"])
                        print(f"{suite} task={task_id} state={state_id} {method}: success={row['success']}, "
                              f"steps={row['steps']}/{conf['limit']}, alarm={row['alarms'][:1]}, "
                              f"откаты: {back or 'нет'}, wall={row['wall_s']:.0f}s", flush=True)
                    if method == "none":
                        none = row
                        queue.extend(needed(none, conf["timeout"]))
        finally:
            if runner is not None:
                release(runner)
    return True


def load(a: argparse.Namespace) -> tuple[list[dict], int]:
    """Полные наборы вариантов: [{none, alarm, timer, shared}] и число недосчитанных эпизодов."""
    complete, missing = [], 0
    for suite, tasks in a.plan_map.items():
        conf = settings(suite, a.smoke)
        for task_id, states in sorted(tasks.items()):
            for state_id in states:
                def read(method: str) -> dict | None:
                    path = cache_path(a.cache, suite, task_id, state_id, method)
                    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

                none = read("none")
                extra = {} if none is None else {m: read(m) for m in needed(none, conf["timeout"])}
                if none is None or any(row is None for row in extra.values()):
                    missing += 1
                    continue
                complete.append(dict(suite=suite, task_id=task_id, state_id=state_id,
                                     none=none, alarm=extra.get("alarm", none), timer=extra.get("timer", none),
                                     shared=[m for m in METHODS[1:] if m not in extra]))
    return complete, missing


def success_at(row: dict, limit: int) -> bool:
    return bool(row["success"]) and row["steps"] <= limit


def paired(eps: list[dict], first: str, second: str, at: str, reps: int = 5000) -> dict:
    """second против first: спасённые и сломанные эпизоды, разница в п.п. с 95% бутстрэпом по парам."""
    diffs = [success_at(e[second], SUITES[e["suite"]]["standard"] if at == "standard" else 10 ** 9)
             - success_at(e[first], SUITES[e["suite"]]["standard"] if at == "standard" else 10 ** 9) for e in eps]
    n, rescued, broken = len(diffs), diffs.count(1), diffs.count(-1)
    if not n:
        return dict(pairs=0, rescued=0, broken=0, net_pp=None, ci95=None, mcnemar_p=None)
    rng = random.Random(0)
    boot = sorted(100 * sum(rng.choices(diffs, k=n)) / n for _ in range(reps))
    return dict(pairs=n, rescued=rescued, broken=broken, net_pp=100 * (rescued - broken) / n,
                ci95=[boot[int(0.025 * reps)], boot[int(0.975 * reps) - 1]],
                mcnemar_p=mcnemar_exact_p(rescued, broken))


def offline_alarm(row: dict, signals: tuple[str, ...]) -> int | None:
    """Первая тревога, пересчитанная из записей теми же функциями, что в 005–008."""
    found = []
    if "chatter" in signals:
        found.append(alarm_step(row["gripper_toggle_steps"], "sustained", {"G": exp006.GAP, "D": exp006.DURATION}))
    if "stall" in signals:
        found.append(stall_run(row["eef_xyz"], STALL["window"], STALL["eps"], STALL["min_run"])[1])
    if "drift" in signals:
        scores = exp007.sustained_drift([tuple(x) for x in row["chunk_drift"]])
        found.append(next((s for s, v in scores if v >= DRIFT_THRESHOLD), None))
    found = [s for s in found if s is not None and s < row["steps"]]
    return min(found) if found else None


def same_prefix(e: dict, method: str) -> bool:
    """До первого отката вариант обязан повторять none шаг в шаг."""
    row = e[method]
    if method in e["shared"] or not row["retreats"]:
        return method in e["shared"]
    step = row["retreats"][0]["step"]
    return row["eef_xyz"][:step] == e["none"]["eef_xyz"][:step]


def analyze(eps: list[dict], missing: int, smoke: bool) -> dict:
    suites = {s: [e for e in eps if e["suite"] == s] for s in SUITES}
    summary, pairs, signals = {}, {}, {}
    for suite, group in suites.items():
        if not group:
            continue
        std = SUITES[suite]["standard"]
        summary[suite] = {}
        for m in METHODS:
            k, k_std, n = sum(e[m]["success"] for e in group), sum(success_at(e[m], std) for e in group), len(group)
            summary[suite][m] = dict(
                episodes=n, successes=k, success_ci95=wilson(k, n), successes_standard=k_std,
                mean_steps=sum(e[m]["steps"] for e in group) / n,
                mean_wall_s=sum(e[m]["wall_s"] for e in group) / n,
                with_retreat=sum(bool(e[m]["retreats"]) for e in group),
                retreats=sum(len(e[m]["retreats"]) for e in group))
        pairs[suite] = {at: {"alarm_vs_none": paired(group, "none", "alarm", at),
                             "timer_vs_none": paired(group, "none", "timer", at),
                             "alarm_vs_timer": paired(group, "timer", "alarm", at)} for at in ("extended", "standard")}
        by_signal: dict[str, dict] = {}
        for e in group:
            if e["none"]["alarms"]:
                s = by_signal.setdefault(e["none"]["alarms"][0][1],
                                         dict(episodes=0, none_success=0, alarm_success=0, alarm_steps=[]))
                s["episodes"] += 1
                s["none_success"] += e["none"]["success"]
                s["alarm_success"] += e["alarm"]["success"]
                s["alarm_steps"].append(e["none"]["alarms"][0][0])
        signals[suite] = by_signal

    retreats = [r for e in eps for m in METHODS[1:] if m not in e["shared"] for r in e[m]["retreats"]]
    finished = [r for r in retreats if not r["interrupted"]]
    returned = sum(r["error_m"] <= RETURN_ERROR_M for r in finished)
    ran = [(e, m) for e in eps for m in METHODS[1:] if m not in e["shared"]]
    checks = dict(
        prefix_same=sum(same_prefix(e, m) for e, m in ran), prefix_total=len(ran),
        online_equals_offline=None if smoke else sum(
            offline_alarm(e["none"], SUITES[e["suite"]]["signals"])
            == (e["none"]["alarms"][0][0] if e["none"]["alarms"] else None) for e in eps),
        episodes=len(eps), missing=missing)

    main = pairs.get(MAIN_SUITE, {}).get("extended")
    kept = sum(e["none"]["success"] for e in eps)
    broken = sum(bool(e["none"]["success"]) and not e["alarm"]["success"] for e in eps)

    def better(p: dict, min_pp: float) -> bool:
        return bool(p["net_pp"] is not None and p["net_pp"] >= min_pp and p["net_pp"] > 0 and p["mcnemar_p"] < ALPHA)

    verdict = dict(
        A_retreat_helps=dict(passes=better(main["alarm_vs_none"], MIN_NET_PP), **main["alarm_vs_none"]) if main else None,
        B_signal_beats_timer=dict(passes=better(main["alarm_vs_timer"], 0.0), **main["alarm_vs_timer"]) if main else None,
        C_safe=dict(passes=broken / kept <= MAX_BROKEN if kept else None, broken=broken, none_successes=kept),
        D_arm_returns=dict(passes=returned / len(finished) >= MIN_RETURNED if finished else None,
                           returned=returned, finished=len(finished), interrupted=len(retreats) - len(finished)))
    return dict(
        criteria=dict(main_suite=MAIN_SUITE, min_net_pp=MIN_NET_PP, alpha=ALPHA, max_broken=MAX_BROKEN,
                      return_error_m=RETURN_ERROR_M, min_returned=MIN_RETURNED),
        smoke=smoke, verdict=verdict, summary=summary, paired=pairs, by_first_signal=signals, checks=checks)


def write_report(out: Path, eps: list[dict], missing: int, config: dict, smoke: bool) -> dict:
    import pandas as pd

    full = analyze(eps, missing, smoke)
    out.mkdir(parents=True, exist_ok=True)
    rows, moves, traces = [], [], {}
    for e in eps:
        key = dict(suite=e["suite"], task_id=e["task_id"], state_id=e["state_id"])
        for m in METHODS:
            r, own = e[m], m not in e["shared"]
            rows.append(dict(**key, method=m, shared=int(not own), success=int(r["success"]),
                             success_standard=int(success_at(r, SUITES[e["suite"]]["standard"])), steps=r["steps"],
                             first_alarm=r["alarms"][0][0] if r["alarms"] else None,
                             first_signal=r["alarms"][0][1] if r["alarms"] else None,
                             retreats=len(r["retreats"]), scripted_steps=r["scripted_steps"],
                             vla_calls=r["vla_calls"], wall_s=round(r["wall_s"], 1)))
            if own:
                moves += [dict(**key, method=m, number=i + 1, **x) for i, x in enumerate(r["retreats"])]
                traces[f"{e['suite']}_t{e['task_id']}_s{e['state_id']}_{m}"] = dict(
                    toggles=r["gripper_toggle_steps"], drift=[[s, round(v, 3)] for s, v in r["chunk_drift"]])
    pd.DataFrame(rows).to_csv(out / "episodes.csv", index=False)
    columns = ["suite", "task_id", "state_id", "method", "number", "step", "signal", "depth", "steps",
               "start_m", "error_m", "error_rad", "interrupted"]
    pd.DataFrame(moves, columns=columns).round(4).to_csv(out / "retreats.csv", index=False)
    (out / "signals.json").write_text(
        "{\n" + ",\n".join(f'"{k}": {json.dumps(v)}' for k, v in traces.items()) + "\n}\n", encoding="utf-8")
    write_json(out / "verdict.json", full)
    write_json(out / "meta.json", config)
    for suite, methods in full["summary"].items():
        for m, s in methods.items():
            print(f"{suite:14s} {m:6s} успех {s['successes']}/{s['episodes']} (в штатном лимите "
                  f"{s['successes_standard']}), откат в {s['with_retreat']} эп., {s['mean_steps']:.0f} шагов")
    print(json.dumps({"verdict": full["verdict"], "checks": full["checks"]}, ensure_ascii=False, indent=1))
    if full["checks"]["prefix_same"] != full["checks"]["prefix_total"]:
        print("ВНИМАНИЕ: варианты разошлись до первого отката, парное сравнение ненадёжно.")
    return full


@contextmanager
def locked(path: Path, *, wait: bool = False):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            raise RuntimeError(f"Другой процесс уже держит {path}.") from None
        yield


def main(argv: list[str] | None = None) -> None:
    started = time.monotonic()
    a = parse_args(argv)
    version = metadata.version("lerobot")
    if version != LEROBOT_VERSION:
        raise RuntimeError(f"Нужен LeRobot {LEROBOT_VERSION}, установлен {version}.")
    os.environ.update(pick_render_env())
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if a.prepare:
        for suite, tasks in a.plan_map.items():
            runner = make_runner(a, suite, [min(tasks)])
            try:
                runner.configure(min(tasks), min(tasks[min(tasks)]), a.seed, "fast")
                check_scale(runner)
                position, _ = runner.eef_pose(runner.reset())
                scene = check_scene(runner)
                slow, fast = check_cameras(runner)
                print(f"{suite}: контроллер {runner.action_scale()}, схват {position.round(3).tolist()}, сцена "
                      f"повторяется ({', '.join(scene)}), кадры совпали, шаг среды {1000 * slow:.0f} → {1000 * fast:.0f} мс", flush=True)
            finally:
                release(runner)
        return

    import torch

    device = torch.device(a.device)
    a.device = str(device)
    src = Path(__file__).parent
    config = dict(
        experiment="009", smoke=a.smoke, policy=POLICY_ID, policy_revision=POLICY_REVISION,
        plan={s: {str(t): v for t, v in tasks.items()} for s, tasks in a.plan_map.items()},
        suites={s: settings(s, a.smoke) | {"signals": list(SUITES[s]["signals"])} for s in a.plan_map},
        horizon=exp005.HORIZON, variant=exp005.FAST, lazy_cameras=True, scene_fix=True,
        chatter={"rule": "sustained", "G": exp006.GAP, "D": exp006.DURATION}, stall=STALL,
        drift_threshold=DRIFT_THRESHOLD,
        retreat=dict(depth=backtrack.DEPTH, cooldown=backtrack.COOLDOWN, max_retreats=backtrack.MAX_RETREATS,
                     settle=backtrack.SETTLE, tolerance_m=backtrack.TOLERANCE),
        seed=a.seed, gripper_deadband=GRIPPER_DEADBAND,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cuda=torch.version.cuda, python=platform.python_version(), render=os.environ.get("MUJOCO_GL"),
        versions={n: metadata.version(n) for n in
                  ("lerobot", "torch", "transformers", "mujoco", "robosuite", "gymnasium", "hf-libero")},
        source_sha256={n: hashlib.sha256((src / n).read_bytes()).hexdigest()
                       for n in ("exp009.py", "backtrack.py", "exp007.py", "exp006.py", "exp005.py", "detector.py",
                                 "loop.py", "lerobot_rollout.py", "lazy_cameras.py", "render.py")},
    )
    a.cache.mkdir(parents=True, exist_ok=True)
    with locked(a.cache / ".meta.lock", wait=True):
        # Сравниваем в том виде, в каком настройки лежат в JSON (кортежи становятся списками).
        config = json.loads(json.dumps(config))
        for path in (a.cache / "meta.json", a.out / "meta.json"):
            if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
                raise ValueError(f"Конфигурация отличается от {path}. Выберите новую папку.")
        write_json(a.cache / "meta.json", config)
    if not a.report:
        with locked(a.cache / f".lock_{a.shard_index}_{a.shard_count}"):
            collect(a, started)
    if a.report or a.shard_count == 1:
        eps, missing = load(a)
        if not eps:
            raise RuntimeError("В кэше нет ни одного полного эпизода.")
        write_report(a.out, eps, missing, config, a.smoke)


if __name__ == "__main__":
    main()
