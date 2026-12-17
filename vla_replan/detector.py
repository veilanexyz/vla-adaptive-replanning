"""Онлайн-детектор неудачи по дребезгу команды захвата.

Вход — номера шагов, на которых сменилась команда захвата (`gripper_toggle_steps`).
Каждое правило решает в реальном времени: «тревога» на шаге t использует только переключения ≤ t.

Правила:
- after_first(W, k): ≥ k переключений в окне (первое, первое + W]; признак из анализа 002.
- sliding(W, k): ≥ k переключений в любом скользящем окне длиной W шагов.
- sustained(G, D): дребезг «без пауз»: серия переключений с промежутками ≤ G шагов
  длится ≥ D шагов. У успехов обычно два коротких всплеска (захват и отпускание в корзину),
  у неудач — долгий непрерывный дребезг.

Оценка: пороги выбираются на калибровочных начальных состояниях (макс. доля пойманных неудач
при доле ложных тревог ≤ заданной), качество меряется на отложенных состояниях.

    python -m vla_replan.detector results/003_fast_replanning
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

MAX_STEPS = 280

GRIDS = {
    "after_first": {"W": [30, 45, 60, 90], "k": list(range(4, 21))},
    "sliding": {"W": [20, 30, 45, 60, 90], "k": list(range(4, 21))},
    "sustained": {"G": [5, 10, 15, 20, 30], "D": [10, 15, 20, 25, 30, 40, 50, 60, 80]},
}


def alarm_step(toggles: list[int], rule: str, p: dict) -> int | None:
    """Шаг первой тревоги или None. Использует только прошлые переключения."""
    if not toggles:
        return None
    if rule == "after_first":
        first = toggles[0]
        inside = [t for t in toggles if first < t <= first + p["W"]]
        return inside[p["k"] - 1] if len(inside) >= p["k"] else None
    if rule == "sliding":
        k, W = p["k"], p["W"]
        for i in range(k - 1, len(toggles)):
            if toggles[i] - toggles[i - k + 1] < W:   # k переключений внутри окна длиной W
                return toggles[i]
        return None
    if rule == "sustained":
        start = toggles[0]
        for prev, t in zip(toggles, toggles[1:]):
            if t - prev > p["G"]:
                start = t                              # пауза — начинается новая серия
            elif t - start >= p["D"]:
                return t
        return None
    raise ValueError(f"неизвестное правило {rule!r}")


# Признак «зависания» (разведочно найден в 005, заморожен для 006): схват за window шагов сместился
# меньше чем на eps метров, и так min_run шагов подряд. Вход — положение схвата после каждого шага
# (eef_xyz[i] — после шага i + 1; None, если неизвестно). Правило причинное: тревога на шаге t
# использует только положения до шага t.
STALL = {"window": 20, "eps": 0.01, "min_run": 40}


def stall_run(eef_xyz: list, window: int = 20, eps: float = 0.01, min_run: int = 40) -> tuple[int, int | None]:
    """(самая длинная серия «стоит на месте», шаг первой тревоги или None)."""
    best = cur = 0
    first = None
    for i in range(window, len(eef_xyz)):
        a, b = eef_xyz[i], eef_xyz[i - window]
        if a is None or b is None:
            cur = 0
            continue
        d = sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5
        if d < eps:
            cur += 1
            best = max(best, cur)
            if cur >= min_run and first is None:
                first = i + 1
        else:
            cur = 0
    return best, first


@dataclass
class Score:
    fails: int
    successes: int
    caught: int
    false_alarms: int
    median_alarm: float | None
    steps_saved: int          # сумма (MAX_STEPS − шаг тревоги) по пойманным неудачам

    @property
    def tpr(self) -> float:
        return self.caught / self.fails if self.fails else float("nan")

    @property
    def fpr(self) -> float:
        return self.false_alarms / self.successes if self.successes else float("nan")

    def as_dict(self) -> dict:
        return dict(fails=self.fails, successes=self.successes, caught=self.caught,
                    false_alarms=self.false_alarms, tpr=round(self.tpr, 3), fpr=round(self.fpr, 3),
                    median_alarm=self.median_alarm, steps_saved=self.steps_saved)


def score(episodes: list[dict], rule: str, p: dict) -> Score:
    alarms_tp, fp = [], 0
    fails = [e for e in episodes if not e["success"]]
    succ = [e for e in episodes if e["success"]]
    for e in fails:
        a = alarm_step(e["toggles"], rule, p)
        if a is not None:
            alarms_tp.append(a)
    for e in succ:
        if alarm_step(e["toggles"], rule, p) is not None:
            fp += 1
    alarms_tp.sort()
    med = (alarms_tp[len(alarms_tp) // 2] if len(alarms_tp) % 2
           else (alarms_tp[len(alarms_tp) // 2 - 1] + alarms_tp[len(alarms_tp) // 2]) / 2) if alarms_tp else None
    return Score(len(fails), len(succ), len(alarms_tp), fp, med,
                 sum(MAX_STEPS - a for a in alarms_tp))


def params_grid(rule: str):
    keys = list(GRIDS[rule])
    for values in itertools.product(*(GRIDS[rule][k] for k in keys)):
        yield dict(zip(keys, values))


def select(episodes: list[dict], rule: str, max_fpr: float) -> tuple[dict, Score] | None:
    """Лучшие параметры правила: максимум пойманных неудач при FPR ≤ max_fpr;
    при равенстве — меньше ложных тревог, затем более ранняя тревога."""
    best = None
    for p in params_grid(rule):
        s = score(episodes, rule, p)
        if s.fpr > max_fpr:
            continue
        key = (s.caught, -s.false_alarms, s.steps_saved)
        if best is None or key > best[0]:
            best = (key, p, s)
    return (best[1], best[2]) if best else None


def load(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    eps = []
    for key, (ok, steps, toggles) in raw.items():
        method, task, state = key.split(",")
        eps.append(dict(method=method, task_id=int(task), state_id=int(state),
                        success=bool(ok), steps=steps, toggles=toggles))
    return eps


def evaluate(eps: list[dict], calib_states: set[int], max_fpr: float) -> dict:
    calib = [e for e in eps if e["state_id"] in calib_states]
    test = [e for e in eps if e["state_id"] not in calib_states]
    out = {"calibration_states": sorted(calib_states), "max_fpr": max_fpr, "rules": {}}
    tasks = sorted({e["task_id"] for e in eps})
    for rule in GRIDS:
        chosen = select(calib, rule, max_fpr)
        res = {}
        if chosen:
            p, s_cal = chosen
            res["global"] = dict(params=p, calibration=s_cal.as_dict(), test=score(test, rule, p).as_dict())
        # порог по задаче: подбирается на калибровочных состояниях той же задачи
        per_task, agg = {}, []
        for t in tasks:
            c = select([e for e in calib if e["task_id"] == t], rule, max_fpr)
            tt = [e for e in test if e["task_id"] == t]
            if c:
                per_task[t] = dict(params=c[0], test=score(tt, rule, c[0]).as_dict())
                agg.append((tt, rule, c[0]))
        if agg:
            fails = sum(sum(not e["success"] for e in tt) for tt, _, _ in agg)
            succ = sum(sum(e["success"] for e in tt) for tt, _, _ in agg)
            scores = [score(tt, r, p) for tt, r, p in agg]
            res["per_task"] = dict(tasks=per_task, test=dict(
                fails=fails, successes=succ, caught=sum(s.caught for s in scores),
                false_alarms=sum(s.false_alarms for s in scores),
                tpr=round(sum(s.caught for s in scores) / fails, 3) if fails else None,
                fpr=round(sum(s.false_alarms for s in scores) / succ, 3) if succ else None,
                steps_saved=sum(s.steps_saved for s in scores)))
        out["rules"][rule] = res
    # перекрёстная проверка по задачам: параметры на двух задачах, оценка на третьей
    loto = {}
    for rule in GRIDS:
        loto[rule] = {}
        for t in tasks:
            train = [e for e in eps if e["task_id"] != t]
            c = select(train, rule, max_fpr)
            if c:
                loto[rule][t] = dict(params=c[0], test=score([e for e in eps if e["task_id"] == t],
                                                            rule, c[0]).as_dict())
    out["leave_one_task_out"] = loto
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="папка с gripper_toggles.json")
    ap.add_argument("--calibration-states", type=int, nargs="+", default=[3, 4, 5, 6, 7])
    ap.add_argument("--max-fpr", type=float, default=0.05)
    a = ap.parse_args(argv)
    eps = load(a.results / "gripper_toggles.json")
    res = evaluate(eps, set(a.calibration_states), a.max_fpr)
    (a.results / "detector_eval.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n",
                                                  encoding="utf-8")
    for rule, r in res["rules"].items():
        g = r.get("global")
        pt = r.get("per_task", {}).get("test")
        print(f"{rule:12s} global {g['params'] if g else '-'}: test {g['test'] if g else '-'}")
        print(f"{'':12s} per-task test: {pt}")
    for rule, by_task in res["leave_one_task_out"].items():
        print(f"LOTO {rule}: " + "; ".join(
            f"t{t}: {v['test']['caught']}/{v['test']['fails']} неудач, "
            f"{v['test']['false_alarms']}/{v['test']['successes']} ложных" for t, v in by_task.items()))


if __name__ == "__main__":
    main()
