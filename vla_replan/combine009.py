"""Итог 009 с поправкой на ошибку сцены LIBERO.

В задачах Long с начальным свойством («ящик открыт», «плита включена») сцена менялась от запуска к запуску,
поэтому варианты разошлись до отката. Здесь эти задачи отбрасываются, а если есть повтор с исправленной
сценой — берутся из него.

    python -m vla_replan.combine009 results/009_backtrack [results/009b_fixed_scene]
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from . import exp009
from .pilot import write_json

AFFECTED = {"libero_10": {3, 8, 9}}


def read_episodes(folder: Path) -> list[dict]:
    """episodes.csv -> записи, которые понимает exp009.paired."""
    eps: dict[tuple, dict] = {}
    with (Path(folder) / "episodes.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = r["suite"], int(r["task_id"]), int(r["state_id"])
            e = eps.setdefault(key, dict(suite=key[0], task_id=key[1], state_id=key[2]))
            e[r["method"]] = dict(success=r["success"] == "1", steps=int(r["steps"]), signal=r["first_signal"] or None,
                                  alarm=int(float(r["first_alarm"])) if r["first_alarm"] else None,
                                  retreats=int(r["retreats"]))
    return list(eps.values())


def summarize(eps: list[dict]) -> dict:
    out = {}
    for suite in sorted({e["suite"] for e in eps}):
        group = [e for e in eps if e["suite"] == suite]
        alarmed = [e for e in group if e["none"]["alarm"] is not None]
        standard = exp009.SUITES[suite]["standard"]
        by_signal = {}
        for e in alarmed:
            s = by_signal.setdefault(e["none"]["signal"], dict(episodes=0, none=0, alarm=0))
            s["episodes"] += 1
            s["none"] += e["none"]["success"]
            s["alarm"] += e["alarm"]["success"]
        out[suite] = dict(
            episodes=len(group), tasks=sorted({e["task_id"] for e in group}),
            successes={m: sum(e[m]["success"] for e in group) for m in exp009.METHODS},
            successes_standard={m: sum(exp009.success_at(e[m], standard) for e in group) for m in exp009.METHODS},
            paired={at: {f"{b}_vs_{a}": exp009.paired(group, a, b, at)
                         for a, b in (("none", "alarm"), ("none", "timer"), ("timer", "alarm"))}
                    for at in ("extended", "standard")},
            alarmed=dict(episodes=len(alarmed), none=sum(e["none"]["success"] for e in alarmed),
                         alarm=sum(e["alarm"]["success"] for e in alarmed), by_first_signal=by_signal))
    return out


def combine(first: Path, repeat: Path | None = None) -> dict:
    eps = [e for e in read_episodes(first) if e["task_id"] not in AFFECTED.get(e["suite"], ())]
    if repeat is not None:
        extra = read_episodes(repeat)
        wrong = [e for e in extra if e["task_id"] not in AFFECTED.get(e["suite"], ())]
        if wrong:
            raise ValueError("В повторе должны быть только задачи, затронутые ошибкой сцены.")
        eps += extra
    main = summarize(eps)[exp009.MAIN_SUITE]["paired"]["extended"]

    def better(p: dict, min_pp: float) -> bool:
        return bool(p["net_pp"] >= min_pp and p["net_pp"] > 0 and p["mcnemar_p"] < exp009.ALPHA)

    return dict(sources=[str(first)] + ([str(repeat)] if repeat else []),
                affected={s: sorted(t) for s, t in AFFECTED.items()}, suites=summarize(eps),
                verdict=dict(A_retreat_helps=better(main["alarm_vs_none"], exp009.MIN_NET_PP),
                             B_signal_beats_timer=better(main["alarm_vs_timer"], 0.0)))


def main(argv: list[str] | None = None) -> None:
    folders = [Path(x) for x in (sys.argv[1:] if argv is None else argv)]
    if len(folders) not in (1, 2):
        raise SystemExit(__doc__)
    result = combine(*folders)
    out = folders[-1] / ("combined.json" if len(folders) == 2 else "valid_tasks.json")
    write_json(out, result)
    for suite, s in result["suites"].items():
        for name, p in s["paired"]["extended"].items():
            print(f"{suite:14s} {s['episodes']:3d} эп. {name:15s} +{p['rescued']} −{p['broken']}: {p['net_pp']:+.1f} п.п. "
                  f"[{p['ci95'][0]:+.1f}, {p['ci95'][1]:+.1f}], p={p['mcnemar_p']:.3f}")
    print(result["verdict"], "->", out)


if __name__ == "__main__":
    main()
