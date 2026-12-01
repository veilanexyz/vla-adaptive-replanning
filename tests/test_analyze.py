"""Тесты анализа на синтетическом прогоне (без LeRobot и без видео)."""
import json
import math

import pandas as pd

from vla_replan import analyze
from vla_replan.sweep import build_cmd, parse_args, run_name


def make_run(root, n, successes, wall):
    d = root / f"libero_object_n{n}"
    out = d / "lerobot_out"
    out.mkdir(parents=True)
    per_task = [{"task_group": "libero_object", "task_id": t,
                 "metrics": {"successes": s}} for t, s in enumerate(successes)]
    (out / "eval_info.json").write_text(json.dumps({"per_task": per_task}))
    (d / "wall_time.json").write_text(json.dumps({"wall_s": wall, "returncode": 0}))
    return d


def test_wilson_bounds():
    lo, hi = analyze.wilson(36, 50)
    assert 58 < lo < 59 and 82 < hi < 83   # совпадает с тем, что пишет LeRobot


def test_extract_and_report(tmp_path, monkeypatch):
    # длина эпизода: успех = 140 шагов, неудача = 280 (лимит)
    monkeypatch.setattr(analyze, "count_frames", lambda p: 140)
    runs = tmp_path / "runs"
    for n, wall in [(5, 300.0), (10, 250.0), (25, 220.0), (50, 260.0)]:
        make_run(runs, n, [[True, False], [True, True]], wall)
    # видео-файлы нужны только для проверки существования
    for v in runs.rglob("lerobot_out"):
        for t in range(2):
            vd = v / "videos" / f"libero_object_{t}"
            vd.mkdir(parents=True)
            for e in range(2):
                (vd / f"eval_episode_{e}.mp4").write_bytes(b"")
    dest = tmp_path / "res"
    analyze.extract(runs, dest)
    s = analyze.report(dest)
    assert list(s.n_action_steps) == [5, 10, 25, 50]
    assert (s["success_%"] == 75).all()
    assert s.loc[s.n_action_steps == 5, "vla_calls_per_episode"].item() == math.ceil(140 / 5)
    assert (dest / "pareto_libero_object.png").exists()
    assert (dest / "raw" / "libero_object_n5" / "eval_info.json").exists()
    eps = pd.read_csv(dest / "episodes.csv")
    assert len(eps) == 16


def test_oracle_split(tmp_path):
    # задача 0: лучше n=5; задача 1: лучше n=50 (и дешевле). 4 эпизода, выбор по первым 2.
    rows = []
    for t, good in [(0, 5), (1, 50)]:
        for n in (5, 50):
            for e in range(4):
                rows.append({"suite": "s", "task_id": t, "n_action_steps": n, "episode": e,
                             "success": n == good, "vla_calls": 100 // n})
    pd.DataFrame(rows).to_csv(tmp_path / "episodes.csv", index=False)
    res = analyze.oracle(tmp_path, select_episodes=2)
    assert res["held_out_oracle"]["success_%"] == 100
    assert res["held_out_fixed"][5]["success_%"] == 50
    assert (tmp_path / "oracle.json").exists()


def test_time_model_recovers_costs():
    steps = [8000, 9000, 10000, 12000]
    calls = [1700, 900, 400, 250]
    df = pd.DataFrame({"steps_total": steps, "vla_calls_total": calls,
                       "wall_min": [(100 + 0.25 * s + 0.8 * c) / 60 for s, c in zip(steps, calls)]})
    tm = analyze.fit_time_model(df)
    assert abs(tm["sec_per_env_step"] - 0.25) < 1e-6
    assert abs(tm["sec_per_vla_call"] - 0.8) < 1e-6


def test_sweep_cmd():
    a = parse_args(["--out", "x", "--n", "10", "--task-ids", "0", "1", "--compile"])
    cmd = build_cmd(a, 10, __import__("pathlib").Path("o"))
    assert "--policy.n_action_steps=10" in cmd
    assert "--env.task_ids=[0,1]" in cmd
    assert "--policy.compile_model=true" in cmd
    assert run_name("libero_object", 10, [0, 1]) == "libero_object_t0-1_n10"
