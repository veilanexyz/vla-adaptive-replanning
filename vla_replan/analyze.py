"""Анализ прогонов: длины эпизодов, число вызовов модели, разложение времени, графики.

Два шага:
    # 1) из «сырых» прогонов (с видео) -> компактные CSV, которые кладутся в git
    python -m vla_replan.analyze extract runs/001 results/001_libero_object_chunk_sweep

    # 2) из CSV -> таблицы и графики (видео больше не нужны)
    python -m vla_replan.analyze report results/001_libero_object_chunk_sweep

    # 3) сколько даёт выбор n под задачу (оракул + честная отложенная оценка)
    python -m vla_replan.analyze oracle results/001_libero_object_chunk_sweep

LeRobot не пишет длину эпизода в eval_info.json, поэтому она восстанавливается по числу кадров
в видео эпизода (1 кадр = 1 шаг среды; неудачные эпизоды упираются в лимит шагов).
Число вызовов модели за эпизод = ceil(steps / n_action_steps).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- extract


def count_frames(video: Path) -> int | None:
    """Число кадров в видео: ffprobe, затем OpenCV как запасной вариант."""
    if shutil.which("ffprobe"):
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(video)],
            capture_output=True, text=True).stdout.strip()
        if out.isdigit():
            return int(out)
    try:
        import cv2  # noqa: PLC0415
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return n or None
    except ImportError:
        return None


def _load_json(p: Path, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def extract_run(run_dir: Path) -> tuple[list[dict], dict]:
    info_path = next(iter(sorted(run_dir.rglob("eval_info.json"))), None)
    if info_path is None:
        raise FileNotFoundError(f"нет eval_info.json в {run_dir}")
    lerobot_out = info_path.parent
    info = json.loads(info_path.read_text())
    meta = _load_json(run_dir / "meta.json", {})
    wall = _load_json(run_dir / "wall_time.json", {}).get("wall_s")
    descr = _load_json(lerobot_out / "task_descriptions.json", {})

    m = re.search(r"_n(\d+)$", run_dir.name)
    n = meta.get("n_action_steps") or (int(m.group(1)) if m else None)
    if n is None:
        raise ValueError(f"не удалось понять n_action_steps для {run_dir}")

    episodes = []
    for t in info["per_task"]:
        group, tid = t["task_group"], t["task_id"]
        for e, ok in enumerate(t["metrics"]["successes"]):
            video = lerobot_out / "videos" / f"{group}_{tid}" / f"eval_episode_{e}.mp4"
            steps = count_frames(video) if video.exists() else None
            episodes.append({
                "suite": group, "n_action_steps": n, "task_id": tid,
                "task": descr.get(f"{group}_{tid}", ""), "episode": e,
                "success": bool(ok), "steps": steps,
                "vla_calls": math.ceil(steps / n) if steps else None,
            })
    run = {
        "run": run_dir.name, "suite": episodes[0]["suite"] if episodes else meta.get("suite"),
        "n_action_steps": n, "wall_s": wall, "episodes": len(episodes),
        "gpu": meta.get("gpu", "unknown"),
        "render": (meta.get("render_env") or {}).get("MUJOCO_GL", "unknown"),
        "lerobot_version": meta.get("lerobot_version", "unknown"),
        "compile": meta.get("compile", False),
    }
    return episodes, run


def extract(runs_root: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    all_eps, all_runs = [], []
    for run_dir in sorted(p.parent.parent for p in runs_root.rglob("lerobot_out/eval_info.json")):
        eps, run = extract_run(run_dir)
        all_eps += eps
        all_runs.append(run)
        raw = dest / "raw" / run_dir.name           # маленькие файлы — в git, видео — нет
        raw.mkdir(parents=True, exist_ok=True)
        for f in ["meta.json", "wall_time.json"]:
            if (run_dir / f).exists():
                shutil.copy(run_dir / f, raw / f)
        for f in ["eval_info.json", "task_descriptions.json"]:
            src = run_dir / "lerobot_out" / f
            if src.exists():
                shutil.copy(src, raw / f)
        print(f"[extract] {run_dir.name}: {len(eps)} эпизодов")
    if not all_runs:
        raise FileNotFoundError(f"в {runs_root} не найдено ни одного прогона")
    pd.DataFrame(all_eps).to_csv(dest / "episodes.csv", index=False)
    pd.DataFrame(all_runs).to_csv(dest / "runs.csv", index=False)
    print(f"[extract] -> {dest}/episodes.csv, runs.csv")


# ---------------------------------------------------------------- report


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def summarize(eps: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (suite, n), g in eps.groupby(["suite", "n_action_steps"]):
        k, total = int(g.success.sum()), len(g)
        lo, hi = wilson(k, total)
        r = runs[(runs.suite == suite) & (runs.n_action_steps == n)]
        wall = float(r.wall_s.iloc[0]) if len(r) and pd.notna(r.wall_s.iloc[0]) else float("nan")
        rows.append({
            "suite": suite, "n_action_steps": n, "episodes": total, "successes": k,
            "success_%": 100 * k / total, "ci95_lo": lo, "ci95_hi": hi,
            "steps_total": g.steps.sum(), "vla_calls_total": g.vla_calls.sum(),
            "vla_calls_per_episode": g.vla_calls.mean(),
            "median_steps_success": g[g.success].steps.median(),
            "wall_min": wall / 60, "sec_per_episode": wall / total,
            "sec_per_success": wall / k if k else float("inf"),
        })
    return pd.DataFrame(rows).sort_values(["suite", "n_action_steps"]).reset_index(drop=True)


def fit_time_model(summary: pd.DataFrame) -> dict:
    """wall ≈ c + a·steps + b·calls: сколько стоит шаг симуляции и вызов модели."""
    s = summary.dropna(subset=["wall_min"])
    if len(s) < 3:
        return {"note": "нужно >= 3 прогонов"}
    A = np.c_[np.ones(len(s)), s.steps_total, s.vla_calls_total].astype(float)
    y = (s.wall_min * 60).to_numpy(float)
    (c, a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ np.array([c, a, b])
    return {"const_s": float(c), "sec_per_env_step": float(a), "sec_per_vla_call": float(b),
            "max_rel_error": float(np.max(np.abs(pred - y) / y)), "n_runs": len(s)}


def plots(summary: pd.DataFrame, per_task: pd.DataFrame, dest: Path) -> None:
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    for suite, s in summary.groupby("suite"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, x, label in [(axes[0], "vla_calls_per_episode", "вызовов VLA на эпизод"),
                             (axes[1], "sec_per_success", "секунд на один успешный эпизод")]:
            yerr = [s["success_%"] - s.ci95_lo, s.ci95_hi - s["success_%"]]
            ax.errorbar(s[x], s["success_%"], yerr=yerr, marker="o", capsize=4)
            for _, r in s.iterrows():
                ax.annotate(f"n={int(r.n_action_steps)}", (r[x], r["success_%"]),
                            textcoords="offset points", xytext=(6, -12))
            ax.set_xlabel(label)
            ax.set_ylabel("успех, % (95% CI Wilson)")
            ax.grid(alpha=.3)
        axes[1].set_xscale("log")
        fig.suptitle(f"SmolVLA, {suite}: успех против стоимости")
        fig.tight_layout()
        fig.savefig(dest / f"pareto_{suite}.png", dpi=150)
        plt.close(fig)

        pt = per_task[per_task.suite == suite].pivot_table(
            index="task_id", columns="n_action_steps", values="success_%")
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(pt.values, cmap="viridis", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(len(pt.columns)), [f"n={c}" for c in pt.columns])
        ax.set_yticks(range(len(pt.index)), pt.index)
        ax.set_ylabel("task_id")
        for i in range(pt.shape[0]):
            for j in range(pt.shape[1]):
                v = pt.values[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                        color="white" if v < 60 else "black", fontsize=9)
        fig.colorbar(im, label="успех, %")
        ax.set_title(f"{suite}: успех по задачам")
        fig.tight_layout()
        fig.savefig(dest / f"per_task_{suite}.png", dpi=150)
        plt.close(fig)


def report(dest: Path) -> pd.DataFrame:
    eps = pd.read_csv(dest / "episodes.csv")
    runs = pd.read_csv(dest / "runs.csv")
    summary = summarize(eps, runs)
    per_task = (eps.groupby(["suite", "task_id", "task", "n_action_steps"])
                .agg(episodes=("success", "size"), successes=("success", "sum"),
                     mean_steps=("steps", "mean"))
                .reset_index())
    per_task["success_%"] = 100 * per_task.successes / per_task.episodes
    tm = fit_time_model(summary)

    summary.to_csv(dest / "summary.csv", index=False)
    per_task.to_csv(dest / "per_task.csv", index=False)
    (dest / "time_model.json").write_text(json.dumps(tm, indent=1))
    plots(summary, per_task, dest)

    cols = ["n_action_steps", "success_%", "ci95_lo", "ci95_hi", "vla_calls_per_episode",
            "median_steps_success", "sec_per_success"]
    print(summary[cols].round(1).to_string(index=False))
    print("time model:", {k: round(v, 3) if isinstance(v, float) else v for k, v in tm.items()})
    return summary


def _best_n_per_task(eps: pd.DataFrame) -> pd.DataFrame:
    """Для каждой задачи — n с максимальным успехом (при равенстве — с меньшим числом вызовов)."""
    g = (eps.groupby(["suite", "task_id", "n_action_steps"])
         .agg(s=("success", "mean"), c=("vla_calls", "mean")).reset_index())
    return (g.sort_values(["suite", "task_id", "s", "c"], ascending=[True, True, False, True])
            .groupby(["suite", "task_id"]).head(1)[["suite", "task_id", "n_action_steps"]])


def oracle(dest: Path, select_episodes: int | None = None) -> dict:
    """Сколько даёт выбор n под задачу?

    - in-sample оракул: лучшее n для задачи по всем эпизодам (оптимистичная оценка);
    - честная оценка: n выбирается по первым `select_episodes` эпизодам каждой задачи,
      качество меряется на остальных и сравнивается с фиксированными n на тех же эпизодах.
    """
    eps = pd.read_csv(dest / "episodes.csv")
    if select_episodes is None:
        select_episodes = int(eps.episode.max() + 1) // 2 + 1
    res: dict = {"select_episodes": select_episodes}

    def score(df: pd.DataFrame) -> dict:
        return {"success_%": 100 * float(df.success.mean()),
                "vla_calls_per_episode": float(df.vla_calls.mean()), "episodes": len(df)}

    res["in_sample"] = score(eps.merge(_best_n_per_task(eps)))
    sel, held = eps[eps.episode < select_episodes], eps[eps.episode >= select_episodes]
    res["held_out_oracle"] = score(held.merge(_best_n_per_task(sel)))
    res["held_out_fixed"] = {int(n): score(g) for n, g in held.groupby("n_action_steps")}
    (dest / "oracle.json").write_text(json.dumps(res, indent=1))

    print(f"in-sample оракул:   {res['in_sample']['success_%']:.0f}%, "
          f"{res['in_sample']['vla_calls_per_episode']:.1f} вызовов/эп (оптимистично)")
    print(f"выбор по эп. < {select_episodes}, оценка на остальных ({res['held_out_oracle']['episodes']} эп.):")
    print(f"  оракул по задаче: {res['held_out_oracle']['success_%']:.0f}%, "
          f"{res['held_out_oracle']['vla_calls_per_episode']:.1f} вызовов/эп")
    for n, s in res["held_out_fixed"].items():
        print(f"  фиксированное n={n}: {s['success_%']:.0f}%, {s['vla_calls_per_episode']:.1f} вызовов/эп")
    return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="сырые прогоны -> episodes.csv, runs.csv")
    e.add_argument("runs_root", type=Path)
    e.add_argument("dest", type=Path)
    r = sub.add_parser("report", help="CSV -> summary, per_task, time_model, графики")
    r.add_argument("dest", type=Path)
    o = sub.add_parser("oracle", help="сколько даёт выбор n под задачу (с честной отложенной оценкой)")
    o.add_argument("dest", type=Path)
    o.add_argument("--select-episodes", type=int, default=None,
                   help="по скольким первым эпизодам задачи выбирать n (по умолчанию ~половина)")
    a = p.parse_args(argv)
    if a.cmd == "extract":
        extract(a.runs_root, a.dest)
        report(a.dest)
    elif a.cmd == "oracle":
        oracle(a.dest, a.select_episodes)
    else:
        report(a.dest)


if __name__ == "__main__":
    main()
