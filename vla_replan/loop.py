"""Rollout по одному эпизоду с переключаемым горизонтом исполнения."""
from __future__ import annotations

from dataclasses import dataclass, field
from random import Random
from time import perf_counter
from typing import Any, Protocol

import numpy as np


class RolloutIO(Protocol):
    def reset(self) -> dict: ...
    def predict_chunk(self, observation: dict) -> Any: ...
    def action_for_env(self, chunk: Any, index: int) -> np.ndarray: ...
    def step(self, action: np.ndarray) -> tuple[dict, bool, bool]: ...
    def chunk_xyz(self, chunk: Any) -> np.ndarray: ...
    # Необязательно (нужны только реакциям эксперимента 004):
    # reseed(seed) — новый seed шума политики; eef_height(observation) -> float | None.
    # Для записи траектории (trace=True, эксперимент 005): eef_pos(observation) -> [x, y, z] | None.


REACTIONS = ("none", "stop", "resample", "retreat")


class SustainedMonitor:
    """Онлайн-версия правила detector.sustained(G, D): тревога, когда серия переключений захвата
    с паузами не длиннее gap шагов длится не меньше duration шагов. Вызывать update(step) на каждом
    шаге, где исполнена смена команды захвата."""

    def __init__(self, gap: int, duration: int):
        self.gap, self.duration = gap, duration
        self.reset()

    def reset(self) -> None:
        self.start: int | None = None
        self.prev: int | None = None

    def update(self, step: int) -> bool:
        if self.prev is None or step - self.prev > self.gap:
            self.start, alarm = step, False
        else:
            alarm = step - self.start >= self.duration
        self.prev = step
        return alarm


@dataclass
class Episode:
    success: bool = False
    steps: int = 0
    vla_calls: int = 0
    gripper_cuts: int = 0
    prediction_s: float = 0.0
    action_processing_s: float = 0.0
    env_s: float = 0.0
    wall_s: float = 0.0
    executed_horizons: list[int] = field(default_factory=list)
    completed_horizons: list[int] = field(default_factory=list)
    # Номера шагов (1..steps), на которых исполнена смена команды захвата. Пишется для всех методов.
    gripper_toggle_steps: list[int] = field(default_factory=list)
    # Детектор неудачи и реакции (эксперимент 004).
    alarm_steps: list[int] = field(default_factory=list)
    reactions: int = 0
    stopped_early: bool = False
    scripted_steps: int = 0
    retreat_heights: list[list[float | None]] = field(default_factory=list)  # [z до, z после]
    # Траектория (только при trace=True, эксперимент 005): по одному значению на шаг среды.
    # action_norms — норма поступательной части команды (первые 3 координаты);
    # eef_xyz — положение схвата после шага (если среда его отдаёт).
    action_norms: list[float] = field(default_factory=list)
    eef_xyz: list[list[float] | None] = field(default_factory=list)


@dataclass
class RolloutProfile:
    """Время шагов и расхождение перекрывающихся действий для одного эпизода."""

    overlap_steps: int
    step_wall_s: list[float] = field(default_factory=list)
    chunk_drift: list[tuple[int, float]] = field(default_factory=list)
    # Разброс k сэмплов одного вызова (эксперимент 008): RMS отклонения поступательных команд
    # от среднего по сэмплам, по первым overlap_steps шагам чанка.
    chunk_spread: list[tuple[int, float]] = field(default_factory=list)
    _previous_xyz: np.ndarray | None = field(default=None, init=False)
    _previous_step: int = field(default=0, init=False)

    def observe_chunk(self, step: int, xyz: np.ndarray) -> None:
        previous = self._previous_xyz
        offset = step - self._previous_step
        if previous is not None and 0 < offset < len(previous):
            count = min(self.overlap_steps, len(previous) - offset, len(xyz))
            delta = previous[offset:offset + count] - xyz[:count]
            rms = float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1))))
            if np.isfinite(rms):
                self.chunk_drift.append((step, rms))
        self._previous_xyz = xyz.copy()
        self._previous_step = step

    def observe_samples(self, step: int, samples: np.ndarray) -> None:
        """samples: [k, T, 3] — поступательные команды k сэмплов одного вызова."""
        if samples is None or len(samples) < 2:
            return
        part = np.asarray(samples, dtype=np.float64)[:, :self.overlap_steps]
        spread = float(np.sqrt(np.mean(np.sum(part.var(axis=0), axis=-1))))
        if np.isfinite(spread):
            self.chunk_spread.append((step, spread))


def run_episode(
    io: RolloutIO,
    *,
    max_steps: int,
    horizon: int,
    gripper_trigger: bool = False,
    initial_gripper: float = -1.0,
    deadband: float = 0.2,
    random_horizons: tuple[int, ...] = (),
    rng: Random | None = None,
    monitor: SustainedMonitor | None = None,
    reaction: str = "none",
    max_reactions: int = 2,
    resample_horizon: int = 1,
    resample_steps: int = 20,
    reseed_base: int = 0,
    retreat_open_steps: int = 5,
    retreat_lift_steps: int = 10,
    retreat_dz: float = 0.5,
    trace: bool = False,
    profile: RolloutProfile | None = None,
) -> Episode:
    """Исполняет очередную команду захвата до того, как запросить новый чанк.

    Если задан monitor, на каждой смене команды захвата проверяется тревога. Реакции:
    none — только записать первую тревогу; stop — завершить эпизод; resample — сменить seed
    шума и перепланировать с горизонтом resample_horizon в течение resample_steps шагов;
    retreat — открыть захват и поднять руку (скриптовые действия), затем перепланировать.
    После реакции детектор перезапускается; не больше max_reactions реакций на эпизод."""
    if reaction not in REACTIONS:
        raise ValueError(f"Неизвестная реакция {reaction!r}; допустимо: {REACTIONS}")
    episode = Episode()
    last_gripper_closed = initial_gripper > 0
    monitor_active = monitor is not None
    if monitor is not None:
        monitor.reset()
    override_until = 0
    wall_start = perf_counter()
    observation = io.reset()
    episode.env_s = perf_counter() - wall_start

    def record(action, observation) -> None:
        if trace:
            episode.action_norms.append(round(float(np.linalg.norm(np.asarray(action)[0, :3])), 4))
            pos = io.eef_pos(observation) if hasattr(io, "eef_pos") else None
            episode.eef_xyz.append([round(v, 4) for v in pos] if pos is not None else None)

    def track_gripper(action) -> bool:
        nonlocal last_gripper_closed
        gripper = float(action[0, -1])
        if abs(gripper) > deadband:
            closed = gripper > 0
            toggled = closed != last_gripper_closed
            last_gripper_closed = closed
            return toggled
        return False

    done = False
    while not done and episode.steps < max_steps:
        limit = rng.choice(random_horizons) if rng is not None else horizon
        if episode.steps < override_until:
            limit = min(limit, resample_horizon)
        pending = False
        start = perf_counter()
        chunk = io.predict_chunk(observation)
        episode.prediction_s += perf_counter() - start
        episode.vla_calls += 1
        if profile is not None:
            profile.observe_chunk(episode.steps, io.chunk_xyz(chunk))
            samples = getattr(io, "sample_xyz", None)
            if samples is not None:
                profile.observe_samples(episode.steps, samples)
        changed = False

        for index in range(limit):
            start = perf_counter()
            action = io.action_for_env(chunk, index)
            episode.action_processing_s += perf_counter() - start
            # Последняя координата команды LIBERO: плюс закрывает захват. Смену команды отслеживаем
            # всегда (для анализа), а горизонт по ней режем только при gripper_trigger.
            toggled = track_gripper(action)
            changed = gripper_trigger and toggled

            start = perf_counter()
            observation, done, episode.success = io.step(action)
            episode.env_s += perf_counter() - start
            episode.steps += 1
            record(action, observation)
            if toggled:
                episode.gripper_toggle_steps.append(episode.steps)
                if monitor_active and monitor.update(episode.steps):
                    episode.alarm_steps.append(episode.steps)
                    if reaction == "none" or episode.reactions >= max_reactions:
                        monitor_active = False       # дальше только исполняем политику
                    else:
                        pending = True
            if profile is not None:
                profile.step_wall_s.append(perf_counter() - wall_start)
            if changed or pending or done or episode.steps == max_steps:
                break

        length = index + 1
        episode.executed_horizons.append(length)
        if changed or length == limit:
            episode.completed_horizons.append(length)
        if changed and length < limit and not (done or episode.steps == max_steps):
            episode.gripper_cuts += 1

        if pending and not done and episode.steps < max_steps:
            episode.reactions += 1
            if reaction == "stop":
                episode.stopped_early = True
                break
            if reaction == "resample":
                if hasattr(io, "reseed"):
                    io.reseed(reseed_base + 10007 * episode.reactions)
                override_until = episode.steps + resample_steps
            elif reaction == "retreat":
                z0 = io.eef_height(observation) if hasattr(io, "eef_height") else None
                total = retreat_open_steps + retreat_lift_steps
                for i in range(total):
                    if done or episode.steps >= max_steps:
                        break
                    dz = retreat_dz if i >= retreat_open_steps else 0.0
                    action = np.array([[0.0, 0.0, dz, 0.0, 0.0, 0.0, -1.0]], dtype=np.float32)
                    toggled = track_gripper(action)
                    start = perf_counter()
                    observation, done, episode.success = io.step(action)
                    episode.env_s += perf_counter() - start
                    episode.steps += 1
                    episode.scripted_steps += 1
                    record(action, observation)
                    if profile is not None:
                        profile.step_wall_s.append(perf_counter() - wall_start)
                    if toggled:
                        episode.gripper_toggle_steps.append(episode.steps)
                z1 = io.eef_height(observation) if hasattr(io, "eef_height") else None
                episode.retreat_heights.append([z0, z1])
            if monitor is not None:
                monitor.reset()

    episode.wall_s = perf_counter() - wall_start
    return episode
