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
) -> Episode:
    """Исполняет очередную команду захвата до того, как запросить новый чанк."""
    episode = Episode()
    last_gripper_closed = initial_gripper > 0
    wall_start = perf_counter()
    observation = io.reset()
    episode.env_s = perf_counter() - wall_start

    done = False
    while not done and episode.steps < max_steps:
        limit = rng.choice(random_horizons) if rng is not None else horizon
        start = perf_counter()
        chunk = io.predict_chunk(observation)
        episode.prediction_s += perf_counter() - start
        episode.vla_calls += 1
        changed = False

        for index in range(limit):
            start = perf_counter()
            action = io.action_for_env(chunk, index)
            episode.action_processing_s += perf_counter() - start
            # Последняя координата команды LIBERO: плюс закрывает захват. Смену команды отслеживаем
            # всегда (для анализа), а горизонт по ней режем только при gripper_trigger.
            gripper = float(action[0, -1])
            toggled = False
            if abs(gripper) > deadband:
                closed = gripper > 0
                toggled = closed != last_gripper_closed
                last_gripper_closed = closed
            changed = gripper_trigger and toggled

            start = perf_counter()
            observation, done, episode.success = io.step(action)
            episode.env_s += perf_counter() - start
            episode.steps += 1
            if toggled:
                episode.gripper_toggle_steps.append(episode.steps)
            if changed or done or episode.steps == max_steps:
                break

        length = index + 1
        episode.executed_horizons.append(length)
        if changed or length == limit:
            episode.completed_horizons.append(length)
        if changed and length < limit and not (done or episode.steps == max_steps):
            episode.gripper_cuts += 1

    episode.wall_s = perf_counter() - wall_start
    return episode
