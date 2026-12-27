"""Запись скоростей денойзинга SmolVLA и сигнал «ускорение» (эксперимент 010).

Flow matching получает действие из шума за T шагов Эйлера: x ← x − v_t / T. Если модель уверена, путь прямой
и скорости v_t почти одинаковы; если сомневается, путь изгибается (arXiv 2607.27933):

    accel_p = p · Σ_{t=1..p−1} ‖v_t − v_{t−1}‖ / Σ_{t=0..p−1} ‖v_t‖

Скорости уже посчитаны внутри обычного вызова, их нужно только запомнить. Норма берётся по исполняемым
действиям, каждая координата делится на свой масштаб. Масштаб известен только после калибровки, поэтому
для каждого вызова хранятся суммы квадратов по координатам: из них accel считается при любом масштабе.

Теневой путь (shadow_steps) проходит от того же шума за другое число шагов после того, как действие уже
получено. Он не меняет ни действие, ни поток случайных чисел.
"""
from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter

import numpy as np

DIGITS = 6


class DenoiseProbe:
    """Перехватывает model.sample_actions и model.denoise_step одной политики SmolVLA.

    После вызова политики: paths — {число шагов: суммы квадратов}, mismatch — насколько конец записанного
    пути отличается от исполненного действия (должен быть 0), shadow_s — время теневого пути."""

    def __init__(self, policy, *, positions: int, shadow_steps: int = 0):
        config = policy.config
        if getattr(config, "compile_model", False):
            raise ValueError("torch.compile прячет шаги денойзинга: скорости записать нельзя.")
        if getattr(config, "rtc_config", None) is not None and config.rtc_config.enabled:
            raise ValueError("RTC меняет скорости денойзинга: сигнал для него не определён.")
        self.model = policy.model
        self.positions, self.shadow_steps = int(positions), int(shadow_steps)
        self.dims = int(config.action_feature.shape[0])
        self._sample, self._denoise = self.model.sample_actions, self.model.denoise_step
        self._steps: list | None = None
        self._installed = False
        self.clear()

    def clear(self) -> None:
        self.paths: dict[int, dict] = {}
        self.mismatch: float | None = None
        self.shadow_s = 0.0

    def install(self) -> None:
        self.model.sample_actions, self.model.denoise_step = self._sample_actions, self._denoise_step
        self._installed = True

    def remove(self) -> None:
        if self._installed:
            del self.model.sample_actions, self.model.denoise_step      # снова видны методы класса
            self._installed = False

    @contextmanager
    def paused(self):
        """Политика без записи: для сравнения времени и траекторий."""
        was = self._installed
        self.remove()
        try:
            yield
        finally:
            if was:
                self.install()

    def _denoise_step(self, *args, **kwargs):
        velocity = self._denoise(*args, **kwargs)
        if self._steps is not None:
            if args:
                raise RuntimeError("LeRobot изменил вызов denoise_step: ожидались именованные аргументы.")
            self._steps.append((kwargs, velocity))
        return velocity

    def _sample_actions(self, *args, **kwargs):
        self.clear()
        self._steps = []
        try:
            actions = self._sample(*args, **kwargs)
            steps = self._steps
        finally:
            self._steps = None
        if not steps:
            raise RuntimeError("Ни одного шага денойзинга не записано.")
        condition, noise = steps[0][0], steps[0][0]["x_t"]
        end, record = self._summarize(noise, [velocity for _, velocity in steps])
        self.paths[len(steps)] = record
        self.mismatch = float((end - actions).abs().max())
        if self.shadow_steps and self.shadow_steps != len(steps):
            start = perf_counter()
            velocities = self._shadow(noise, condition)
            _, self.paths[self.shadow_steps] = self._summarize(noise, velocities)
            self.shadow_s = perf_counter() - start
        return actions

    def _shadow(self, noise, condition: dict) -> list:
        """Тот же цикл Эйлера, что euler_integrate в LeRobot, от того же шума и с тем же кэшем картинки."""
        import torch

        fixed = {k: v for k, v in condition.items() if k not in ("x_t", "timestep")}
        x, velocities, dt = noise, [], -1.0 / self.shadow_steps
        for step in range(self.shadow_steps):
            time = torch.tensor(1.0 + step * dt, dtype=torch.float32, device=noise.device).expand(noise.shape[0])
            velocities.append(self._denoise(x_t=x, timestep=time, **fixed))
            x = x + dt * velocities[-1]
        return velocities

    def _summarize(self, noise, velocities: list) -> tuple:
        """Конец пути и суммы по исполняемым действиям для каждой координаты (одним переносом с видеокарты)."""
        import torch

        x, points, dt = noise, [noise], -1.0 / len(velocities)
        for velocity in velocities:
            x = x + dt * velocity
            points.append(x)
        part = (0, slice(None, self.positions), slice(None, self.dims))
        v = torch.stack([velocity[part] for velocity in velocities]).double()       # [T, действия, координаты]
        path = torch.stack([point[part] for point in points]).double()
        packed = torch.cat([(v ** 2).sum(1), ((v[1:] - v[:-1]) ** 2).sum(1),
                            path.sum((0, 1))[None], (path ** 2).sum((0, 1))[None]]).cpu().numpy()
        steps = len(velocities)
        return x, dict(speed=packed[:steps], change=packed[steps:-2], sum=packed[-2], square=packed[-1],
                       points=int(path.shape[0] * path.shape[1]))


def to_json(record: dict) -> dict:
    """Суммы одного вызова в виде, пригодном для JSON (6 значащих цифр)."""
    def short(values):
        return [[float(f"{v:.{DIGITS}g}") for v in row] for row in np.atleast_2d(values)]
    return dict(speed=short(record["speed"]), change=short(record["change"]), sum=short(record["sum"])[0],
                square=short(record["square"])[0], points=record["points"])


def path_scale(records: list[dict]) -> np.ndarray:
    """Масштаб координат: стандартное отклонение точек пути (от шума до действия) по всем вызовам."""
    n = sum(r["points"] for r in records)
    mean = np.sum([r["sum"] for r in records], axis=0) / n
    variance = np.sum([r["square"] for r in records], axis=0) / n - mean ** 2
    scale = np.sqrt(np.maximum(variance, 0))
    return np.where(scale < 1e-6, 1.0, scale)


def accel(record: dict, prefix: int, scale: np.ndarray, dims: slice = slice(None)) -> float:
    """accel_p по первым prefix шагам денойзинга; dims — какие координаты учитывать."""
    weight = 1 / np.asarray(scale, dtype=float)[dims] ** 2
    speed = np.sqrt(np.asarray(record["speed"], dtype=float)[:, dims] @ weight)
    change = np.sqrt(np.asarray(record["change"], dtype=float)[:, dims] @ weight)
    if not 2 <= prefix <= len(speed):
        raise ValueError(f"prefix={prefix}: нужно от 2 до {len(speed)}")
    return float(prefix * change[:prefix - 1].sum() / speed[:prefix].sum())
