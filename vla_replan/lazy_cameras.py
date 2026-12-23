"""Кадры камер LIBERO по требованию (эксперимент 009).

robosuite рисует обе камеры на каждом шаге среды, а политика с горизонтом 10 видит один кадр из десяти.
На Kaggle рисует процессор (llvmpipe), и это около 90% времени шага. Здесь датчик камеры вместо кадра снимает
полную копию состояния MuJoCo в тот же момент, когда рисовался бы кадр, а сам кадр рисуется из копии,
только если его попросили. Физика, момент съёмки и пиксели те же, что без этого модуля.
"""
from __future__ import annotations

from copy import copy

import numpy as np

COLORS = ("site_rgba", "geom_rgba", "mat_rgba")      # LIBERO включает и гасит метки, например конфорку


class LazyCameras:
    """env — среда robosuite после сброса; names — имена датчиков камер, например agentview_image."""

    def __init__(self, env, names: list[str]):
        from robosuite.utils.observables import sensor

        self.sim = env.sim
        self.model = env.sim.model._model
        self.data = None
        self.colors: dict[str, np.ndarray] = {}
        self.sensors = {name: env._observables[name]._sensor for name in names}
        for index, name in enumerate(names):
            blank = np.zeros_like(env._observables[name].obs)

            @sensor(modality="image")
            def capture(obs_cache, blank=blank, first=index == 0):
                if first:                              # все камеры снимаются на одном и том же подшаге
                    self.capture()
                return blank

            env._observables[name].set_sensor(capture)

    def capture(self) -> None:
        self.data = copy(self.sim.data._data)          # MjData.__copy__ копирует всё состояние
        self.colors = {name: getattr(self.model, name).copy() for name in COLORS}

    def render(self, name: str) -> np.ndarray:
        """Кадр камеры name на момент последней съёмки."""
        live_data = self.sim.data._data
        live_colors = {key: getattr(self.model, key).copy() for key in COLORS}
        try:
            self.sim.data._data = self.data
            for key, value in self.colors.items():
                getattr(self.model, key)[:] = value
            return np.array(self.sensors[name]({}))
        finally:
            self.sim.data._data = live_data
            for key, value in live_colors.items():
                getattr(self.model, key)[:] = value
