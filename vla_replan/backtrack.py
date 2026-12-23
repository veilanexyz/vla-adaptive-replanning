"""Длинный откат по пройденному пути (эксперимент 009): триггеры, отвод руки и петля.

Идея отката — из Backtrack (arXiv 2610.32941): при тревоге рука возвращается по своему же пути, и политика
пробует снова. Там триггер — обученная голова, здесь — замороженные сигналы 005–008 или простой таймер.

Отвод — слежение по записанным позам, а не проигрыш пройденных смещений. Контроллер OSC_POSE каждый шаг
отсчитывает цель от текущей позы и за шаг среды проходит лишь около четверти команды (медиана 0.24 на Long
в 008). Поэтому смещение, поданное обратно как команда, вернуло бы руку только на четверть пути.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from .detector import STALL
from .loop import RolloutProfile, SustainedMonitor

# Масштаб команды OSC_POSE в robosuite 1.4.0 (controllers/config/osc_pose.json, output_max).
POSITION_SCALE = 0.05
ROTATION_SCALE = 0.5
DEPTH = 100            # на сколько шагов политики назад вернуть руку (s = 100 в Backtrack)
COOLDOWN = 100         # столько шагов после отката тревоги не вызывают новый откат (cd = 100 там же)
MAX_RETREATS = 3       # K = 3 там же
SETTLE = 20            # запас шагов, чтобы догнать конечную позу
TOLERANCE = 0.01       # м: дошли до точки возврата
SIGNALS = ("chatter", "stall", "drift")


class Monitor:
    """Онлайн-версия замороженных сигналов. Причинная: использует только прошлые шаги.

    chatter — sustained(gap, duration); stall — detector.STALL; drift — две соседние оценки расхождения
    чанков не ниже порога. Тревогу вызывают только сигналы из signals, расхождение пишется всегда."""

    def __init__(self, signals: tuple[str, ...], *, gap: int, duration: int, drift_threshold: float, horizon: int):
        unknown = set(signals) - set(SIGNALS)
        if unknown:
            raise ValueError(f"Неизвестные сигналы {sorted(unknown)}; допустимо: {SIGNALS}")
        self.signals, self.horizon, self.drift_threshold = tuple(signals), horizon, drift_threshold
        self.chatter = SustainedMonitor(gap, duration)
        self.chunk_drift: list[tuple[int, float]] = []
        self.reset(0)

    def reset(self, step: int) -> None:
        self.chatter.reset()
        self.positions: deque = deque(maxlen=STALL["window"] + 1)
        self.still = 0
        self.profile = RolloutProfile(overlap_steps=self.horizon)

    def on_chunk(self, step: int, xyz: np.ndarray) -> str | None:
        scores = self.profile.chunk_drift
        known = len(scores)
        self.profile.observe_chunk(step, xyz)
        if len(scores) == known:
            return None
        self.chunk_drift.append(scores[-1])
        if "drift" not in self.signals or len(scores) < 2 or step - scores[-2][0] != self.horizon:
            return None
        return "drift" if min(scores[-2][1], scores[-1][1]) >= self.drift_threshold else None

    def on_step(self, step: int, toggled: bool, position: list[float] | None) -> str | None:
        chatter = toggled and self.chatter.update(step)
        self.positions.append(position)
        old = self.positions[0]
        if len(self.positions) <= STALL["window"] or old is None or position is None:
            self.still = 0
        else:
            moved = sum((a - b) ** 2 for a, b in zip(position, old)) ** 0.5
            self.still = self.still + 1 if moved < STALL["eps"] else 0
        if chatter and "chatter" in self.signals:
            return "chatter"
        return "stall" if self.still >= STALL["min_run"] and "stall" in self.signals else None


class Timer:
    """Тайм-аут как триггер: срабатывает, если попытка идёт timeout шагов. После отката отсчёт заново."""

    def __init__(self, timeout: int):
        self.timeout = timeout
        self.reset(0)

    def reset(self, step: int) -> None:
        self.start = step

    def on_chunk(self, step: int, xyz: np.ndarray) -> str | None:
        return None

    def on_step(self, step: int, toggled: bool, position: list[float] | None) -> str | None:
        return "timer" if step - self.start >= self.timeout else None


class Forced(Timer):
    """Тревога один раз на заданном шаге: проверяет отвод в коротком прогоне smoke."""

    def on_step(self, step: int, toggled: bool, position: list[float] | None) -> str | None:
        return "forced" if step == self.timeout else None


@dataclass
class Waypoint:
    position: np.ndarray      # (3,)
    rotation: np.ndarray      # (3, 3)
    gripper: float            # команда захвата, с которой рука пришла в эту позу


@dataclass
class Trial:
    success: bool = False
    steps: int = 0
    vla_calls: int = 0
    scripted_steps: int = 0
    prediction_s: float = 0.0
    env_s: float = 0.0
    wall_s: float = 0.0
    # [шаг, сигнал]: без реакции — только первая тревога, с реакцией — тревоги, вызвавшие откат.
    alarms: list[list] = field(default_factory=list)
    retreats: list[dict] = field(default_factory=list)
    gripper_toggle_steps: list[int] = field(default_factory=list)   # только шаги политики
    eef_xyz: list[list[float]] = field(default_factory=list)        # все шаги, включая отвод
    chunk_drift: list[tuple[int, float]] = field(default_factory=list)


def rotation_vector(matrix: np.ndarray) -> np.ndarray:
    """Матрица поворота -> ось × угол."""
    axis = np.array([matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]])
    sine, cosine = np.linalg.norm(axis) / 2, (np.trace(matrix) - 1) / 2
    angle = np.arctan2(sine, cosine)
    if sine > 1e-6:
        return axis / (2 * sine) * angle
    if cosine > 0:
        return axis / 2
    # Поворот на 180°: ось — собственный вектор с собственным значением 1.
    symmetric = (matrix + np.eye(3)) / 2
    column = symmetric[:, int(np.argmax(np.diag(symmetric)))]
    return column / np.linalg.norm(column) * angle


def tracking_action(target: Waypoint, position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Команда среды, цель которой — поза target; длинные смещения обрезаются до допустимых."""
    move = np.clip((target.position - position) / POSITION_SCALE, -1, 1)
    turn = np.clip(rotation_vector(target.rotation @ rotation.T) / ROTATION_SCALE, -1, 1)
    return np.array([[*move, *turn, target.gripper]], dtype=np.float32)


def run_trial(io, *, max_steps: int, horizon: int, trigger, react: bool, initial_gripper: float = -1.0,
              deadband: float = 0.2, depth: int = DEPTH, cooldown: int = COOLDOWN,
              max_retreats: int = MAX_RETREATS) -> Trial:
    """Один эпизод. react=False — политика без вмешательства, первая тревога только записывается.
    react=True — на тревоге рука проходит записанный путь на depth шагов назад, затем управляет политика.

    Команды захвата при отводе повторяются в обратном порядке. Шаги отвода входят в max_steps, в буфер пути
    не попадают. До первого отката траектория та же, что без реакции."""
    trial = Trial()
    closed = initial_gripper > 0
    trigger.reset(0)
    started = perf_counter()
    observation = io.reset()
    trial.env_s = perf_counter() - started
    position, rotation = io.eef_pose(observation)
    path = [Waypoint(position, rotation, float(initial_gripper))]
    quiet_until = 0
    done = False

    def advance(action: np.ndarray) -> None:
        nonlocal observation, done, position, rotation
        start = perf_counter()
        observation, done, success = io.step(action)
        trial.success = bool(success)
        trial.env_s += perf_counter() - start
        trial.steps += 1
        position, rotation = io.eef_pose(observation)
        trial.eef_xyz.append([round(float(v), 4) for v in position])

    def toggle(command: float) -> bool:
        nonlocal closed
        if abs(command) <= deadband or (command > 0) == closed:
            return False
        closed = command > 0
        return True

    def accept(signal: str | None) -> bool:
        """Записывает тревогу и решает, нужен ли откат сейчас."""
        if signal is None:
            return False
        if not react:
            if not trial.alarms:
                trial.alarms.append([trial.steps, signal])
            return False
        if trial.steps < quiet_until or len(trial.retreats) >= max_retreats:
            return False
        trial.alarms.append([trial.steps, signal])
        return True

    def retreat(signal: str) -> None:
        index = len(path) - 1
        goal = max(0, index - depth)
        target = path[goal]
        record = dict(step=trial.steps, signal=signal, depth=index - goal,
                      start_m=float(np.linalg.norm(target.position - position)))
        used, budget, reached = 0, index - goal + SETTLE, False
        while not done and trial.steps < max_steps and used < budget:
            index = max(goal, index - 1)
            action = tracking_action(path[index], position, rotation)
            toggle(float(action[0, -1]))
            advance(action)
            used += 1
            if index == goal and np.linalg.norm(target.position - position) < TOLERANCE:
                reached = True
                break
        trial.scripted_steps += used
        record.update(steps=used, error_m=float(np.linalg.norm(target.position - position)),
                      error_rad=float(np.linalg.norm(rotation_vector(target.rotation @ rotation.T))),
                      # Отвод оборван концом эпизода: по нему нельзя судить о точности возврата.
                      interrupted=bool(not reached and used < budget))
        trial.retreats.append(record)
        del path[goal + 1:]

    while not done and trial.steps < max_steps:
        start = perf_counter()
        chunk = io.predict_chunk(observation)
        trial.prediction_s += perf_counter() - start
        trial.vla_calls += 1
        signal = trigger.on_chunk(trial.steps, io.chunk_xyz(chunk))
        pending = accept(signal)
        for index in range(0 if pending else horizon):
            action = io.action_for_env(chunk, index)
            toggled = toggle(float(action[0, -1]))
            advance(action)
            path.append(Waypoint(position, rotation, float(action[0, -1])))
            if toggled:
                trial.gripper_toggle_steps.append(trial.steps)
            signal = trigger.on_step(trial.steps, toggled, trial.eef_xyz[-1])
            if done or trial.steps == max_steps:
                break
            pending = accept(signal)
            if pending:
                break
        if pending:
            retreat(signal)
            trigger.reset(trial.steps)
            quiet_until = trial.steps + cooldown

    trial.chunk_drift = list(getattr(trigger, "chunk_drift", []))
    trial.wall_s = perf_counter() - started
    return trial
