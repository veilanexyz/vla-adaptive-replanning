"""Проверки отката и триггеров 009 без модели и симулятора."""
import numpy as np
import pytest

from vla_replan.backtrack import (POSITION_SCALE, ROTATION_SCALE, Forced, Monitor, Timer, Waypoint,
                                  rotation_vector, run_trial, tracking_action)
from vla_replan.detector import STALL, alarm_step, stall_run
from vla_replan.exp007 import sustained_drift
from vla_replan.loop import SustainedMonitor, run_episode


def turn(axis, angle):
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


class Arm:
    """Рука, которая за шаг проходит четверть команды — как OSC_POSE в LIBERO.

    plan(step) -> 7 чисел команды политики; success_at — шаг политики, на котором задача решена."""
    initial_gripper = -1.0

    def __init__(self, plan, *, follow=0.25, success_at=None):
        self.plan, self.follow, self.success_at = plan, follow, success_at

    def reset(self):
        self.position, self.rotation = np.array([0.1, 0.2, 0.9]), turn([1, 0, 0], np.pi)
        self.policy_steps, self.sent = 0, []
        self.start = self.position.copy()
        return {}

    def predict_chunk(self, observation):
        return self.policy_steps

    def chunk_xyz(self, chunk):
        return np.array([self.plan(chunk + i)[:3] for i in range(50)], dtype=np.float64)

    def action_for_env(self, chunk, index):
        self.policy_steps = chunk + index + 1
        return np.array([self.plan(chunk + index)], dtype=np.float32)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float)[0], -1, 1)
        self.sent.append(a)
        self.position = self.position + self.follow * POSITION_SCALE * a[:3]
        angle = np.linalg.norm(a[3:6])
        if angle > 0:
            self.rotation = turn(a[3:6], self.follow * ROTATION_SCALE * angle) @ self.rotation
        done = self.success_at is not None and len(self.sent) >= self.success_at
        return {}, done, done

    def eef_pose(self, observation):
        return self.position.copy(), self.rotation.copy()

    def eef_pos(self, observation):
        return self.position.tolist()


def wander(step):
    return [0.6 * np.cos(step / 15), 0.5 * np.sin(step / 11), 0.3 * np.cos(step / 7),
            0.2 * np.sin(step / 9), 0.1, 0.2 * np.cos(step / 13), 1.0 if step >= 40 else -1.0]


@pytest.mark.parametrize("angle", [0.0, 1e-9, 0.3, 2.0, np.pi - 1e-4, np.pi])
def test_rotation_vector(angle):
    axis = np.array([1.0, -2.0, 0.5]) / np.linalg.norm([1.0, -2.0, 0.5])
    vector = rotation_vector(turn(axis, angle))
    assert np.linalg.norm(vector) == pytest.approx(angle, abs=1e-6)
    assert np.allclose(turn(vector, np.linalg.norm(vector)) if angle > 1e-6 else np.eye(3), turn(axis, angle),
                       atol=1e-5)


def test_tracking_action_is_clipped_and_scaled():
    here = np.zeros(3)
    a = tracking_action(Waypoint(np.array([0.01, 1.0, 0.0]), turn([0, 0, 1], 0.1), -0.9), here, np.eye(3))
    assert a.shape == (1, 7) and a.dtype == np.float32
    assert np.allclose(a[0], [0.2, 1.0, 0.0, 0.0, 0.0, 0.2, -0.9], atol=1e-6)


def test_retreat_returns_arm_along_path():
    io = Arm(wander)
    trial = run_trial(io, max_steps=300, horizon=10, trigger=Forced(150), react=True)
    (r,) = trial.retreats
    assert (r["step"], r["signal"], r["depth"], r["interrupted"]) == (150, "forced", 100, False)
    assert r["start_m"] > 0.05 and r["error_m"] < 0.01 and r["error_rad"] < 0.1
    assert 100 <= r["steps"] <= 120 and trial.scripted_steps == r["steps"]
    # Рука идёт по пройденному пути, а не напрямую: отклонение от записанных точек мало.
    walked, back = np.array(trial.eef_xyz[50:150]), np.array(trial.eef_xyz[150:150 + r["steps"]])
    assert max(np.linalg.norm(walked - p, axis=1).min() for p in back) < 0.03
    assert trial.steps == 300 and len(trial.eef_xyz) == 300


def test_replaying_deltas_would_not_return():
    """Почему слежение: проигрыш пройденных смещений возвращает лишь на долю пути."""
    io = Arm(lambda step: [0.8, 0, 0, 0, 0, 0, -1.0])
    io.reset()
    points = [io.position]
    for i in range(100):
        io.step(io.action_for_env(i, 0))
        points.append(io.position)
    for new, old in zip(points[::-1], points[-2::-1]):
        io.step(np.array([[*((old - new) / POSITION_SCALE), 0, 0, 0, -1.0]]))
    gone = np.linalg.norm(points[-1] - points[0])
    assert np.linalg.norm(io.position - points[0]) == pytest.approx(0.75 * gone, rel=0.01)


def test_gripper_commands_are_replayed_backwards():
    io = Arm(wander)
    trial = run_trial(io, max_steps=300, horizon=10, trigger=Forced(110), react=True)
    r = trial.retreats[0]
    commands = [a[-1] for a in io.sent[110:110 + r["steps"]]]
    # Захват закрылся на шаге 41. На пути назад закрыт до поз шага 41 и открыт раньше них.
    assert commands[:69] == [1.0] * 69 and set(commands[69:]) == {-1.0}
    assert trial.gripper_toggle_steps[0] == 41
    assert all(not 110 < t <= 110 + r["steps"] for t in trial.gripper_toggle_steps)


def test_short_path_returns_to_start():
    io = Arm(wander)
    trial = run_trial(io, max_steps=120, horizon=10, trigger=Forced(30), react=True)
    assert trial.retreats[0]["depth"] == 30
    end = trial.retreats[0]["steps"] + 30
    assert np.linalg.norm(np.array(trial.eef_xyz[end - 1]) - io.start) < 0.011


def test_without_reaction_matches_old_loop():
    a, b = Arm(wander), Arm(wander)
    trial = run_trial(a, max_steps=123, horizon=10, trigger=Forced(50), react=False)
    old = run_episode(b, max_steps=123, horizon=10, trace=True)
    assert np.array_equal(a.sent, b.sent)
    assert trial.eef_xyz == old.eef_xyz and trial.vla_calls == old.vla_calls == 13
    assert trial.gripper_toggle_steps == old.gripper_toggle_steps
    assert trial.alarms == [[50, "forced"]] and trial.retreats == []


def test_prefix_is_identical_until_alarm():
    none = run_trial(Arm(wander), max_steps=260, horizon=10, trigger=Forced(133), react=False)
    alarm = run_trial(Arm(wander), max_steps=260, horizon=10, trigger=Forced(133), react=True)
    assert none.eef_xyz[:133] == alarm.eef_xyz[:133] and none.eef_xyz[133:] != alarm.eef_xyz[133:]
    assert none.alarms == alarm.alarms == [[133, "forced"]]


def test_success_stops_and_beats_alarm():
    done = run_trial(Arm(wander, success_at=50), max_steps=300, horizon=10, trigger=Forced(50), react=True)
    assert done.success and done.steps == 50 and done.alarms == [] and done.retreats == []
    # Успех или лимит во время отвода обрывают его.
    during = run_trial(Arm(wander, success_at=60), max_steps=300, horizon=10, trigger=Forced(50), react=True)
    assert during.success and during.steps == 60 and during.retreats[0]["interrupted"]
    limit = run_trial(Arm(wander), max_steps=70, horizon=10, trigger=Forced(50), react=True)
    assert not limit.success and limit.steps == 70 and limit.retreats[0]["interrupted"]


class Always(Timer):
    def on_step(self, step, toggled, position):
        return "always"


def test_cooldown_and_cap():
    trial = run_trial(Arm(wander), max_steps=2000, horizon=10, trigger=Always(0), react=True, depth=20, cooldown=50,
                      max_retreats=3)
    assert len(trial.retreats) == 3
    for first, second in zip(trial.retreats, trial.retreats[1:]):
        assert second["step"] - (first["step"] + first["steps"]) == 50
    assert trial.alarms == [[r["step"], "always"] for r in trial.retreats]


def test_timer_restarts_after_retreat():
    trial = run_trial(Arm(wander), max_steps=700, horizon=10, trigger=Timer(200), react=True)
    a, b = trial.retreats[:2]
    assert a["step"] == 200 and b["step"] == 200 + a["steps"] + 200


def feed(monitor, toggles, positions, chunks):
    """Прогоняет записанный эпизод через монитор, как это делает run_trial. Первая тревога каждого сигнала."""
    first = None
    for step in range(len(positions)):
        if step in chunks:
            signal = monitor.on_chunk(step, chunks[step])
            first = first or (signal and (step, signal))
        signal = monitor.on_step(step + 1, step + 1 in toggles, positions[step])
        first = first or (signal and (step + 1, signal))
    return first


@pytest.mark.parametrize("seed", range(12))
def test_online_monitor_equals_offline_rules(seed):
    rng = np.random.default_rng(seed)
    n = 400
    toggles = sorted(rng.choice(np.arange(1, n), size=40, replace=False).tolist())
    speed = np.where((np.arange(n) // 90) % 2 == seed % 2, 0.004, 0.0001)[:, None]
    positions = np.cumsum(rng.normal(size=(n, 3)) * speed, axis=0).round(4).tolist()
    chunks = {s: rng.normal(size=(50, 3)) * (0.9 if seed % 3 else 0.6) for s in range(0, n, 10)}
    options = dict(gap=30, duration=80, drift_threshold=1.5, horizon=10)
    chatter = alarm_step(toggles, "sustained", {"G": 30, "D": 80})
    stall = stall_run(positions, STALL["window"], STALL["eps"], STALL["min_run"])[1]
    probe = Monitor((), **options)
    assert feed(probe, set(toggles), positions, chunks) is None
    drift = next((s for s, v in sustained_drift(probe.chunk_drift) if v >= 1.5), None)
    expected = {"chatter": chatter, "stall": stall, "drift": drift}
    for name, step in expected.items():
        found = feed(Monitor((name,), **options), set(toggles), positions, chunks)
        assert found == (None if step is None else (step, name))
    both = [s for s in expected.values() if s is not None]
    found = feed(Monitor(tuple(expected), **options), set(toggles), positions, chunks)
    assert (found and found[0]) == (min(both) if both else None)


def test_monitor_reset_forgets_history():
    monitor = Monitor(("chatter", "stall", "drift"), gap=30, duration=80, drift_threshold=0.1, horizon=10)
    apart = [np.full((50, 3), v) for v in (0.0, 1.0, 0.0, 1.0)]
    assert monitor.on_chunk(0, apart[0]) is None and monitor.on_chunk(10, apart[1]) is None
    monitor.reset(15)
    assert monitor.on_chunk(15, apart[2]) is None and monitor.on_chunk(25, apart[3]) is None
    assert monitor.on_chunk(35, apart[0]) == "drift"
    assert [s for s, _ in monitor.chunk_drift] == [10, 25, 35]
    for step in range(1, 60):
        assert monitor.on_step(step, False, [0.0, 0.0, 0.0]) is None
    monitor.reset(60)
    assert monitor.on_step(60, False, [0.0, 0.0, 0.0]) is None
    with pytest.raises(ValueError):
        Monitor(("unknown",), gap=30, duration=80, drift_threshold=1.0, horizon=10)


def test_chatter_matches_loop_monitor():
    reference = SustainedMonitor(30, 80)
    monitor = Monitor(("chatter",), gap=30, duration=80, drift_threshold=1.0, horizon=10)
    for step in range(1, 200):
        toggled = step % 20 == 0
        assert (monitor.on_step(step, toggled, None) == "chatter") == (toggled and reference.update(step))
