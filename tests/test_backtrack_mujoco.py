"""Отвод на настоящей физике: Panda и OSC_POSE из robosuite 1.4.0, как в LIBERO, но без модели и рендера.

Пропускается, если robosuite не установлен:
    pip install robosuite==1.4.0 mujoco==3.3.7 termcolor && pytest tests/test_backtrack_mujoco.py
"""
import os

import numpy as np
import pytest

from vla_replan.backtrack import POSITION_SCALE, ROTATION_SCALE, Timer, rotation_vector, run_trial


class PandaArm:
    """Случайная плавная политика с амплитудой команд как у SmolVLA; наблюдение в формате LeRobot."""

    def __init__(self, seed):
        os.environ.setdefault("MUJOCO_GL", "disable")
        suite = pytest.importorskip("robosuite")
        from robosuite.controllers import load_controller_config

        self.seed = seed
        self.env = suite.make("Lift", robots="Panda", has_renderer=False, has_offscreen_renderer=False,
                              controller_configs=load_controller_config(default_controller="OSC_POSE"),
                              use_camera_obs=False, control_freq=20, horizon=5000, ignore_done=True)

    def observe(self, raw):
        mat = self.env.robots[0].controller.ee_ori_mat
        self.last = np.array(raw["robot0_eef_pos"]), np.array(mat)
        return self.last

    def reset(self):
        np.random.seed(self.seed)
        self.env.reset()
        for _ in range(10):
            raw = self.env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))[0]
        self.start = self.observe(raw)
        rng, x, self.commands = np.random.default_rng(1000 + self.seed), np.zeros(6), []
        for step in range(600):
            x = 0.93 * x + rng.normal(size=6) * ([0.11] * 3 + [0.035] * 3)
            self.commands.append(np.r_[np.clip(x, -1, 1), 1.0 if step // 25 % 2 else -1.0])
        self.steps = 0
        return self.last

    def predict_chunk(self, observation):
        return self.steps

    def chunk_xyz(self, chunk):
        return np.array(self.commands[chunk:chunk + 50])[:, :3]

    def action_for_env(self, chunk, index):
        action = self.commands[chunk + index].copy()            # рабочая зона: команда тянет к старту
        action[:3] = np.clip(action[:3] - 2 * (self.last[0] - self.start[0]), -1, 1)
        action[3:6] = np.clip(action[3:6] + 0.4 * rotation_vector(self.start[1] @ self.last[1].T), -1, 1)
        return action[None]

    def step(self, action):
        self.steps += 1
        return self.observe(self.env.step(np.asarray(action[0], dtype=float))[0]), False, False

    def eef_pose(self, observation):
        return observation[0].copy(), observation[1].copy()


@pytest.mark.parametrize("seed", [0, 5, 9])
def test_arm_returns_along_path(seed):
    trial = run_trial(PandaArm(seed), max_steps=280, horizon=10, trigger=Timer(150), react=True)
    r = trial.retreats[0]
    assert not r["interrupted"] and r["steps"] <= 120
    assert r["error_m"] < 0.02 and r["error_rad"] < 0.1 and r["start_m"] > 3 * r["error_m"]


def test_replaying_deltas_falls_short():
    io = PandaArm(0)
    io.reset()
    poses = [io.last]
    for i in range(40):                                          # ровное движение вбок и вверх
        io.step(np.array([[0.0, 0.5, 0.3, 0.0, 0.0, 0.0, -1.0]]))
        poses.append(io.last)
    gone = np.linalg.norm(poses[-1][0] - poses[0][0])
    for new, old in zip(poses[::-1], poses[-2::-1]):
        turn = rotation_vector(old[1] @ new[1].T) / ROTATION_SCALE
        io.step(np.array([[*((old[0] - new[0]) / POSITION_SCALE), *turn, -1.0]]))
    assert np.linalg.norm(io.last[0] - poses[0][0]) > 0.5 * gone
