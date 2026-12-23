"""Кадры по требованию совпадают с обычными пиксель в пиксель, физика не меняется.

Нужны robosuite 1.4.0 и EGL, иначе тест пропускается (как установить — в test_backtrack_mujoco.py).
"""
import os

import numpy as np
import pytest

CAMERAS = ["agentview_image", "robot0_eye_in_hand_image"]


@pytest.fixture(scope="module")
def make():
    if os.environ.get("MUJOCO_GL") != "egl":
        pytest.skip("запустите с MUJOCO_GL=egl PYOPENGL_PLATFORM=egl")
    suite = pytest.importorskip("robosuite")
    from robosuite.controllers import load_controller_config

    def build(name):
        np.random.seed(3)
        env = suite.make(name, robots="Panda", controller_configs=load_controller_config(default_controller="OSC_POSE"),
                         has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True, control_freq=20,
                         camera_names=["agentview", "robot0_eye_in_hand"], camera_heights=256, camera_widths=256)
        env.reset()
        return env
    return build


@pytest.mark.parametrize("name", ["PickPlace", "Door"])
def test_images_and_physics_are_identical(make, name):
    from vla_replan.lazy_cameras import LazyCameras

    usual, fast = make(name), make(name)
    cameras = LazyCameras(fast, CAMERAS)
    rng = np.random.default_rng(0)
    compared = 0
    for step in range(1, 61):
        action = np.r_[rng.uniform(-1, 1, 6), 1.0 if step // 15 % 2 else -1.0]
        a, b = usual.step(action)[0], fast.step(action)[0]
        for env in (usual, fast):                                # как метка конфорки: гаснет после съёмки кадра
            if step % 20 == 0:
                env.sim.model.site_rgba[:, 3] = 1 - env.sim.model.site_rgba[:, 3]
        assert np.array_equal(usual.sim.data.qpos, fast.sim.data.qpos)
        assert all(np.array_equal(a[k], b[k]) for k in a if k not in CAMERAS)
        assert all(b[k].shape == a[k].shape and b[k].dtype == a[k].dtype and not b[k].any() for k in CAMERAS)
        if step % 10 == 0 or step in (37, 38):
            colors = fast.sim.model.site_rgba.copy()
            for camera in CAMERAS:
                assert np.array_equal(cameras.render(camera), a[camera])
                compared += 1
            assert np.array_equal(fast.sim.model.site_rgba, colors)
    assert compared == 16
