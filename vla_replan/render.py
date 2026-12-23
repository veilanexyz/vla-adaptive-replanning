"""Выбор бэкенда рендеринга MuJoCo для headless-машин (Kaggle, Colab)."""
from __future__ import annotations

import os
import platform
import subprocess
import sys

_TEST = (
    "import mujoco;"
    "m=mujoco.MjModel.from_xml_string(\"<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>\");"
    "d=mujoco.MjData(m);mujoco.mj_forward(m,d);"
    "r=mujoco.Renderer(m,64,64);r.update_scene(d);print(r.render().shape)"
)


def try_backend(backend: str) -> tuple[bool, str]:
    """Проверяет бэкенд в отдельном процессе: MuJoCo выбирает его один раз при импорте."""
    env = dict(os.environ, MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend)
    res = subprocess.run([sys.executable, "-c", _TEST], env=env, capture_output=True, text=True)
    return res.returncode == 0, (res.stdout + res.stderr).strip()[-300:]


def pick_render_env(prefer: tuple[str, ...] = ("egl", "osmesa"), verbose: bool = True) -> dict[str, str]:
    """Возвращает переменные окружения для рабочего бэкенда.

    На macOS возвращает {} (MuJoCo сам использует встроенный бэкенд).
    EGL может рендерить на GPU, OSMesa — только на CPU. На Kaggle EGL даёт одно устройство — программный llvmpipe,
    то есть рисует тоже процессор (проверено в smoke 009). См. lazy_cameras.py.
    """
    if platform.system() != "Linux":
        return {}
    for backend in prefer:
        ok, msg = try_backend(backend)
        if verbose:
            print(f"[render] {backend}: {'OK' if ok else 'FAIL'} | {msg}")
        if ok:
            if backend != "egl" and verbose:
                print("[render] ВНИМАНИЕ: EGL недоступен, симуляция будет заметно медленнее.")
            return {"MUJOCO_GL": backend, "PYOPENGL_PLATFORM": backend}
    raise RuntimeError("Ни один бэкенд рендеринга не работает: проверьте libegl1 / libosmesa6.")


if __name__ == "__main__":
    print(pick_render_env())
