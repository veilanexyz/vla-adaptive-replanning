"""Подключение петли к процессорам и симулятору LeRobot 0.6.1."""
from __future__ import annotations

from importlib import metadata
from pathlib import Path

LEROBOT_VERSION = "0.6.1"
POLICY_ID = "HuggingFaceVLA/smolvla_libero"
POLICY_REVISION = "6721902bc4d61e50a3bfdb11dfb4cb626f05d102"
SUITE = "libero_object"


PRECISIONS = ("native", "fp16", "fp32")


def set_precision(policy, precision: str) -> None:
    """native: как загружает LeRobot (VLM и expert в bfloat16, на T4 эмулируется);
    fp16: VLM и action expert в float16 (родной тип тензорных ядер T4), проекции остаются float32;
    fp32: вся политика в float32. Тот же приём, что в Efficient VLA (src/evla/loading.py)."""
    if precision == "native":
        return
    if precision == "fp16":
        policy.model.vlm_with_expert.half()
    elif precision == "fp32":
        policy.float()
    else:
        raise ValueError(f"Неизвестная точность {precision!r}; допустимо: {PRECISIONS}")


class LiberoRollout:
    def __init__(self, *, device: str, task_ids: list[int], max_steps: int | None,
                 variants: dict[str, dict] | None = None, suite: str = SUITE, samples: int = 1,
                 lazy_cameras: bool = False):
        """variants: имя -> {"precision": ..., "num_steps": ...}. По умолчанию один вариант
        "base" — чекпойнт как есть (так работает пилот 002). suite — набор LIBERO
        (libero_object, libero_spatial, libero_goal, libero_10); max_steps=None — лимит набора."""
        version = metadata.version("lerobot")
        if version != LEROBOT_VERSION:
            raise RuntimeError(f"Нужен LeRobot {LEROBOT_VERSION}, установлен {version}.")

        import torch
        from huggingface_hub import snapshot_download
        from lerobot.configs import PreTrainedConfig
        from lerobot.envs import make_env, make_env_pre_post_processors, preprocess_observation
        from lerobot.envs.configs import LiberoEnv
        from lerobot.envs.libero import get_libero_dummy_action
        from lerobot.envs.utils import NEW_ROLLOUT_OPTION
        from lerobot.policies import make_policy, make_pre_post_processors
        from lerobot.utils.constants import ACTION
        from lerobot.utils.random_utils import set_seed

        self.torch = torch
        self.device = torch.device(device)
        self.set_seed = set_seed
        self.preprocess_observation = preprocess_observation
        self.action_key = ACTION
        self.reset_options = {NEW_ROLLOUT_OPTION: True}
        self.initial_gripper = get_libero_dummy_action()[-1]
        self._warm: set[str] = set()
        self.suite = suite
        # lazy_cameras: кадры рисуются только для вызова модели, а не на каждом шаге (эксперимент 009).
        self.lazy_cameras = bool(lazy_cameras)
        self.cameras = None
        self._blank = None          # последнее наблюдение, если вместо кадров в нём заглушки
        # samples > 1: каждый вызов модели пакетом из k копий наблюдения (свой шум у каждой копии);
        # исполняется первый сэмпл, поступательные команды всех k — в sample_xyz (эксперимент 008).
        self.samples = int(samples)
        self.sample_xyz = None
        env_cfg = LiberoEnv(task=suite, task_ids=task_ids, episode_length=max_steps)
        checkpoint = Path(snapshot_download(POLICY_ID, revision=POLICY_REVISION))
        self.policies = {}
        self.variant_info = {}
        for name, spec in (variants or {"base": {}}).items():
            cfg = PreTrainedConfig.from_pretrained(checkpoint)
            cfg.pretrained_path = checkpoint
            cfg.device = str(self.device)
            if spec.get("num_steps") is not None:
                cfg.num_steps = int(spec["num_steps"])
            policy = make_policy(cfg=cfg, env_cfg=env_cfg).eval()
            set_precision(policy, spec.get("precision", "native"))
            self.policies[name] = policy
            self.variant_info[name] = {"precision": spec.get("precision", "native"),
                                       "num_steps": int(cfg.num_steps)}
        self.variant = next(iter(self.policies))
        self.policy = self.policies[self.variant]
        # Процессоры не зависят от точности и числа шагов денойзинга: общие для всех вариантов.
        self.preprocess, self.postprocess = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=checkpoint,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )
        self.env_preprocess, self.env_postprocess = make_env_pre_post_processors(
            env_cfg=env_cfg, policy_cfg=cfg,
        )
        self.envs = make_env(env_cfg, n_envs=1, use_async_envs=False)[suite]

    def configure(self, task_id: int, state_id: int, seed: int, variant: str | None = None) -> None:
        if variant is not None:
            self.variant = variant
            self.policy = self.policies[variant]
        self.env = self.envs[task_id]
        # LeRobot 0.6.1 increments init_state_id after reset and wraps it modulo the
        # number of states. Set it explicitly so resuming can't silently change pairs.
        self.base_env = self.env.envs[0].unwrapped
        if not 0 <= state_id < len(self.base_env._init_states):
            raise ValueError(f"У задачи {task_id} нет начального состояния {state_id}.")
        self.state_id = state_id
        self.seed = seed
        self.task = self.base_env.task_description
        self.max_steps = self.base_env._max_episode_steps
        if self.variant not in self._warm:
            # Прогрев каждого варианта до записи результатов (первый вызов медленнее).
            chunk = self.predict_chunk(self.reset())
            self.action_for_env(chunk, 0)
            self._warm.add(self.variant)

    def reset(self) -> dict:
        self.set_seed(self.seed)
        self.policy.reset()
        self.base_env.init_state_id = self.state_id
        # Ошибка LIBERO: список начальных свойств («ящик открыт», «плита включена») растёт при каждом сбросе и
        # сдвигает поток случайных чисел, поэтому шкаф, плита и микроволновка встают по-разному при одном seed.
        # init_state их положение не восстанавливает (найдено в 009). Очищаем список: сброс заполнит его заново.
        self.base_env._ensure_env()
        self.base_env._env.env.object_property_initializers.clear()
        observation, _ = self.env.reset(seed=[self.seed], options=self.reset_options)
        # Сброс пересоздаёт симулятор и датчики, поэтому подключаемся заново. Кадр после сброса настоящий.
        self.cameras = None
        if self.lazy_cameras:
            from .lazy_cameras import LazyCameras
            self.cameras = LazyCameras(self.base_env._env.env, list(self.base_env.camera_name))
        self._blank = None
        return observation

    def with_images(self, observation: dict) -> dict:
        """Дорисовывает кадры последнего шага, если среда вернула вместо них заглушки."""
        if self.cameras is None or self._blank is None:
            return observation
        if observation is not self._blank:
            raise RuntimeError("Кадры есть только у последнего наблюдения.")
        pixels = {self.base_env.camera_name_mapping[name]: self.cameras.render(name)[None]
                  for name in self.base_env.camera_name}
        return {**observation, "pixels": pixels}

    def predict_chunk(self, observation: dict):
        observation = self.with_images(observation)
        with self.torch.inference_mode():
            batch = self.preprocess_observation(observation)
            batch["task"] = [self.task]
            batch = self.preprocess(self.env_preprocess(batch))
            if self.samples > 1:
                batch = self._replicate(batch, self.samples)
            chunk = self.policy.predict_action_chunk(batch)
            if self.device.type == "cuda":
                self.torch.cuda.synchronize(self.device)
            if self.samples > 1:
                self.sample_xyz = chunk[:, :, :3].detach().float().cpu().numpy()
                chunk = chunk[:1]
        return chunk

    def _replicate(self, batch: dict, k: int) -> dict:
        out = {}
        for key, value in batch.items():
            if isinstance(value, self.torch.Tensor) and value.dim() > 0 and value.shape[0] == 1:
                out[key] = value.repeat(k, *([1] * (value.dim() - 1)))
            elif isinstance(value, list) and len(value) == 1:
                out[key] = value * k
            else:
                out[key] = value
        return out

    def benchmark(self, reps: int = 10) -> dict:
        """Время одного вызова при 1 и при self.samples сэмплах на текущем начальном состоянии."""
        from time import perf_counter
        observation = self.reset()
        result, keep = {}, self.samples
        try:
            for k in sorted({1, keep}):
                self.samples = k
                self.predict_chunk(observation)            # прогрев размера пакета
                start = perf_counter()
                for _ in range(reps):
                    self.predict_chunk(observation)
                result[str(k)] = (perf_counter() - start) / reps
        finally:
            self.samples = keep
            self.sample_xyz = None
        return result

    def action_for_env(self, chunk, index: int):
        with self.torch.inference_mode():
            action = self.postprocess(chunk[:, index, :])
            action = self.env_postprocess({self.action_key: action})[self.action_key]
            return action.cpu().numpy()

    @staticmethod
    def chunk_xyz(chunk):
        return chunk[0, :, :3].detach().float().cpu().numpy()

    def reseed(self, offset: int) -> None:
        """Новый seed шума политики посреди эпизода (реакция resample в 004)."""
        self.set_seed(self.seed + int(offset))

    @staticmethod
    def eef_height(observation) -> float | None:
        """Высота схвата для диагностики реакции retreat. Формат наблюдения LIBERO в LeRobot
        менялся между версиями, поэтому ищем в нескольких местах и молча возвращаем None."""
        try:
            if "agent_pos" in observation:
                return float(observation["agent_pos"][0][2])
            state = observation.get("robot_state", {})
            eef = state.get("eef", {})
            if "pos" in eef:
                return float(eef["pos"][0][2])
        except Exception:
            return None
        return None

    @staticmethod
    def eef_pos(observation) -> list[float] | None:
        """Положение схвата (x, y, z) для записи траектории в 005; None, если формат другой."""
        try:
            if "agent_pos" in observation:
                return [float(v) for v in observation["agent_pos"][0][:3]]
            eef = observation.get("robot_state", {}).get("eef", {})
            if "pos" in eef:
                return [float(v) for v in eef["pos"][0][:3]]
        except Exception:
            return None
        return None

    @staticmethod
    def eef_pose(observation):
        """Поза схвата для отвода в 009: положение (3,) и матрица поворота (3, 3) в осях контроллера.
        В отличие от eef_pos не молчит: без ориентации отвод по пути невозможен."""
        import numpy as np

        eef = observation["robot_state"]["eef"]
        return np.array(eef["pos"][0], dtype=float), np.array(eef["mat"][0], dtype=float)

    def fixtures(self) -> dict[str, list[float]]:
        """Положение неподвижных предметов сцены (шкаф, плита, микроволновка): часть модели, а не init_state."""
        env = self.base_env._env.env
        model = env.sim.model
        return {name: [round(float(v), 6) for v in model.body_pos[model.body_name2id(body.root_body)]]
                for name, body in sorted(env.fixtures_dict.items()) if hasattr(body, "root_body")}

    def action_scale(self) -> list[float]:
        """Масштаб команд контроллера (м и рад на единицу) — из самой среды, после reset."""
        return [float(v) for v in self.base_env._env.robots[0].controller.output_max]

    def step(self, action) -> tuple[dict, bool, bool]:
        observation, _, terminated, truncated, info = self.env.step(action)
        # make_env uses Gymnasium's NEXT_STEP autoreset in this release.
        done = bool(terminated[0] or truncated[0])
        success = bool(info["is_success"][0])
        if self.cameras is not None:
            self._blank = observation
        return observation, done, success

    def close(self) -> None:
        for env in self.envs.values():
            env.close()
