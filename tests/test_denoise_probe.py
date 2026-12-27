"""Проверки записи скоростей денойзинга на маленькой модели с тем же интерфейсом, что у SmolVLA в LeRobot 0.6.1."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vla_replan.denoise_probe import DenoiseProbe, accel, path_scale, to_json  # noqa: E402

POSITIONS, DIMS = 10, 7


class Cache:
    """Кэш картинки: шаг денойзинга дописывает в него своё и обязан обрезать обратно."""

    def __init__(self):
        self.length = 5

    def crop(self, length):
        self.length = length


class Model(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        torch.manual_seed(7)
        self.layer = torch.nn.Linear(33, 32)
        self.denoise_calls = 0

    def sample_actions(self, state, noise=None):
        if noise is None:
            noise = torch.normal(0.0, 1.0, (1, 50, 32))
        cache, x, dt = Cache(), noise, -1.0 / self.config.num_steps
        for step in range(self.config.num_steps):
            time = torch.tensor(1.0 + step * dt, dtype=torch.float32).expand(1)
            x = x + dt * self.denoise_step(x_t=x, prefix_pad_masks=state, past_key_values=cache, timestep=time)
        return x

    def denoise_step(self, prefix_pad_masks, past_key_values, x_t, timestep):
        assert past_key_values.length == 5, "кэш не восстановлен"
        past_key_values.length += 50
        self.denoise_calls += 1
        out = self.layer(torch.cat([x_t, timestep.expand(1, 50, 1)], -1)).tanh() + prefix_pad_masks
        past_key_values.crop(5)
        return out


def make_policy(num_steps=3, **extra):
    config = SimpleNamespace(num_steps=num_steps, action_feature=SimpleNamespace(shape=(DIMS,)), **extra)
    return SimpleNamespace(config=config, model=Model(config))


def call(policy, seed):
    torch.manual_seed(seed)
    actions = policy.model.sample_actions(torch.tensor(0.1))
    return actions, torch.rand(3)            # второе — состояние генератора случайных чисел после вызова


def raw_path(policy, seed, steps):
    """Точки пути и скорости независимым циклом: [T+1, 50, 32], [T, 50, 32]."""
    torch.manual_seed(seed)
    x, points, speeds = torch.normal(0.0, 1.0, (1, 50, 32)), [], []
    points.append(x)
    for step in range(steps):
        v = policy.model.denoise_step(x_t=x, prefix_pad_masks=torch.tensor(0.1), past_key_values=Cache(),
                                      timestep=torch.tensor(1.0 - step / steps).expand(1))
        speeds.append(v)
        x = x - v / steps
        points.append(x)
    return torch.cat(points).detach().numpy(), torch.cat(speeds).detach().numpy()


def test_recording_does_not_change_action_or_random_stream():
    policy = make_policy()
    with torch.inference_mode():
        usual = [call(policy, seed) for seed in range(3)]
        probe = DenoiseProbe(policy, positions=POSITIONS, shadow_steps=10)
        probe.install()
        for seed, (actions, stream) in enumerate(usual):
            again, stream_again = call(policy, seed)
            assert torch.equal(actions, again) and torch.equal(stream, stream_again)
            assert probe.mismatch == 0 and set(probe.paths) == {3, 10}
        with probe.paused():
            policy.model.denoise_calls = 0
            call(policy, 0)
            assert policy.model.denoise_calls == 3
        policy.model.denoise_calls = 0
        call(policy, 0)
        assert policy.model.denoise_calls == 13
        probe.remove()
        policy.model.denoise_calls = 0
        call(policy, 0)
        assert policy.model.denoise_calls == 3


@pytest.mark.parametrize("steps,prefix", [(3, 2), (3, 3), (10, 9), (10, 10)])
def test_accel_matches_formula_on_raw_path(steps, prefix):
    policy = make_policy()
    with torch.inference_mode():
        probe = DenoiseProbe(policy, positions=POSITIONS, shadow_steps=10)
        probe.install()
        records = []
        for seed in range(4):
            call(policy, seed)
            records.append(to_json(probe.paths[steps]))
        probe.remove()
        raw = [raw_path(policy, seed, steps) for seed in range(4)]
    points = np.stack([p for p, _ in raw])[:, :, :POSITIONS, :DIMS].astype(float)
    scale = path_scale(records)
    assert np.allclose(scale, points.reshape(-1, DIMS).std(0), rtol=1e-3)
    for record, (_, speeds) in zip(records, raw):
        v = (speeds[:prefix, :POSITIONS, :DIMS] / scale).reshape(prefix, -1)
        expected = prefix * np.linalg.norm(np.diff(v, axis=0), axis=1).sum() / np.linalg.norm(v, axis=1).sum()
        assert accel(record, prefix, scale) == pytest.approx(expected, rel=1e-3)
        arm = v.reshape(prefix, POSITIONS, DIMS)[..., :6].reshape(prefix, -1)
        expected = prefix * np.linalg.norm(np.diff(arm, axis=0), axis=1).sum() / np.linalg.norm(arm, axis=1).sum()
        assert accel(record, prefix, scale, slice(0, 6)) == pytest.approx(expected, rel=1e-3)


def test_straight_path_has_zero_accel_and_turn_does_not():
    straight = dict(speed=[[4.0] * 7] * 3, change=[[0.0] * 7] * 2)
    assert accel(straight, 2, np.ones(7)) == 0
    # Скорость повернулась на 90° без изменения длины: ‖Δv‖ = √2·‖v‖, accel_2 = 2·√2 / 2.
    turned = dict(speed=[[1.0, 0], [0, 1.0]], change=[[1.0, 1.0]])
    assert accel(turned, 2, np.ones(2)) == pytest.approx(2 ** 0.5)
    with pytest.raises(ValueError):
        accel(straight, 4, np.ones(7))


def test_unsupported_settings_are_refused():
    with pytest.raises(ValueError):
        DenoiseProbe(make_policy(compile_model=True), positions=10)
    with pytest.raises(ValueError):
        DenoiseProbe(make_policy(rtc_config=SimpleNamespace(enabled=True)), positions=10)
