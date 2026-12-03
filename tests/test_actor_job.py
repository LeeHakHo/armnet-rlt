from __future__ import annotations

import sys
import threading
import time
import types
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from armnet_rlt import actor_job
from armnet_rlt.config import RLTConfig, so101_network_config
from armnet_rlt.frozen import freeze_learner_checkpoint
from armnet_rlt.policy import RLTPolicy
from armnet_rlt.so101_actor import (
    LearnerTransport,
    _button_press_counts,
    _delta_action_mode,
    _load_parameters,
    _refine_chunk,
    _shape_button_reward,
)


def test_checkpoint_root_prefers_highest_step(tmp_path: Path) -> None:
    for step in (5, 20):
        (tmp_path / f"step_{step}" / "params").mkdir(parents=True)
    assert actor_job._checkpoint_root(tmp_path) == str(tmp_path / "step_20")


def test_bimanual_is_rejected_before_actor_setup(monkeypatch) -> None:
    monkeypatch.setattr(actor_job, "require_so101_embodiment", lambda *_: True)
    with pytest.raises(NotImplementedError, match="single-arm"):
        actor_job.run(SimpleNamespace())


def test_current_cell_fields_are_mapped_into_actor_config(
    monkeypatch, tmp_path: Path
) -> None:
    (tmp_path / "params").mkdir()
    captured = {}

    class Network:
        def __init__(self, **kwargs):
            self.action_dim = 6
            self.proprioception_dim = 6
            self.rl_token_dim = 2048
            self.reference_action_len = kwargs["reference_action_len"]
            self.predicted_action_len = kwargs["predicted_action_len"]

    class Config:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            self.actor_learner = SimpleNamespace()

    config_module = types.ModuleType("armnet_rlt.config")
    config_module.SO101_JERK_JOINT_WEIGHTS = [1.0] * 6
    config_module.DSRL_HIDDEN_DIMS = (1024, 1024, 1024)
    config_module.RLTConfig = Config
    config_module.so101_network_config = lambda **kwargs: Network(**kwargs)

    actor_module = types.ModuleType("armnet_rlt.so101_actor")

    def fake_run_actor(ctx, cfg, *, operator):
        captured.update(ctx=ctx, cfg=cfg, operator=operator)
        return {"status": "ok"}

    actor_module.run_actor = fake_run_actor
    monkeypatch.setitem(sys.modules, "armnet_rlt.config", config_module)
    monkeypatch.setitem(sys.modules, "armnet_rlt.so101_actor", actor_module)
    monkeypatch.setattr(actor_job, "require_so101_embodiment", lambda *_: False)

    cell = SimpleNamespace(
        robot_port="tcp://edge:9876",
        robot_id="cell-so101",
        calibration_file_path=None,
        calibration_dir=tmp_path / "calibration",
        safety_limit=20.0,
        language_instruction="cell task",
    )
    ctx = SimpleNamespace(
        args={
            "checkpoint_dir": str(tmp_path),
            "learner_host": "learner.example",
            "num_rollouts": 2,
        },
        cell=cell,
        camera_configs={"front": object(), "wrist": object()},
        task="fallback task",
        secrets={"RLT_LEARNER_AUTH_TOKEN": "secret"},
        volume=SimpleNamespace(root=None),
        cache_home=None,
        report_progress=lambda _message: None,
    )

    assert actor_job.run(ctx) == {"status": "ok"}
    cfg = captured["cfg"]
    assert cfg.network.action_dim == 6
    assert cfg.network.reference_action_len == 30
    assert cfg.so101.robot_port == "tcp://edge:9876"
    assert cfg.so101.robot_id == "cell-so101"
    assert cfg.so101.cameras == ctx.camera_configs
    assert cfg.so101.max_relative_target == 20.0
    assert cfg.actor_learner.learner_host == "learner.example"
    assert cfg.actor_learner.auth_token == "secret"


def test_online_dsrl_actor_builds_the_learner_network(
    monkeypatch, tmp_path: Path
) -> None:
    from armnet_rlt.config import DSRL_HIDDEN_DIMS
    from armnet_rlt.learner_config import learner_config

    (tmp_path / "params").mkdir()
    built = {}

    class Network:
        def __init__(self, **kwargs):
            built.update(kwargs)
            self.action_dim = 6
            self.proprioception_dim = 6
            self.rl_token_dim = 2048
            self.reference_action_len = kwargs["reference_action_len"]
            self.predicted_action_len = kwargs["predicted_action_len"]

    class Config:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            self.actor_learner = SimpleNamespace()

    config_module = types.ModuleType("armnet_rlt.config")
    config_module.SO101_JERK_JOINT_WEIGHTS = [1.0] * 6
    config_module.DSRL_HIDDEN_DIMS = DSRL_HIDDEN_DIMS
    config_module.RLTConfig = Config
    config_module.so101_network_config = lambda **kwargs: Network(**kwargs)
    actor_module = types.ModuleType("armnet_rlt.so101_actor")
    actor_module.run_actor = lambda ctx, cfg, **kwargs: {"status": "ok"}
    monkeypatch.setitem(sys.modules, "armnet_rlt.config", config_module)
    monkeypatch.setitem(sys.modules, "armnet_rlt.so101_actor", actor_module)
    monkeypatch.setattr(actor_job, "require_so101_embodiment", lambda *_: False)

    ctx = SimpleNamespace(
        args={
            "checkpoint_dir": str(tmp_path),
            "algorithm": "dsrl",
            "learner_host": "learner.example",
        },
        cell=SimpleNamespace(
            robot_port="tcp://edge:9876",
            robot_id="cell-so101",
            calibration_file_path=None,
            calibration_dir=tmp_path / "calibration",
            safety_limit=20.0,
            language_instruction="cell task",
        ),
        camera_configs={"front": object()},
        task="fallback task",
        secrets={"RLT_LEARNER_AUTH_TOKEN": "secret"},
        volume=SimpleNamespace(root=None),
        cache_home=None,
        report_progress=lambda _message: None,
    )
    assert actor_job.run(ctx) == {"status": "ok"}

    learner = learner_config(
        data_root=tmp_path,
        embodiment="so101",
        config_name="pi05_rlt_so101",
        run_id="run",
        algorithm="dsrl",
    ).network
    assert built["hidden_dims"] == learner.hidden_dims
    assert built["reference_action_len"] == learner.reference_action_len
    assert built["predicted_action_len"] == learner.predicted_action_len


@pytest.mark.parametrize("base_only", [False, True])
@pytest.mark.parametrize("remote", [False, True])
def test_frozen_eval_needs_no_learner_and_pairs_scenes(
    monkeypatch, tmp_path: Path, remote: bool, base_only: bool
) -> None:
    openpi = tmp_path / "openpi"
    (openpi / "params").mkdir(parents=True)
    network = so101_network_config(hidden_dims=(8,))
    rlt_config = RLTConfig(
        network=network,
        policy_uses_delta_actions=True,
    )
    policy = RLTPolicy(rlt_config)
    artifact = freeze_learner_checkpoint(
        {
            "step": 500,
            "policy_state_dict": policy.state_dict(),
            "config": asdict(rlt_config),
        }
    )
    frozen = tmp_path / "frozen_actor.pt"
    torch.save(artifact, frozen)
    captured = {}

    class FakeFrozenTransport:
        def __init__(self, value):
            self.artifact = value

    actor_module = types.ModuleType("armnet_rlt.so101_actor")
    actor_module.FrozenActorTransport = FakeFrozenTransport

    def fake_run_actor(ctx, cfg, **kwargs):
        captured.update(ctx=ctx, cfg=cfg, kwargs=kwargs)
        return {"status": "frozen-ok"}

    actor_module.run_actor = fake_run_actor
    monkeypatch.setitem(sys.modules, "armnet_rlt.so101_actor", actor_module)
    monkeypatch.setattr(actor_job, "require_so101_embodiment", lambda *_: False)
    cell = SimpleNamespace(
        robot_port="tcp://edge:9876",
        robot_id="cell-so101",
        calibration_file_path=None,
        calibration_dir=tmp_path / "calibration",
        safety_limit=20.0,
        language_instruction="cell task",
    )
    ctx = SimpleNamespace(
        args={
            "checkpoint_dir": str(tmp_path / "missing" if remote else openpi),
            "frozen_rlt_checkpoint": str(frozen),
            "eval_include_base": True,
            "exploration_scale": 0.0,
            "num_rollouts": 3,
            "base_only": base_only,
            **({"remote_policy_host": "policy.example"} if remote else {}),
        },
        cell=cell,
        camera_configs={
            "front": object(),
            "top": object(),
            "wrist": object(),
        },
        task="push_green_button",
        secrets={},
        volume=SimpleNamespace(root=None),
        cache_home=None,
        report_progress=lambda _message: None,
    )

    assert actor_job.run(ctx) == {"status": "frozen-ok"}
    assert captured["cfg"].frozen_eval is True
    # --base-only runs each scene once with the base policy, unpaired.
    assert captured["cfg"].eval_include_base is (not base_only)
    # A remote policy needs no checkpoint on the cell.
    assert captured["cfg"].checkpoint_dir == ("" if remote else str(openpi))
    operator = captured["kwargs"]["operator"]
    assert operator.rollout_total == (3 if base_only else 6)
    assert operator._variation_repeat == (1 if base_only else 2)
    transport = captured["kwargs"]["transport"]
    assert transport.artifact["learner_step"] == 500


def test_tls_pem_is_written_to_a_temporary_file() -> None:
    pem = "-----BEGIN CERTIFICATE-----\nabc\n-----END CERTIFICATE-----\n"
    path, temporary = actor_job._tls_root_cert_file({"tls_root_cert_pem": pem})
    try:
        assert Path(path).read_text() == pem
        assert temporary == path
    finally:
        Path(path).unlink()


def test_actor_exploration_is_smoothed_across_chunk(monkeypatch) -> None:
    class Actor:
        action_std = torch.ones(60)

        def __call__(self, *_args, **_kwargs):
            return None, torch.zeros(1, 60)

        def unnormalize_action(self, value, _proprioception):
            return value

    alternating = torch.tensor(
        [1.0, -1.0] * 30, dtype=torch.float32
    ).reshape(1, 10, 6)
    monkeypatch.setattr(
        torch,
        "randn",
        lambda *_args, **_kwargs: alternating.clone(),
    )

    chunk = _refine_chunk(
        Actor(),
        torch.zeros(2048),
        torch.zeros(6),
        torch.zeros(30, 6),
        predicted_len=10,
        action_dim=6,
        exploration_correlation=0.85,
    )

    second_difference = chunk[2:] - 2 * chunk[1:-1] + chunk[:-2]
    assert second_difference.abs().max() < 2.0


def test_actor_exploration_can_be_disabled(monkeypatch) -> None:
    class Actor:
        action_std = torch.ones(60)

        def __call__(self, *_args, **_kwargs):
            return None, torch.zeros(1, 60)

        def unnormalize_action(self, value, _proprioception):
            return value

    monkeypatch.setattr(
        torch, "randn", lambda *_args, **_kwargs: torch.ones(1, 10, 6)
    )
    chunk = _refine_chunk(
        Actor(),
        torch.zeros(2048),
        torch.zeros(6),
        torch.zeros(30, 6),
        predicted_len=10,
        action_dim=6,
        exploration_correlation=0.85,
        exploration_scale=0.0,
    )

    assert torch.count_nonzero(chunk) == 0


def test_wrong_button_penalty_scales_with_curriculum_level() -> None:
    low = _shape_button_reward(
        1.0,
        press_counts={"green_button": 1, "red_button": 1},
        target_button="green_button",
        curriculum_scale=0.0,
        penalty_min=0.05,
        penalty_max=0.5,
    )
    high = _shape_button_reward(
        0.0,
        press_counts={"yellow_button": 2},
        target_button="green_button",
        curriculum_scale=1.0,
        penalty_min=0.05,
        penalty_max=0.5,
    )

    assert low == (0.95, 1, 0.05)
    assert high == (0.0, 2, 0.5)


def test_busybox_press_counts_are_read_from_instrumented_robot() -> None:
    robot = SimpleNamespace(
        state=lambda: SimpleNamespace(
            press_count={"green_button": 1, "red_button": 2}
        )
    )
    assert _button_press_counts(robot) == {
        "green_button": 1,
        "red_button": 2,
    }


def test_delta_action_mode_must_match_openpi_and_learner() -> None:
    cfg = SimpleNamespace(policy_uses_delta_actions=True)
    policy = SimpleNamespace(uses_delta_actions=True)
    assert _delta_action_mode(cfg, policy) is True

    policy.uses_delta_actions = False
    with pytest.raises(ValueError, match="delta-action mismatch"):
        _delta_action_mode(cfg, policy)


def test_parameter_envelope_exposes_learner_step(monkeypatch) -> None:
    transport = types.ModuleType("lerobot.transport")
    utils = types.ModuleType("lerobot.transport.utils")
    utils.bytes_to_state_dict = lambda _payload: {
        "policy": {"weight": torch.tensor([1.0])},
        "learner_step": torch.tensor(321),
    }
    monkeypatch.setitem(sys.modules, "lerobot.transport", transport)
    monkeypatch.setitem(sys.modules, "lerobot.transport.utils", utils)

    class Actor:
        def load_state_dict(self, state):
            assert state["weight"].item() == 1.0

    assert _load_parameters(Actor(), b"payload") == 321


def test_transport_close_waits_for_outbound_messages() -> None:
    transport = LearnerTransport(SimpleNamespace())
    transport._transitions.put(b"transition")
    transport._interactions.put(b"interaction")

    def consume(queue):
        time.sleep(0.02)
        queue.get()
        queue.task_done()

    workers = [
        threading.Thread(target=consume, args=(queue,))
        for queue in (transport._transitions, transport._interactions)
    ]
    for worker in workers:
        worker.start()
    transport.close()
    for worker in workers:
        worker.join()

    assert transport._transitions.unfinished_tasks == 0
    assert transport._interactions.unfinished_tasks == 0


def test_pi_camera_dict_becomes_an_opencv_config_without_mounts(monkeypatch) -> None:
    from types import ModuleType

    captured: dict = {}

    class FakeConfig:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    cameras = ModuleType("lerobot.cameras")
    opencv = ModuleType("lerobot.cameras.opencv")
    opencv.OpenCVCameraConfig = FakeConfig
    monkeypatch.setitem(sys.modules, "lerobot.cameras", cameras)
    monkeypatch.setitem(sys.modules, "lerobot.cameras.opencv", opencv)

    from armnet_rlt.so101_actor import lerobot_camera_config

    config = lerobot_camera_config(
        {
            "type": "pi",
            "index_or_path": "/dev/video_front",
            "fps": 20,
            "width": 1280,
            "height": 720,
            "servo_mount": {"pan": 1},
        }
    )

    assert isinstance(config, FakeConfig)
    assert captured == {
        "index_or_path": "/dev/video_front",
        "fps": 20,
        "width": 1280,
        "height": 720,
    }
    sentinel = object()
    assert lerobot_camera_config(sentinel) is sentinel



def test_safety_trip_is_a_rejected_command_from_a_tripped_gate() -> None:
    from armnet_rlt.so101_actor import _is_safety_trip

    class RemoteCallError(Exception):
        pass

    class DeviceNotConnectedError(Exception):
        pass

    tripped = RemoteCallError(
        "current gate tripped on elbow_flex: current=507 counts (3.2955 A nominal), "
        "trip limit=275.0 counts (1.7875 A nominal, uniform edge limit) for at least 500 ms"
    )
    assert _is_safety_trip(tripped)
    assert not _is_safety_trip(RemoteCallError("Failed to open OpenCVCamera(/dev/video_wrist)"))
    assert not _is_safety_trip(DeviceNotConnectedError("SOFollower is not connected"))
    assert not _is_safety_trip(RuntimeError("current gate tripped"))


def test_the_job_entry_point_is_run() -> None:
    import inspect

    source = inspect.getsource(actor_job)
    assert "@main\ndef run(ctx: Context)" in source
    assert source.count("\n@main\n") == 1
