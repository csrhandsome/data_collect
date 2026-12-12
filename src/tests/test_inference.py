import copy
import time
from pathlib import Path

import numpy as np
import pytest

from control.config import INFERENCE_CONFIG, load_config
from control.inference.loop import run_inference
from control.inference.policy import ActionPlan, validate_metadata


class SlowPolicy:
    server_metadata = {
        "action_space": "ee",
        "action_fps": 30.0,
        "action_horizon": 50,
        "action_dim": 7,
    }

    def __init__(self):
        self.closed = False
        self.calls = 0
        self.warmup_finished_at = None
        self.observation_times = []

    def infer(self, obs):
        self.calls += 1
        self.observation_times.append(float(obs["monotonic_ts"]))
        time.sleep(0.1)
        assert "observation.ee_pose" in obs
        pose = obs["observation.ee_pose"].copy()
        pose[0] += 0.001
        if self.calls == 5:
            self.warmup_finished_at = time.monotonic()
        return {"actions": np.tile(np.r_[pose, 1.0], (50, 1))}

    def close(self):
        self.closed = True


def test_async_inference_preserves_servo_rate():
    cfg = copy.deepcopy(load_config(INFERENCE_CONFIG))
    cfg["control"]["frequency_hz"] = 100.0
    policy = SlowPolicy()
    stats = run_inference(cfg, dry_run=True, max_steps=60, policy=policy)
    assert stats["ticks"] == 60 and policy.closed
    assert 2 <= stats["requests"] <= 3
    assert (np.diff(policy.observation_times) > 0).all()
    assert time.monotonic() - policy.warmup_finished_at < 1.1


def test_warmup_discards_five_responses_before_starting_stream(monkeypatch):
    from control.direct.fake import FakeBackend

    backend = FakeBackend()
    monkeypatch.setattr("control.direct.fake.FakeBackend", lambda: backend)

    class WarmupPolicy(SlowPolicy):
        def infer(self, obs):
            self.calls += 1
            if self.calls <= 5:
                assert not backend.streaming
                assert "target" not in backend.calls and "gripper" not in backend.calls
                # These actions must never reach the robot.
                return {"actions": np.full((50, 7), 100.0)}
            assert backend.streaming
            return {"actions": np.tile(np.r_[obs["observation.ee_pose"], 1.0], (50, 1))}

    policy = WarmupPolicy()
    stats = run_inference(load_config(INFERENCE_CONFIG), dry_run=True, max_steps=10, policy=policy)
    assert policy.calls == 6 and policy.closed
    assert stats["requests"] == 1 and stats["ticks"] == 10


def test_warmup_failure_does_not_start_stream(monkeypatch):
    from control.direct.fake import FakeBackend

    backend = FakeBackend()
    monkeypatch.setattr("control.direct.fake.FakeBackend", lambda: backend)

    class FailingPolicy(SlowPolicy):
        def infer(self, obs):
            self.calls += 1
            if self.calls == 3:
                raise TimeoutError("warmup timeout")
            return {}

    policy = FailingPolicy()
    with pytest.raises(TimeoutError, match="warmup timeout"):
        run_inference(load_config(INFERENCE_CONFIG), dry_run=True, max_steps=10, policy=policy)
    assert policy.calls == 3 and policy.closed
    assert "start" not in backend.calls and not backend.connected


def test_action_timing_and_metadata_validation():
    plan = ActionPlan(0, np.arange(16 * 7).reshape(16, 7), np.zeros(6))
    assert plan.at(0, 30)[0] is None
    assert plan.at(33_333_334, 30)[1] == 0
    assert plan.at(100_000_000, 30)[1] == 2
    assert plan.at(1_000_000_000, 30)[0] is None
    assert not validate_metadata(SlowPolicy.server_metadata, load_config(INFERENCE_CONFIG))
    with pytest.raises(ValueError):
        validate_metadata({**SlowPolicy.server_metadata, "action_fps": 100}, load_config(INFERENCE_CONFIG))


@pytest.mark.parametrize("group", ["B", "C"])
def test_force_metadata_and_response_need_no_checksum(group):
    from control.direct.fake import FakeBackend
    from control.inference.policy import parse_response

    cfg = load_config(INFERENCE_CONFIG)
    cfg["inference"]["action_space"] = "joint"
    cfg["tactile"]["enabled"] = group == "C"
    metadata = {
        **SlowPolicy.server_metadata,
        "action_space": "joint",
        "action_dim": 7,
        "rlt_protocol": "pytorch-rl-token-v1",
        "rlt_actor_protocol": "pytorch-force-rlt-actor-v1",
        "group": group,
        "finger_input_protocol": "panda-finger-rgb-history-v1",
    }
    assert validate_metadata(metadata, cfg)
    state = FakeBackend().snapshot()
    response = {
        "proposed_q": np.zeros((50, 7)),
        "group": group,
        "ref_obs_ts": state.sampled_monotonic_ns / 1e9,
    }
    assert parse_response(
        response, state.sampled_monotonic_ns, state, metadata, cfg["inference"]["execute_steps"]
    ).actions.shape == (10, 7)
    for changed in ({"group": "wrong"}, {"ref_obs_ts": 0}, {"proposed_q": np.zeros((50, 8))}):
        with pytest.raises(ValueError):
            parse_response(
                {**response, **changed},
                state.sampled_monotonic_ns,
                state,
                metadata,
                cfg["inference"]["execute_steps"],
            )


def test_readout_metadata_is_not_a_force_actor():
    metadata = {**SlowPolicy.server_metadata, "rlt_protocol": "pytorch-rl-token-v1"}
    assert not validate_metadata(metadata, load_config(INFERENCE_CONFIG))


@pytest.mark.parametrize("enabled", [False, True])
def test_force_yaml_metadata_without_legacy_group(enabled):
    from control.direct.fake import FakeBackend
    from control.inference.policy import parse_response

    cfg = load_config(INFERENCE_CONFIG)
    cfg["inference"]["action_space"] = "joint"
    cfg["tactile"]["enabled"] = enabled
    metadata = {
        **SlowPolicy.server_metadata,
        "action_space": "joint", "action_dim": 7,
        "rlt_protocol": "pytorch-rl-token-v1",
        "rlt_actor_protocol": "pytorch-force-rlt-actor-v1",
        "force_enabled": enabled,
        "finger_input_protocol": "panda-finger-rgb-history-v1",
    }
    assert validate_metadata(metadata, cfg)
    state = FakeBackend().snapshot()
    result = parse_response(
        {"proposed_q": np.zeros((50, 7)), "ref_obs_ts": state.sampled_monotonic_ns / 1e9},
        state.sampled_monotonic_ns, state, metadata, cfg["inference"]["execute_steps"],
    )
    assert result.source == "RL"


@pytest.mark.parametrize("wrench_enabled", [False, True])
def test_request_observation_keys_match_recording_schema(wrench_enabled):
    from dataclasses import replace

    from control.collection.devices import FakeCameras
    from control.collection.schema import features
    from control.direct.fake import FakeBackend
    from control.inference.policy import build_observation

    cfg = load_config(INFERENCE_CONFIG)
    cfg["observation"]["ee_wrench"] = wrench_enabled
    backend = FakeBackend()
    cameras = FakeCameras(cfg["camera"])
    try:
        request = build_observation(
            replace(backend.snapshot(), ee_wrench=np.arange(6, dtype=float)),
            cameras.get_frames(),
            "test",
            "ee",
            tactile=backend.tactile_images(),
            fields=cfg["observation"],
        )
        expected = {
            key
            for key in features(224, "ee", True, cfg["observation"], cfg["action"])
            if key.startswith("observation.")
        }
        assert {key for key in request if key.startswith("observation.")} == expected
        if wrench_enabled:
            np.testing.assert_allclose(request["observation.ee_wrench"], np.arange(6))
    finally:
        cameras.close()


def test_c_slow_policy_does_not_starve_rgb_history_or_servo():
    class CPolicy(SlowPolicy):
        server_metadata = {
            **SlowPolicy.server_metadata,
            "action_space": "joint",
            "action_dim": 7,
            "rlt_protocol": "pytorch-rl-token-v1",
            "rlt_actor_protocol": "pytorch-force-rlt-actor-v1",
            "group": "C",
            "finger_input_protocol": "panda-finger-rgb-history-v1",
            "finger_max_skew_s": 0.02,
            "finger_max_age_s": 0.2,
        }

        def infer(self, obs):
            self.calls += 1
            assert obs["observation.gripper_image_left"].shape == (4, 224, 224, 3)
            assert obs["finger_valid_mask"].all()
            assert (np.diff(obs["finger_timestamps"], axis=0) > 0).all()
            assert "z_grip" not in obs
            time.sleep(0.1)
            if self.calls == 5:
                self.warmup_finished_at = time.monotonic()
            targets = np.r_[obs["observation.ee_pose"][:3], np.zeros(4)]
            return {
                "proposed_q": np.tile(targets, (50, 1)),
                "group": "C",
                "ref_obs_ts": obs["monotonic_ts"],
            }

    cfg = load_config(INFERENCE_CONFIG)
    cfg["inference"]["action_space"] = "joint"
    cfg["tactile"]["enabled"] = True
    cfg["gripper"]["type"] = "dh5"
    policy = CPolicy()
    stats = run_inference(cfg, dry_run=True, max_steps=60, policy=policy)
    assert stats["ticks"] == 60 and 2 <= stats["requests"] <= 3
    assert time.monotonic() - policy.warmup_finished_at < 1.1


def test_finger_history_rejects_duplicate_and_stale_frames():
    from types import SimpleNamespace

    from control.inference.fingers import FingerImages

    image = np.zeros((224, 224, 3), np.uint8)
    clock = [1_000_000_000]
    gripper = SimpleNamespace(
        get_tactile_frames=lambda: (image, image, clock[0], clock[0]),
        get_state=lambda: SimpleNamespace(commanded_open_ratio=1.0),
    )
    history = FingerImages(
        load_config(INFERENCE_CONFIG),
        {
            "finger_input_protocol": "panda-finger-rgb-history-v1",
            "finger_max_skew_s": 0.02,
            "finger_max_age_s": 0.2,
        },
    )
    arm = SimpleNamespace(gripper=gripper)
    history.capture(arm)
    history.capture(arm)
    assert len(history.history) == 1
    for _ in range(3):
        clock[0] += 33_333_333
        history.capture(arm)
    assert history.request_fields(clock[0] / 1e9) is not None
    assert history.request_fields(clock[0] / 1e9 + 0.3) is None


def test_execution_mode_config_validation():
    from control.config import validate

    cfg = copy.deepcopy(load_config(INFERENCE_CONFIG))
    for mode in ("synchronous", "asynchronous"):
        cfg["inference"]["execution_mode"] = mode
        validate(cfg)
    cfg["inference"]["execution_mode"] = "invalid"
    with pytest.raises(ValueError, match="execution_mode"):
        validate(cfg)
    cfg["inference"]["execution_mode"] = "asynchronous"
    cfg["inference"]["blend_duration_s"] = -0.1
    with pytest.raises(ValueError, match="blend_duration_s"):
        validate(cfg)


def _load_real_joint_trajectory(start=460, length=150):
    path = (
        Path(__file__).resolve().parents[2]
        / "data/dataset/franka_lerobot_7_6_audio_v3_mp4/data/chunk-000/file-000.parquet"
    )
    if not path.exists():
        pytest.skip(f"Dataset parquet not found: {path}")
    pq = pytest.importorskip("pyarrow.parquet")
    table = pq.read_table(path, columns=["actions"])
    return np.asarray(table["actions"][start : start + length].to_pylist(), dtype=np.float64)


def test_action_plan_interpolation_ee_and_joint():
    real_joint_actions = _load_real_joint_trajectory(start=460, length=50)
    joint_plan = ActionPlan(0, real_joint_actions, np.zeros(6))
    # At 30 fps: step 2 is at 100ms, step 3 is at 133.333ms; sample at 116.667ms (midpoint).
    mid_joint, idx = joint_plan.at(116_666_667, 30.0, interpolate=True, action_space="joint")
    assert idx == 2
    np.testing.assert_allclose(
        mid_joint, 0.5 * (real_joint_actions[2] + real_joint_actions[3]), atol=1e-6
    )

    ee_actions = np.array(
        [
            [0.400, 0.010, 0.300, 3.100, 0.050, -0.100, 1.0],
            [0.410, 0.020, 0.310, 3.100, 0.050, 0.300, 0.6],
        ],
        dtype=np.float64,
    )
    ee_plan = ActionPlan(0, ee_actions, np.zeros(6))
    # At 30 fps: step 0 is at 33.333ms, step 1 is at 66.667ms; midpoint is 50ms.
    mid_ee, idx = ee_plan.at(50_000_000, 30.0, interpolate=True, action_space="ee")
    assert idx == 0
    np.testing.assert_allclose(mid_ee[:3], [0.405, 0.015, 0.305], atol=1e-6)
    np.testing.assert_allclose(mid_ee[3:6], [3.100, 0.050, 0.100], atol=1e-4)
    np.testing.assert_allclose(mid_ee[6], 0.8, atol=1e-6)


def test_asynchronous_mode_requeues_immediately_and_blends(monkeypatch):
    from control.direct.fake import FakeBackend

    real_traj = _load_real_joint_trajectory(start=460, length=150)

    class DelayedAsyncPolicy(SlowPolicy):
        server_metadata = {
            **SlowPolicy.server_metadata,
            "action_space": "joint",
            "action_dim": 8,
            "action_horizon": 50,
        }

        def __init__(self):
            super().__init__()
            self.first_exec_obs_s = None

        def infer(self, obs):
            self.calls += 1
            obs_s = float(obs["monotonic_ts"])
            self.observation_times.append(obs_s)
            time.sleep(0.2)
            if self.calls <= 5:
                return {"actions": real_traj[:50].copy()}
            if self.first_exec_obs_s is None:
                self.first_exec_obs_s = obs_s
            offset = min(max(0, round((obs_s - self.first_exec_obs_s) * 30.0)), len(real_traj) - 50)
            return {"actions": real_traj[offset : offset + 50].copy()}

    cfg = copy.deepcopy(load_config(INFERENCE_CONFIG))
    cfg["observation"]["wrist_image_left"] = True
    cfg["control"]["frequency_hz"] = 100.0
    cfg["inference"]["action_space"] = "joint"
    cfg["inference"]["execution_mode"] = "asynchronous"
    cfg["inference"]["blend_duration_s"] = 0.08
    cfg["inference"]["execute_steps"] = 10

    backend = FakeBackend()
    backend.q = real_traj[0, :7].copy()
    backend.position = real_traj[0, :3].copy()
    recorded = []
    orig_target = backend.target

    def record_target(position, quaternion, nullspace):
        recorded.append((time.monotonic_ns(), np.asarray(position, dtype=np.float64).copy()))
        return orig_target(position, quaternion, nullspace)

    backend.target = record_target
    monkeypatch.setattr("control.direct.fake.FakeBackend", lambda: backend)
    policy = DelayedAsyncPolicy()
    stats = run_inference(cfg, dry_run=True, max_steps=100, policy=policy)
    assert stats["ticks"] == 100
    # With 200ms inference delay over 1.0s (100 ticks @ 100 Hz), asynchronous mode
    # submits ~5 requests and keeps executing without starving past execute_steps=10.
    assert stats["requests"] >= 4
    assert len(recorded) >= 70

    # Compare executed 100 Hz trajectory against interpolated ground-truth real trajectory via MSE.
    gt_plan = ActionPlan(round(policy.first_exec_obs_s * 1e9), real_traj, np.zeros(6))
    errors = []
    for t_ns, pos in recorded:
        gt_action, _ = gt_plan.at(t_ns, 30.0, interpolate=True, action_space="joint")
        if gt_action is not None:
            errors.append(pos - gt_action[:3])
    assert len(errors) >= 60
    mse = float(np.mean(np.square(errors)))
    assert mse < 1e-5


def test_inference_marks_critical_phase_via_control_file_without_vr(tmp_path, monkeypatch):
    import json

    cfg = copy.deepcopy(load_config(INFERENCE_CONFIG))
    cfg["robot"]["backend"] = "panda"
    cfg["robot"]["activate_fci"] = False
    cfg["ros2"]["enabled"] = False
    cfg["camera"]["backend"] = "direct"
    cfg["audio"]["backend"] = "direct"
    cfg["gripper"]["type"] = "franka"
    cfg["tactile"]["enabled"] = False
    cfg["observation"]["wrist_image_left"] = True
    cfg["dataset"]["root"] = str(tmp_path)
    cfg["dataset"]["date"] = "20261125"
    cfg["inference"]["enable_vr_takeover"] = False
    flag_file = tmp_path / "enter_critical_phase"
    monkeypatch.setenv("DATA_COLLECT_CRITICAL_PHASE_FILE", str(flag_file))

    class TriggeringPolicy(SlowPolicy):
        def infer(self, obs):
            response = super().infer(obs)
            if self.calls == 7:
                flag_file.write_text("1\n", encoding="utf-8")
            return response

    stats = run_inference(cfg, dry_run=True, max_steps=60, record=True, policy=TriggeringPolicy())
    assert stats["episode"] is not None
    root = tmp_path / "inference/franka_lerobot_20261125"
    sync = json.loads((root / "episode_000000.sync.json").read_text())
    assert sync["critical_phase_annotation_version"] == 1
    assert isinstance(sync["critical_phase_start_monotonic_ns"], int)
    rows = [json.loads(line) for line in (root / "episode_000000.actions.jsonl").read_text().splitlines() if line]
    assert any(not row["in_critical_phase"] for row in rows)
    assert any(row["in_critical_phase"] for row in rows)
