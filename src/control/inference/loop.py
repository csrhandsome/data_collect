"""100 Hz EE executor, 30 Hz policy action timebase and optional VR takeover."""

import json
import logging
import os
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from control.collection.dataset import open_dataset
from control.collection.devices import make_cameras, make_microphone, make_vr
from control.collection.recording import EpisodeRecorder
from control.collection.vr import EEMapper, ResampledVR, VRResampler
from control.inference.fingers import FingerImages
from control.inference.policy import (
    PolicyWorker,
    build_observation,
    interpolate_action,
    validate_metadata,
)
from control.recording_writer import FreshCameraPair
from control.ros2.bridge import Ros2Publisher
from control.runners import create_runner
from control.types import EEPose, EETargetLimitError
from control.util.pose import quat_angle_xyzw
from control.util.robot import finish_stream, handle_gripper
from control.util.timing import FixedRate

logger = logging.getLogger(__name__)


def _check_stop(stop_event):
    if stop_event.is_set():
        raise KeyboardInterrupt


def run_inference(config, *, dry_run=False, max_steps=0, policy=None, record=False, stop_event=None):
    """Stop cooperatively, seal the run, then return to start before releasing the arm.

    Workflow failures stop the stream without commanding another finite move.
    A failed return-to-start propagates so the workspace cannot report success.
    """
    from control.direct.fake import FakeBackend
    from control.inference.client import PolicyClient

    cfg = config["inference"]
    # A takeover must survive process exit so it can be labeled and imported for RL.
    record = record or bool(cfg.get("enable_vr_takeover", False))
    stop_event = stop_event if stop_event is not None else threading.Event()
    stats = {"ticks": 0, "requests": 0, "overruns": 0}
    try:
        with ExitStack() as stack:
            _check_stop(stop_event)
            ros2 = stack.enter_context(Ros2Publisher(config))
            client = policy or PolicyClient(
                host=cfg["host"],
                port=int(cfg["port"]),
                connect_timeout_s=cfg.get("connect_timeout_s", 10),
                request_timeout_s=cfg.get("request_timeout_s", 5),
                stop_event=stop_event,
            )
            stack.callback(client.close)
            _check_stop(stop_event)
            force = validate_metadata(client.server_metadata, config)
            if force and not dry_run:
                raise ValueError("Force RLT real execution needs a calibrated TCP safety projector")
            arm = stack.enter_context(
                create_runner(config=config, backend=FakeBackend() if dry_run else None)
            )
            try:
                try:
                    _execute_inference(
                        config, arm=arm, client=client, force=force, dry_run=dry_run,
                        max_steps=max_steps, record=record, stop_event=stop_event, stats=stats, ros2=ros2,
                    )
                except KeyboardInterrupt:
                    logger.info("Stopping inference")
            finally:
                failed = sys.exc_info()[0] is not None
                finish_stream(arm)
                if not failed and config.get("robot", {}).get("move_to_start", True):
                    logger.info("Returning robot to start pose")
                    result = arm.move_to_start()
                    if result.status != "succeeded":
                        raise RuntimeError("Return to start pose was not completed")
                    logger.info("Robot returned to start pose")
    except KeyboardInterrupt:
        logger.info("Inference stopped before execution")
    return stats


def _execute_inference(
    config, *, arm, client, force, dry_run, max_steps, record, stop_event, stats, ros2,
):
    cfg = config["inference"]
    recorder = None
    with ExitStack() as stack:
        _check_stop(stop_event)
        cameras = make_cameras(config, dry_run)
        stack.callback(cameras.close)
        vr = make_vr(config, dry_run) if cfg.get("enable_vr_takeover", False) else None
        if vr is not None:
            stack.callback(vr.close)
        if cfg.get("move_to_start", False):
            arm.move_to_start()
        fingers = (
            FingerImages(config, client.server_metadata)
            if force and client.server_metadata.get(
                "force_enabled", client.server_metadata.get("group") == "C"
            )
            else None
        )
        if fingers is not None:
            fingers.start(arm)
            stack.callback(fingers.close)
            deadline = time.monotonic() + config["camera"].get("startup_timeout_s", 10)
            while True:
                _check_stop(stop_event)
                if fingers.request_fields(time.monotonic()) is not None:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("C finger history is unavailable or stale")
                time.sleep(0.01)
        # Warmup: wait for five inference responses and discard them before execution.
        for i in range(5):
            _check_stop(stop_event)
            state = arm.read()
            pair = cameras.read()
            if (
                pair is None
                or time.monotonic_ns() - min(pair.front_ns, pair.wrist_ns)
                > config["camera"].get("max_age_s", 0.2) * 1e9
            ):
                raise RuntimeError("Inference camera frame is unavailable or stale")
            observation = build_observation(
                state,
                pair,
                config["dataset"]["instruction"],
                cfg["action_space"],
                tactile=arm.get_tactile_images()
                if config.get("tactile", {}).get("enabled", False) and fingers is None
                else None,
                fields=config.get("observation"),
            )
            if fingers is not None:
                contact = fingers.request_fields(state.sampled_monotonic_ns / 1e9)
                if contact is None:
                    raise RuntimeError("C finger history is unavailable or stale during warmup")
                observation.update(contact)
            client.infer(observation)
            logger.info("Policy warmup %d/5 complete", i + 1)
        _check_stop(stop_event)
        if record:
            microphone = make_microphone(config, dry_run)
            if microphone is not None:
                stack.callback(microphone.stop)
            dataset, root = open_dataset(config, source="inference")
            recorder = EpisodeRecorder(dataset, root, config, microphone, source="inference")
            stack.callback(recorder.close)
            recorder.start()
        arm.start_stream()
        async_mode = cfg.get("execution_mode", "synchronous") == "asynchronous"
        blend_duration_ns = round(float(cfg.get("blend_duration_s", 0.08)) * 1e9)
        worker = PolicyWorker(
            client,
            int(cfg["model_horizon"]) if async_mode else int(cfg["execute_steps"]),
        )
        stack.callback(worker.close)
        resampler, mapper = VRResampler(), EEMapper(config.get("vr", {}))
        rate = FixedRate(config["control"]["frequency_hz"])
        gate = FreshCameraPair()
        critical_flag_env = os.environ.get("DATA_COLLECT_CRITICAL_PHASE_FILE")
        critical_flag_path = Path(critical_flag_env) if critical_flag_env else None
        plan = None
        prev_plan = None
        plan_switch_ns = 0
        steps = 0
        last_request_ns = 0
        takeover = False
        requests = 0
        last_axis_ns = 0
        failed = False
        discard_requested = False
        target_gripper = arm.read().gripper.commanded_open_ratio
        control_source = "BASE"
        policy_step_id = actor_version = None

        def remember_gripper(ratio):
            nonlocal target_gripper
            target_gripper = float(ratio)
        horizon_ns = round(1e9 * int(cfg["execute_steps"]) / cfg["action_fps"])
        limit = max_steps or int(cfg.get("max_steps", 0))
        logger.info("Inference execution started")
        try:
            while not stop_event.is_set() and (limit <= 0 or steps < limit):
                rate.tick()
                state = arm.read()
                pair = cameras.read()
                raw_sample = vr.read() if vr else None
                now = time.monotonic_ns()
                if (
                    pair is None
                    or now - min(pair.front_ns, pair.wrist_ns)
                    > config["camera"].get("max_age_s", 0.2) * 1e9
                ):
                    raise RuntimeError("Inference camera frame is unavailable or stale")
                sample = resampler.sample(raw_sample, now) if vr else ResampledVR(
                    position=state.ee_position, quaternion_xyzw=state.ee_quaternion_xyzw,
                    enabled=False, save=False, discard=False, close=False, open=False,
                    axis=0.0, source_ns=0, source_seq=0,
                )
                if sample.save or sample.discard:
                    discard_requested = sample.discard
                    logger.info("Discarding inference episode" if sample.discard else "Saving inference episode")
                    break
                if recorder is not None and recorder.critical_phase_start_ns is None and (
                    sample.enter_critical_phase
                    or (critical_flag_path is not None and critical_flag_path.exists())
                ):
                    if recorder.enter_critical_phase(now):
                        print(json.dumps({"event": "critical_phase_entered"}), flush=True)
                # A guarded takeover stays with the operator until a fresh release,
                # including while VR is stale; do not silently resume the policy.
                enabled = sample.enabled or mapper.waiting_for_release
                position, quat = state.ee_position, state.ee_quaternion_xyzw
                if enabled != takeover:
                    worker.invalidate()
                    plan = None
                    prev_plan = None
                    mapper.reset()
                    takeover = enabled
                    if recorder is not None:
                        recorder.control_event("takeover_start" if enabled else "takeover_end", now)
                if enabled:
                    if arm.gripper_busy:
                        mapper.reset(state)
                    position, quat = mapper.map(sample, state, now)
                    if not arm.gripper_busy:
                        try:
                            arm.send_ee_target(position, quat)
                        except EETargetLimitError as exc:
                            state = arm.hold()
                            mapper.suspend_until_release(state)
                            position, quat = mapper.map(sample, state, now)
                            logger.warning(
                                "%s；已保持当前位置，请松开双扳机后重新按住接管。", exc
                            )
                        control_source = "HUMAN"
                        policy_step_id = actor_version = None
                        if not mapper.waiting_for_release:
                            _, last_axis_ns = handle_gripper(
                                arm, sample, state, now, last_axis_ns, config,
                                on_command=remember_gripper,
                            )
                else:
                    result = worker.take()
                    if result is not None:
                        if async_mode and plan is not None and blend_duration_ns > 0:
                            prev_plan = plan
                            plan_switch_ns = now
                        else:
                            prev_plan = None
                        plan = result
                    action, _ = (
                        plan.at(
                            now,
                            cfg["action_fps"],
                            interpolate=async_mode,
                            action_space=cfg["action_space"],
                        )
                        if plan
                        else (None, 0)
                    )
                    if plan and now - plan.observation_ns > cfg.get("max_plan_age_s", 0.6) * 1e9:
                        action = None
                        prev_plan = None
                    elif (
                        async_mode
                        and action is not None
                        and prev_plan is not None
                        and blend_duration_ns > 0
                        and now < plan_switch_ns + blend_duration_ns
                    ):
                        prev_action, _ = prev_plan.at(
                            now,
                            cfg["action_fps"],
                            interpolate=True,
                            action_space=cfg["action_space"],
                        )
                        if prev_action is not None:
                            alpha = (now - plan_switch_ns) / blend_duration_ns
                            action = interpolate_action(
                                prev_action, action, alpha, cfg["action_space"]
                            )
                        else:
                            prev_plan = None
                    elif prev_plan is not None and now >= plan_switch_ns + blend_duration_ns:
                        prev_plan = None
                    if not arm.gripper_busy:
                        if action is None:
                            arm.hold()
                            control_source = "BASE"
                            policy_step_id = actor_version = None
                        else:
                            desired = (
                                EEPose.from_vector(action[:6])
                                if cfg["action_space"] == "ee"
                                else arm.pose_from_joints(action[:7])
                            )
                            if np.linalg.norm(desired.xyz_m - state.ee_position) > cfg.get(
                                "max_translation_step_m", 0.03
                            ) or quat_angle_xyzw(
                                desired.quaternion_xyzw(), state.ee_quaternion_xyzw
                            ) > cfg.get("max_rotation_step_rad", 0.15):
                                raise ValueError(
                                    "Policy target exceeds configured measured pose guard"
                                )
                            arm.send_ee_target(desired.xyz_m, desired.quaternion_xyzw())
                            position, quat = desired.xyz_m, desired.quaternion_xyzw()
                            control_source = plan.source
                            policy_step_id, actor_version = plan.step_id, plan.actor_version
                            if not force:
                                ratio = float(action[-1])
                                if not np.isfinite(ratio) or not 0 <= ratio <= 1:
                                    raise ValueError("Policy gripper ratio outside 0..1")
                                if abs(ratio - state.gripper.commanded_open_ratio) > 0.05:
                                    arm.set_gripper(ratio, wait=False)
                                    remember_gripper(ratio)
                    if (async_mode or now - last_request_ns >= horizon_ns) and gate.accept(
                        pair.front_ns, pair.wrist_ns
                    ):
                        observation = build_observation(
                            state,
                            pair,
                            config["dataset"]["instruction"],
                            cfg["action_space"],
                            tactile=arm.get_tactile_images()
                            if config.get("tactile", {}).get("enabled", False) and fingers is None
                            else None,
                            fields=config.get("observation"),
                            step=steps,
                        )
                        if fingers is not None:
                            contact = fingers.request_fields(state.sampled_monotonic_ns / 1e9)
                            if contact is None:
                                raise RuntimeError("C finger history is unavailable or stale")
                            observation.update(contact)
                        if worker.submit(observation, state):
                            requests += 1
                            last_request_ns = now
                target = arm.get_ee_target()
                ros2.submit(state, vr=raw_sample,
                            target=(target.ee_position, target.ee_quaternion_xyzw) if target else None,
                            cameras=pair)
                if recorder is not None:
                    target_ee_pose = (
                        EEPose.from_position_quat(target.ee_position, target.ee_quaternion_xyzw)
                        if target is not None else None
                    )
                    recorder.trace(
                        state, sample, target.ee_position, target.ee_quaternion_xyzw,
                        control_source=control_source,
                        target_gripper_position=target_gripper,
                        policy_step_id=policy_step_id, actor_version=actor_version,
                        command_submitted_ns=target.submitted_monotonic_ns,
                        trace_sample_ns=target.sampled_monotonic_ns,
                        ee_target_phase=target.phase,
                    )
                    recorder.frame(
                        state, pair,
                        arm.get_tactile_images()
                        if config.get("tactile", {}).get("enabled", False)
                        else (None, None),
                        target_ee_pose=target_ee_pose,
                        target_gripper_position=target_gripper,
                    )
                steps += 1
        except KeyboardInterrupt:
            logger.info("Stopping inference")
        except BaseException:
            failed = True
            raise
        finally:
            stats.update(ticks=steps, requests=requests, overruns=rate.overruns)
            end_target = arm.get_ee_target() if recorder is not None else None
            finish_stream(arm)
            if recorder is not None:
                index = recorder.index
                recorder.finish(
                    arm.read(), save=not failed and not discard_requested,
                    publish=True, source="inference",
                    target_ee_pose=(
                        EEPose.from_position_quat(end_target.ee_position, end_target.ee_quaternion_xyzw)
                        if end_target is not None else None
                    ),
                    target_gripper_position=target_gripper,
                )
                if not failed and not discard_requested and recorder.dataset.meta.total_episodes > index:
                    sidecar = (
                        recorder.root / "audio" if recorder.audio_path else recorder.root
                    ) / f"episode_{index:06d}.sync.json"
                    sync = json.loads(sidecar.read_text())
                    stats["episode"] = {
                        "dataset_id": f"inference/{recorder.root.name}",
                        "episode_index": index,
                        "saved_at_ns": str(sync["saved_at_ns"]),
                    }
