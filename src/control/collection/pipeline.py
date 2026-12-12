"""Main acquisition workflow. No Panda/libfranka calls outside the controller."""

from __future__ import annotations

import logging
import time
from contextlib import ExitStack, nullcontext

import numpy as np

from control.collection.async_recording import AsyncEpisodeRecorder
from control.collection.dataset import open_dataset
from control.collection.devices import make_cameras, make_microphone, make_vr
from control.collection.recording import EpisodeRecorder
from control.collection.vr import EEMapper, VRResampler
from control.control_diagnostics import ControlDiagnostics
from control.reactive_desk_client import ScenePublisher
from control.ros2.bridge import Ros2Publisher
from control.runners import create_runner
from control.types import EEPose, EETargetLimitError
from control.util.pose import quat_angle_xyzw
from control.util.robot import finish_stream, handle_gripper, reset_robot
from control.util.timing import FixedRate

logger = logging.getLogger(__name__)


def run_collection(config, *, dry_run=False, max_steps=0):
    from control.direct.fake import FakeBackend

    recorder = None
    initial_episodes = 0
    with ExitStack() as stack:
        ros2 = stack.enter_context(Ros2Publisher(config))
        diagnostics = stack.enter_context(ControlDiagnostics(config))
        arm = stack.enter_context(
            create_runner(config=config, backend=FakeBackend() if dry_run else None)
        )
        cameras = make_cameras(config, dry_run)
        stack.callback(cameras.close)
        pause_camera_diagnostics = getattr(cameras, "pause_diagnostics", nullcontext)
        vr = make_vr(config, dry_run)
        stack.callback(vr.close)
        microphone = (
            make_microphone(config, dry_run)
            if config["dataset"].get("enable_logging", True)
            else None
        )
        if microphone is not None:
            stack.callback(microphone.stop)
        scene = ScenePublisher(config, dry_run)
        stack.callback(scene.close)
        if config["dataset"].get("enable_logging", True):
            dataset, root = open_dataset(config)
            initial_episodes = dataset.meta.total_episodes
            recorder = EpisodeRecorder(dataset, root, config, microphone)
            if microphone is None:
                recorder = AsyncEpisodeRecorder(recorder)
            else:
                # Audio APIs start/stop a live stream and cannot reconstruct a
                # boundary delayed behind a previous save. Preserve alignment
                # until audio capture can hand off immutable episode buffers.
                logger.info("Audio enabled: preserving synchronous capture boundaries")
            stack.callback(recorder.close)
        if config.get("robot", {}).get("move_to_start", True):
            with pause_camera_diagnostics():
                arm.move_to_start()
        arm.start_stream()
        resampler = VRResampler(float(config.get("vr", {}).get("stale_after_s", 0.5)))
        mapper = EEMapper(config.get("vr", {}))
        state = arm.read()
        mapper.reset(state)
        target_gripper = state.gripper.commanded_open_ratio

        def _on_gripper_command(ratio):
            nonlocal target_gripper
            target_gripper = float(ratio)
        if diagnostics.enabled:
            diagnostics.event("stream_start", hold_position=state.ee_position.tolist())
        rate = FixedRate(config["control"]["frequency_hz"])
        steps = 0
        last_axis_ns = 0
        failed = False
        try:
            while max_steps <= 0 or steps < max_steps:
                tick_ns = rate.tick()
                diagnostics.begin_tick(steps, tick_ns, rate.overruns)
                reset_requested = False
                command_sent = False
                if recorder is not None:
                    recorder.check()
                state = arm.read()
                diagnostics.mark("state_read")
                raw_sample = vr.read()
                diagnostics.mark("vr_read")
                now = time.monotonic_ns()
                sample = resampler.sample(raw_sample, now)
                if recorder is not None and sample.enter_critical_phase:
                    recorder.enter_critical_phase(now)
                if arm.gripper_busy:
                    # The controller is paused for the gripper; discard unsent VR motion.
                    mapper.reset(state)
                position, quaternion = mapper.map(sample, state, now)
                diagnostics.mark("resample_and_map")
                scene.publish(state.ee_position, now, config["dataset"]["instruction"])
                diagnostics.mark("scene_publish")
                # Idle pose corrections are not operator actions that start an episode.
                changed = sample.enabled and not mapper.waiting_for_release and (
                    np.linalg.norm(position - state.ee_position) > 1e-6
                    or quat_angle_xyzw(quaternion, state.ee_quaternion_xyzw) > 1e-6
                )
                if not arm.gripper_busy:
                    try:
                        arm.send_ee_target(position, quaternion)
                    except EETargetLimitError as exc:
                        # Keep the runner alive without accepting or clipping the rejected target.
                        state = arm.hold()
                        mapper.suspend_until_release(state)
                        position, quaternion = mapper.map(sample, state, now)
                        changed = False
                        diagnostics.event("vr_target_guard", **exc.details)
                        logger.warning(
                            "%s；已保持当前位置，请松开双扳机后重新按住接管。", exc
                        )
                    command_sent = True
                    if not mapper.waiting_for_release:
                        gripper_changed, last_axis_ns = handle_gripper(
                            arm, sample, state, now, last_axis_ns, config,
                            on_command=_on_gripper_command,
                        )
                        changed = changed or gripper_changed
                diagnostics.mark("command_and_gripper")
                pair = cameras.read() if recorder is not None or ros2.enabled else None
                ros2.submit(state, vr=raw_sample,
                            target=(position, quaternion) if command_sent else None, cameras=pair)
                if recorder is not None:
                    if changed and not recorder.active:
                        recorder.start()
                    target = arm.get_ee_target()
                    target_ee_pose = (
                        EEPose.from_position_quat(target.ee_position, target.ee_quaternion_xyzw)
                        if target is not None else None
                    )
                    recorder.trace(
                        state, sample, position, quaternion,
                        target_gripper_position=target_gripper,
                        command_submitted_ns=target.submitted_monotonic_ns if target is not None else None,
                    )
                    if pair is not None:
                        stale_ns = (
                            pair.front_ns
                            if not getattr(pair, "wrist_valid", True)
                            else min(pair.front_ns, pair.wrist_ns)
                        )
                        if now - stale_ns > int(
                            config["camera"].get("max_age_s", 0.2) * 1e9
                        ):
                            raise RuntimeError("Camera frame is stale")
                        recorder.frame(
                            state,
                            pair,
                            arm.get_tactile_images()
                            if config.get("tactile", {}).get("enabled", False)
                            else (None, None),
                            target_ee_pose=target_ee_pose,
                            target_gripper_position=target_gripper,
                        )
                    expired = (
                        recorder.active
                        and now - recorder.started_ns
                        > config["dataset"].get("max_duration_s", 3600) * 1e9
                    )
                    if sample.save or sample.discard or expired:
                        recorder.finish(
                            arm.read(),
                            save=not sample.discard,
                            publish=True,
                            target_ee_pose=target_ee_pose,
                            target_gripper_position=target_gripper,
                        )
                        reset_requested = True
                diagnostics.mark("recording_and_camera")
                diagnostics.record(
                    raw=raw_sample,
                    sample=sample,
                    state=state,
                    mapper=mapper,
                    position=position,
                    quaternion=quaternion,
                    command_sent=command_sent,
                )
                if reset_requested:
                    with pause_camera_diagnostics():
                        reset_robot(arm)
                    state = arm.read()
                    target_gripper = state.gripper.commanded_open_ratio
                    mapper.suspend_until_release(state)
                    if diagnostics.enabled:
                        diagnostics.event("stream_reset", hold_position=state.ee_position.tolist())
                steps += 1
        except KeyboardInterrupt:
            diagnostics.event("interrupt", step=steps)
            logger.info("Stopping acquisition")
        except BaseException as exc:
            failed = True
            diagnostics.event(
                "error",
                step=steps,
                error_type=type(exc).__name__,
                message=str(exc),
                timings_ms=dict(diagnostics.timings_ms),
            )
            raise
        finally:
            diagnostics.event("loop_end", ticks=steps, overruns=rate.overruns, failed=failed)
            end_target = arm.get_ee_target() if recorder is not None else None
            finish_stream(arm)
            if recorder is not None:
                end_state = arm.read()
                recorder.finish(
                    end_state,
                    save=not failed,
                    publish=True,
                    target_ee_pose=(
                        EEPose.from_position_quat(end_target.ee_position, end_target.ee_quaternion_xyzw)
                        if end_target is not None else None
                    ),
                    target_gripper_position=target_gripper,
                )
        logger.info("Acquisition finished: %s ticks, %s overruns", steps, rate.overruns)
    if (recorder is not None
            and recorder.dataset.meta.total_episodes > initial_episodes
            and config["dataset"].get("compact_on_stop", True)):
        # All hardware and recording writers have closed. Keep per-save
        # publication fast; pack sealed shards only when this session ends.
        from data_analysis.compact_v3 import compact_dataset

        compact_dataset(recorder.root)
    if recorder is not None and config.get("audio", {}).get("vad_enabled", False) and not dry_run:
        audio_files = (recorder.root / "audio").glob("episode_*.wav")
        if recorder.dataset.meta.total_episodes > 0 and any(path.is_file() for path in audio_files):
            from data_analysis.preprocess_vad import compute_vad_for_dataset

            compute_vad_for_dataset(recorder.root)
        else:
            logger.info("Skipping VAD: no saved episode audio")
    return {"ticks": steps, "overruns": rate.overruns}
