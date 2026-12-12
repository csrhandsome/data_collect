"""Save a human annotation without rewriting the recorded trajectory."""

from replay.backend.data_access import parse_dataset
from replay.backend.errors import ReplayError
from replay.backend.models import EpisodeDetail
from replay.backend.registry import DatasetRegistry
from replay.backend.services.get_episode import get_episode
from replay.scripts.read_sidecars import read_sync, update_sync

_UNSET = object()


def _apply_annotation(root, episode_index: int, *, success, critical_phase_time_s):
    changes = {}
    if success is not _UNSET:
        changes["success"] = success
    resolved_critical = _UNSET
    if critical_phase_time_s is not _UNSET:
        if critical_phase_time_s is None:
            changes["critical_phase_annotation_version"] = None
            changes["critical_phase_start_monotonic_ns"] = None
            resolved_critical = None
        else:
            sync = read_sync(root, episode_index)
            frames = sync.get("frame_records", [])
            if not frames:
                raise ReplayError(422, "该片段缺少绝对帧时间戳，无法按回放时间标注关键阶段。")
            start_ns = int(frames[0]["host_frame_monotonic_ns"])
            end_ns = int(frames[-1]["host_frame_monotonic_ns"])
            marker_ns = start_ns + round(float(critical_phase_time_s) * 1e9)
            if marker_ns > end_ns:
                raise ReplayError(422, "关键阶段起点不能超过片段末尾帧时间。")
            changes["critical_phase_annotation_version"] = 1
            changes["critical_phase_start_monotonic_ns"] = marker_ns
            resolved_critical = (marker_ns - start_ns) / 1e9
    update_sync(root, episode_index, changes)
    return {"critical_phase_time_s": resolved_critical}


def annotate_episode(
    registry: DatasetRegistry,
    dataset_id: str,
    episode_index: int,
    success: bool | None = _UNSET,
    expected_saved_at_ns: str | None = None,
    critical_phase_time_s: float | None = _UNSET,
) -> EpisodeDetail:
    detail = get_episode(registry, dataset_id, episode_index)
    if expected_saved_at_ns is not None and detail.saved_at_ns != expected_saved_at_ns:
        raise ReplayError(409, "片段已变化，请重新扫描数据后再标注。")
    result = parse_dataset(
        lambda root: _apply_annotation(
            root, episode_index, success=success, critical_phase_time_s=critical_phase_time_s
        ),
        registry.get(dataset_id),
    )
    updates = {}
    if success is not _UNSET:
        updates["success"] = success
    if result["critical_phase_time_s"] is not _UNSET:
        updates["critical_phase_time_s"] = result["critical_phase_time_s"]
    return detail.model_copy(update=updates)
