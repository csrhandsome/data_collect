"""One supervised local task at a time, with bounded logs and cooperative stopping."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import uuid
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from replay.backend.errors import ReplayError
from replay.backend.models import LatestEpisode

REPO_ROOT = Path(__file__).resolve().parents[3]
ACTIVE_STATES = {"running", "stopping"}


class Operation(BaseModel):
    id: str
    kind: Literal["collect", "inference", "replay", "delete"]
    state: Literal["running", "stopping", "succeeded", "failed", "cancelled"]
    dataset_id: str | None = None
    episode_index: int | None = None
    started_at: str
    finished_at: str | None = None
    return_code: int | None = None
    result_episode: LatestEpisode | None = None
    critical_phase_marked: bool = False
    logs: list[str] = Field(default_factory=list)


class OperationManager:
    def __init__(
        self,
        repo_root: Path = REPO_ROOT,
        *,
        runtime_command: list[str] | None = None,
        config_path: Path | None = None,
        inference_config_path: Path | None = None,
        simulate: bool = False,
        max_steps: int = 60,
        pythonpath: str | None = None,
    ):
        self.repo_root = repo_root
        self.runtime_command = runtime_command
        self.config_path = config_path
        self.inference_config_path = inference_config_path
        self.simulate = simulate
        self.max_steps = max_steps
        self.pythonpath = pythonpath
        self._lock = threading.RLock()
        self._operation: Operation | None = None
        self._process: subprocess.Popen | None = None
        self._critical_phase_dir: Path | None = None
        self._critical_phase_file: Path | None = None
        self._logs: deque[str] = deque(maxlen=80)
        self._thread: threading.Thread | None = None
        self._closed = False

    def command(self, kind: str, args: list[str] | None = None) -> list[str]:
        if self.runtime_command:
            command = [*self.runtime_command, kind]
        else:
            command = {
                "collect": ["uv", "run", "vr_collect"],
                "inference": ["uv", "run", "python", "-m", "inference"],
                "replay": ["uv", "run", "python", "-m", "replay.scripts.replay_robot"],
                "delete": ["uv", "run", "episode-delete"],
            }[kind].copy()
        selected_config = (
            self.inference_config_path
            if kind == "inference" and self.inference_config_path is not None
            else self.config_path
        )
        if kind != "delete" and selected_config:
            command.extend(["--config", str(selected_config)])
        if kind == "inference":
            command.append("--record")
        command.extend(args or [])
        if self.simulate and kind in ("collect", "inference", "replay"):
            command.append("--dry-run")
            if kind in ("collect", "inference"):
                command.extend(["--max-steps", str(self.max_steps)])
        return command

    def snapshot(self) -> Operation | None:
        with self._lock:
            return (
                self._operation.model_copy(update={"logs": list(self._logs)})
                if self._operation
                else None
            )

    @contextmanager
    def annotation_access(self):
        # Serialize with task starts. Deletion renumbers episodes; annotation
        # must not target an index while that mutation is in progress.
        with self._lock:
            if (
                self._operation
                and self._operation.kind == "delete"
                and self._operation.state in ACTIVE_STATES
            ):
                raise ReplayError(409, "正在删除和重排片段，请等待完成后再标注。")
            yield

    def start(self, kind, command, *, dataset_id=None, episode_index=None) -> Operation:
        with self._lock:
            if self._closed:
                raise ReplayError(503, "服务正在关闭，无法启动任务。")
            if self._operation and self._operation.state in ACTIVE_STATES:
                raise ReplayError(409, "已有任务在运行，请等待完成或先停止。")
            env = {**os.environ, "PYTHONUNBUFFERED": "1"}
            env.pop("PYTHONPATH", None)
            if self.pythonpath is not None:
                env["PYTHONPATH"] = self.pythonpath
            control_dir: Path | None = None
            flag_path: Path | None = None
            if kind == "inference":
                control_dir = Path(tempfile.mkdtemp(prefix="data-collect-critical-"))
                flag_path = control_dir / "enter_critical_phase"
                env["DATA_COLLECT_CRITICAL_PHASE_FILE"] = str(flag_path)
            try:
                self._process = subprocess.Popen(
                    command,
                    cwd=self.repo_root,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    start_new_session=True,
                )
            except OSError as exc:
                if control_dir is not None:
                    shutil.rmtree(control_dir, ignore_errors=True)
                raise ReplayError(503, "无法启动任务，请检查程序安装及运行日志。") from exc
            self._critical_phase_dir = control_dir
            self._critical_phase_file = flag_path
            self._logs.clear()
            self._operation = Operation(
                id=uuid.uuid4().hex,
                kind=kind,
                state="running",
                dataset_id=dataset_id,
                episode_index=episode_index,
                started_at=datetime.now(timezone.utc).isoformat(),
            )
            self._thread = threading.Thread(target=self._watch, daemon=True, name="workspace-task")
            self._thread.start()
            return self.snapshot()

    def _watch(self):
        process = self._process
        assert process is not None and process.stdout is not None
        result_episode = None
        inference_finished = False
        try:
            for line in process.stdout:
                with self._lock:
                    self._logs.append(line.rstrip()[-1500:])
                    if self._operation.kind == "inference" and line.startswith('{"event":'):
                        try:
                            event = json.loads(line)
                            if event.get("event") == "inference_finished":
                                episode = event["episode"]
                                result_episode = LatestEpisode.model_validate(episode) if episode is not None else None
                                inference_finished = True
                            elif event.get("event") == "critical_phase_entered":
                                self._operation.critical_phase_marked = True
                        except (ValueError, KeyError):
                            pass
            code = process.wait()
            with self._lock:
                operation = self._operation
                assert operation is not None
                stopping = operation.state == "stopping"
                stopped_codes = (0, -signal.SIGINT, 130)
                if operation.kind == "inference" and not inference_finished:
                    stopped_codes = (0,)
                operation.state = (
                    "cancelled"
                    if stopping and code in stopped_codes
                    else "succeeded"
                    if code == 0
                    else "failed"
                )
                operation.return_code = code
                operation.result_episode = result_episode
                operation.finished_at = datetime.now(timezone.utc).isoformat()
        finally:
            process.stdout.close()
            with self._lock:
                control_dir = self._critical_phase_dir
                self._critical_phase_dir = None
                self._critical_phase_file = None
            if control_dir is not None:
                shutil.rmtree(control_dir, ignore_errors=True)

    def mark_critical_phase(self, operation_id: str) -> Operation:
        with self._lock:
            operation = self._operation
            if operation is None or operation.id != operation_id:
                raise ReplayError(404, "任务不存在或已被更新。")
            if operation.kind != "inference":
                raise ReplayError(422, "仅策略推理任务支持标记关键阶段。")
            if operation.state != "running":
                raise ReplayError(409, "推理任务未在运行中，无法标记关键阶段。")
            if not operation.critical_phase_marked:
                if self._critical_phase_file is None:
                    raise ReplayError(500, "推理任务未初始化关键阶段通道。")
                self._critical_phase_file.write_text("1\n", encoding="utf-8")
                operation.critical_phase_marked = True
                self._logs.append("已从网页标记进入关键阶段。")
            return self.snapshot()

    def stop(self, operation_id: str) -> Operation:
        with self._lock:
            operation = self._operation
            if operation is None or operation.id != operation_id:
                raise ReplayError(404, "任务不存在或已被更新。")
            if operation.kind == "delete" and operation.state in ACTIVE_STATES:
                raise ReplayError(409, "删除正在更新数据和编号，请等待完成。")
            if operation.state == "running":
                operation.state = "stopping"
                self._logs.append("正在请求停止；等待设备关闭及文件保存…")
                try:
                    os.killpg(self._process.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
            return self.snapshot()

    def close(self, timeout: float | None = 30):
        with self._lock:
            self._closed = True
            if self._operation and self._operation.kind != "delete":
                self.stop(self._operation.id)
            thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
