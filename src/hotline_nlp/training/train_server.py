"""Hardened training execution server.

Security & reliability guarantees:
1. Strict script whitelist validation (no path traversal or arbitrary command execution).
2. API key authentication read exclusively from HOTLINE_NLP_TRAIN_API_KEY env var.
3. GPU concurrency lock (max_concurrent_jobs) preventing multi-job CUDA OOM.
4. Guaranteed subprocess log file descriptor cleanup via background reaper thread.
"""

from __future__ import annotations

import hmac
import logging
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from hotline_nlp.config import AppConfig, TrainingConfig, load_config

logger = logging.getLogger(__name__)


@dataclass
class TrainingJob:
    job_id: str
    script: str
    args: list[str]
    log_path: str
    status: str = "running"  # "running" | "succeeded" | "failed"
    return_code: int | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    pid: int | None = None


class TrainingManager:
    """Thread-safe training job manager with whitelist, GPU lock, and safe log_fp cleanup."""

    def __init__(self, config: TrainingConfig) -> None:
        self._config = config
        self._allowed = set(config.allowed_scripts)
        self._scripts_dir = Path(config.scripts_dir).resolve()
        self._log_dir = Path(config.log_dir)
        self._lock = threading.Lock()
        self._jobs: dict[str, TrainingJob] = {}
        self._active_count = 0

    def validate_script(self, script_name: str) -> Path:
        """Strictly validate script against whitelist and prevent path traversal."""
        if not script_name or "/" in script_name or "\\" in script_name or ".." in script_name:
            raise ValueError(f"Invalid script name: {script_name!r}")
        if script_name not in self._allowed:
            raise PermissionError(f"Script {script_name!r} is not in allowed_scripts whitelist")
        script_path = (self._scripts_dir / script_name).resolve()
        if script_path.parent != self._scripts_dir:
            raise PermissionError("Path traversal detected")
        if not script_path.exists():
            raise FileNotFoundError(f"Script not found: {script_path}")
        return script_path

    def start_job(self, script_name: str, extra_args: list[str] | None = None) -> TrainingJob:
        script_path = self.validate_script(script_name)
        args = list(extra_args or [])

        with self._lock:
            if self._active_count >= self._config.max_concurrent_jobs:
                raise RuntimeError(
                    f"GPU busy: max_concurrent_jobs={self._config.max_concurrent_jobs} reached"
                )
            self._active_count += 1

        job_id = uuid.uuid4().hex[:12]
        self._log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self._log_dir / f"{job_id}_{script_name}.log"
        log_fp: IO[str] | None = None

        try:
            log_fp = log_path.open("w", encoding="utf-8")
            cmd = [sys.executable, str(script_path), *args]
            proc = subprocess.Popen(
                cmd,
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                text=True,
                env=os.environ.copy(),
            )
        except Exception:
            if log_fp is not None:
                log_fp.close()
            with self._lock:
                self._active_count = max(0, self._active_count - 1)
            raise

        job = TrainingJob(
            job_id=job_id,
            script=script_name,
            args=args,
            log_path=str(log_path),
            pid=proc.pid,
        )
        with self._lock:
            self._jobs[job_id] = job

        # Reaper thread ensures proc.wait() completes, log_fp is closed, and GPU lock is released
        reaper = threading.Thread(
            target=self._reap_process,
            args=(job, proc, log_fp),
            daemon=True,
            name=f"train-reaper-{job_id}",
        )
        reaper.start()
        return job

    def _reap_process(
        self,
        job: TrainingJob,
        proc: subprocess.Popen[str],
        log_fp: IO[str],
    ) -> None:
        try:
            rc = proc.wait()
            with self._lock:
                job.return_code = rc
                job.status = "succeeded" if rc == 0 else "failed"
                job.finished_at = time.time()
        finally:
            try:
                log_fp.close()
            except Exception:
                logger.warning("Failed closing log file for job %s", job.job_id, exc_info=True)
            with self._lock:
                self._active_count = max(0, self._active_count - 1)

    def get_job(self, job_id: str) -> TrainingJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[TrainingJob]:
        with self._lock:
            return list(self._jobs.values())


class StartTrainRequest(BaseModel):
    script: str = Field(..., description="Whitelisted training script basename")
    args: list[str] = Field(default_factory=list, description="CLI arguments passed to the script")


def _verify_api_key(provided_key: str | None) -> None:
    expected = os.environ.get("HOTLINE_NLP_TRAIN_API_KEY", "")
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Training server API key not configured (set HOTLINE_NLP_TRAIN_API_KEY)",
        )
    if not provided_key or not hmac.compare_digest(provided_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


def create_train_app(config: AppConfig | None = None) -> FastAPI:
    cfg = config or load_config()
    manager = TrainingManager(cfg.training)
    app = FastAPI(title="Hotline NLP Training Server", version="0.1.0")
    app.state.training_manager = manager

    @app.post("/train/start")
    def start_training(
        payload: StartTrainRequest,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify_api_key(x_api_key)
        try:
            job = manager.start_job(payload.script, payload.args)
        except (ValueError, PermissionError) as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

        return {
            "job_id": job.job_id,
            "script": job.script,
            "status": job.status,
            "pid": job.pid,
            "log_path": job.log_path,
        }

    @app.get("/train/jobs/{job_id}")
    def get_job_status(
        job_id: str,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify_api_key(x_api_key)
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return {
            "job_id": job.job_id,
            "script": job.script,
            "status": job.status,
            "return_code": job.return_code,
            "pid": job.pid,
            "log_path": job.log_path,
        }

    return app
