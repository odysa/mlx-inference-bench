"""Server lifecycle. One ServerHandle per engine config.

Spawns subprocess, polls a readiness endpoint, owns SIGTERM/SIGKILL on stop.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import httpx
import psutil

log = logging.getLogger(__name__)


@dataclass
class EngineSpec:
    name: str
    type: str
    cmd: List[str]
    ready_endpoint: str = "/v1/models"
    env: Dict[str, str] = field(default_factory=dict)
    pull_first: Optional[str] = None
    workdir: Optional[str] = None


class ServerStartupError(RuntimeError):
    pass


class ServerHandle:
    def __init__(
        self,
        spec: EngineSpec,
        host: str,
        port: int,
        ready_timeout: float = 300.0,
        log_dir: Optional[str] = None,
    ):
        self.spec = spec
        self.host = host
        self.port = port
        self.ready_timeout = ready_timeout
        self.log_dir = log_dir

        self.proc: Optional[subprocess.Popen[bytes]] = None
        self.model_load_seconds: Optional[float] = None
        self._log_fh = None

    @property
    def pid(self) -> int:
        if self.proc is None:
            raise RuntimeError("server not started")
        return self.proc.pid

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _open_log(self) -> int:
        if self.log_dir is None:
            return subprocess.DEVNULL  # type: ignore[return-value]
        os.makedirs(self.log_dir, exist_ok=True)
        path = os.path.join(self.log_dir, f"{self.spec.name}.log")
        self._log_fh = open(path, "ab", buffering=0)
        return self._log_fh.fileno()

    def _run_pull(self) -> None:
        """Engine-specific pre-launch work (e.g. `ollama pull qwen3:8b`)."""
        if self.spec.type != "ollama" or not self.spec.pull_first:
            return
        env = os.environ.copy()
        env.update(self.spec.env)
        log.info("ollama pull %s", self.spec.pull_first)
        r = subprocess.run(
            ["ollama", "pull", self.spec.pull_first],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if r.returncode != 0:
            raise ServerStartupError(f"ollama pull failed: {r.stdout.decode(errors='replace')[-500:]}")

    def start(self) -> None:
        env = os.environ.copy()
        env.update(self.spec.env)
        # Reduce MLX debug noise; respected by mlx-based engines.
        env.setdefault("MLX_METAL_DEBUG", "0")

        if self.spec.type == "ollama":
            self._run_pull()

        fd = self._open_log()
        t0 = time.time()
        try:
            self.proc = subprocess.Popen(
                self.spec.cmd,
                cwd=self.spec.workdir,
                env=env,
                stdout=fd,
                stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,  # own process group for clean teardown
            )
        except FileNotFoundError as e:
            raise ServerStartupError(f"engine binary not found: {e}") from e

        log.info("started %s pid=%d cmd=%s", self.spec.name, self.proc.pid, " ".join(self.spec.cmd))

        try:
            self._wait_ready(t0)
        except ServerStartupError:
            self.stop()
            raise

    def _wait_ready(self, t0: float) -> None:
        url = self.base_url + self.spec.ready_endpoint
        deadline = t0 + self.ready_timeout
        backoff = 0.5
        while time.time() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise ServerStartupError(
                    f"{self.spec.name} exited early with code {self.proc.returncode}"
                )
            try:
                r = httpx.get(url, timeout=5.0)
                if r.status_code < 500:
                    # llama.cpp /health returns 200 only when ready; OpenAI /v1/models is 200 when loaded.
                    self.model_load_seconds = time.time() - t0
                    log.info("%s ready in %.1fs", self.spec.name, self.model_load_seconds)
                    return
            except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError, httpx.TimeoutException):
                pass
            time.sleep(backoff)
            backoff = min(backoff * 1.2, 2.0)
        raise ServerStartupError(f"{self.spec.name} did not become ready within {self.ready_timeout}s")

    def stop(self, grace_seconds: float = 10.0) -> None:
        if self.proc is None:
            return
        pgid = None
        try:
            pgid = os.getpgid(self.proc.pid)
        except (ProcessLookupError, OSError):
            pass

        # Capture children before killing root, so we can chase orphans.
        children: List[psutil.Process] = []
        try:
            children = psutil.Process(self.proc.pid).children(recursive=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGTERM)
            else:
                self.proc.terminate()
        except (ProcessLookupError, OSError):
            pass

        try:
            self.proc.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            log.warning("%s did not exit on SIGTERM; SIGKILL", self.spec.name)
            try:
                if pgid is not None:
                    os.killpg(pgid, signal.SIGKILL)
                else:
                    self.proc.kill()
            except (ProcessLookupError, OSError):
                pass
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass

        # Reap orphans (e.g. ollama runner).
        for c in children:
            try:
                if c.is_running():
                    c.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None
        self.proc = None


def render_cmd(template: List[str], substitutions: Dict[str, str]) -> List[str]:
    """Replace {key} placeholders in a cmd template."""
    out = []
    for part in template:
        for k, v in substitutions.items():
            part = part.replace("{" + k + "}", str(v))
        out.append(part)
    return out
