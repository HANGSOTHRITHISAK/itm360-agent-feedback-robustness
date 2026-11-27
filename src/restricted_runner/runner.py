# Verify a fresh Docker sandbox before sending it any untrusted code.

from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

from .guest import BOOTSTRAP

# Pin the interpreter image by content so a later image tag cannot change the runtime.
IMAGE = "python@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e"
MIB = 1024 * 1024
_EXECUTION_LOCK = threading.Lock()


class SandboxError(RuntimeError):
    """The sandbox could not be set up, verified, or cleaned up."""


@dataclasses.dataclass(frozen=True)
class Profile:
    # Resource and timeout limits for sandboxed execution.

    memory_bytes: int = 512 * MIB
    pids: int = 64
    work_bytes: int = 32 * MIB
    tmp_bytes: int = 16 * MIB
    shm_bytes: int = 16 * MIB
    timeout_seconds: float = 30
    startup_seconds: float = 15
    cleanup_seconds: float = 5
    output_bytes: int = MIB  # Independently for each stream.

    # Reject invalid resource limits before constructing a Docker command.
    def __post_init__(self):
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid limit: {field.name}")
            if not field.name.endswith("seconds") and not isinstance(value, int):
                raise ValueError(f"integer limit required: {field.name}")

    # Map each writable guest directory to its maximum size in bytes.
    @property
    def storage(self):
        return {"/work": self.work_bytes, "/tmp": self.tmp_bytes, "/dev/shm": self.shm_bytes}

    # Describe the resource settings that the running guest must observe.
    @property
    def guest_expectations(self):
        return {"cgroup": {"cpu.max": "100000 100000", "memory.max": str(self.memory_bytes),
                           "memory.swap.max": "0", "pids.max": str(self.pids)}, "storage": self.storage}


@dataclasses.dataclass(frozen=True)
class ExecutionRequest:
    code: str
    stdin: str = ""

    # Encode one newline-delimited request and enforce the transport size limit.
    def encode(self):
        if not isinstance(self.code, str) or not isinstance(self.stdin, str):
            raise ValueError("code and stdin must be strings")
        data = (json.dumps(dataclasses.asdict(self), ensure_ascii=True) + "\n").encode()
        if len(data) > MIB:
            raise ValueError("payload exceeds 1 MiB transport limit")
        return data


@dataclasses.dataclass(frozen=True)
class ExecutionResult:
    status: str
    exit_code: int
    stdout: str
    stderr: str
    stdout_bytes: int
    stderr_bytes: int
    elapsed_seconds: float
    oom_killed: bool
    cleanup_verified: bool
    container_name: str
    image_id: str
    docker_version: str
    profile: dict


class _Capture:
    def __init__(self, limit, handshake=False):
        self.limit = limit
        self.handshake = handshake
        self.ready = threading.Event()
        self.overflow = threading.Event()
        self.data = bytearray()
        self.total = 0
        self.header = None
        self.error = None

    # Drain a stream, keeping bounded output and counting every byte after the handshake.
    def read(self, stream):
        prefix = bytearray()
        try:
            while True:
                chunk = os.read(stream.fileno(), 8192)
                if not chunk:
                    break
                if self.handshake and self.header is None:
                    prefix.extend(chunk)
                    if b"\n" not in prefix:
                        if len(prefix) > 65536:
                            raise ValueError("oversized readiness record")
                        continue
                    line, chunk = bytes(prefix).split(b"\n", 1)
                    self.header = json.loads(line)
                    self.ready.set()
                self.total += len(chunk)
                self.data.extend(chunk[:max(0, self.limit - len(self.data))])
                if self.total > self.limit:
                    self.overflow.set()
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.ready.set()


class Runner:
    # Select a local daemon and share the execution lock across runner instances.
    def __init__(self, profile=None, endpoint=None):
        self.profile = profile or Profile()
        self.endpoint = endpoint or ("npipe:////./pipe/docker_engine" if os.name == "nt" else "unix:///var/run/docker.sock")
        allowed = {"unix:///var/run/docker.sock", "npipe:////./pipe/docker_engine", "npipe:////./pipe/dockerDesktopLinuxEngine"}
        if self.endpoint not in allowed:
            raise ValueError("only a local Docker endpoint is allowed")
        self.docker = shutil.which("docker")
        if not self.docker:
            raise SandboxError("Docker CLI unavailable")
        self._lock = _EXECUTION_LOCK

    # Run a bounded Docker CLI call and surface setup or daemon errors.
    def _call(self, args, timeout, check=True):
        try:
            result = subprocess.run(self._command + args, capture_output=True, timeout=max(0.01, timeout), env=self._env)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SandboxError(f"Docker {args[0]} failed: {exc}") from exc
        if check and result.returncode:
            # Return only the CLI error.
            raise SandboxError(f"Docker {args[0]} failed: {result.stderr.decode(errors='replace')[:2000]}")
        return result

    # Decode Docker metadata used to check the execution environment.
    def _json(self, args, timeout=None):
        try:
            return json.loads(self._call(args, timeout or self.profile.startup_seconds).stdout)
        except (ValueError, KeyError) as exc:
            raise SandboxError("invalid Docker metadata") from exc

    # Verify the local daemon and pinned image before creating a container.
    def _preflight(self):
        info = self._json(["info", "--format", "{{json .}}"])
        if info.get("OSType") != "linux" or str(info.get("CgroupVersion")) != "2":
            raise SandboxError("Linux Docker with cgroup v2 is required")
        if not any("name=seccomp" in item for item in info.get("SecurityOptions", [])):
            raise SandboxError("Docker seccomp support required")
        image = self._json(["image", "inspect", IMAGE])[0]
        if image.get("Os") != "linux" or image.get("Architecture") != "amd64" or IMAGE not in image.get("RepoDigests", []):
            raise SandboxError("pinned linux/amd64 image unavailable; pull it explicitly")
        self._image_id = image["Id"]
        self._version = self._json(["version", "--format", "{{json .Server.Version}}"])

    # Translate the profile into container settings and pass the expected limits to the guest.
    def _create_args(self, name):
        p = self.profile
        args = ["create", "--name", name, "--label", "itm360.restricted-runner=true", "--platform", "linux/amd64",
                "--pull", "never", "--interactive", "--init", "--runtime", "runc", "--network", "none",
                "--ipc", "private", "--cgroupns", "private", "--user", "65532:65532", "--read-only",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges=true", "--cpu-period", "100000",
                "--cpu-quota", "100000", "--memory", str(p.memory_bytes), "--memory-swap", str(p.memory_bytes),
                "--pids-limit", str(p.pids), "--log-driver", "none", "--ulimit", "core=0:0",
                "--workdir", "/work", "--entrypoint", "/usr/bin/env"]
        for target, size in p.storage.items():
            args += ["--tmpfs", f"{target}:rw,nosuid,nodev,noexec,size={size},uid=65532,gid=65532,mode=700"]
        # An empty Docker config prevents proxy injection. env -i clears image defaults.
        return args + [self._image_id, "-i", "PATH=/usr/local/bin:/usr/bin:/bin", "HOME=/work", "TMPDIR=/tmp", "LANG=C.UTF-8",
                       "/usr/local/bin/python", "-I", "-u", "-c", BOOTSTRAP, json.dumps(p.guest_expectations)]

    # Check what Docker actually configured before starting the guest.
    def _verify_config(self, obj):
        h, c, p = obj["HostConfig"], obj["Config"], self.profile
        exact = {"NetworkMode": "none", "IpcMode": "private", "CgroupnsMode": "private", "Privileged": False,
                 "ReadonlyRootfs": True, "CpuPeriod": 100000, "CpuQuota": 100000, "Memory": p.memory_bytes,
                 "MemorySwap": p.memory_bytes, "PidsLimit": p.pids, "Init": True, "Runtime": "runc"}
        if any(h.get(key) != value for key, value in exact.items()):
            raise SandboxError("Docker did not retain required isolation configuration")
        if c.get("User") != "65532:65532" or c.get("Tty") or obj.get("Image") != self._image_id:
            raise SandboxError("unexpected guest identity/image/TTY")
        if h.get("CapDrop") != ["ALL"] or h.get("CapAdd"):
            raise SandboxError("capability restriction missing")
        options = h.get("SecurityOpt", [])
        if "no-new-privileges=true" not in options or any("unconfined" in opt for opt in options):
            raise SandboxError("security restrictions missing")
        for field in ("Binds", "Devices", "DeviceRequests", "VolumesFrom", "Links", "ExtraHosts", "Mounts"):
            if h.get(field):
                raise SandboxError("forbidden host integration: " + field)
        if obj.get("Mounts") or c.get("Volumes") or h.get("PidMode") or h.get("UTSMode"):
            raise SandboxError("unexpected mounts or shared namespaces")
        if set(h.get("Tmpfs", {})) != set(p.storage) or h.get("LogConfig", {}).get("Type") != "none":
            raise SandboxError("storage/log restriction missing")
        allowed_env = {"PATH", "LANG", "PYTHON_VERSION", "PYTHON_SHA256", "GPG_KEY"}
        if any(item.split("=", 1)[0] not in allowed_env for item in c.get("Env", [])):
            raise SandboxError("unexpected container environment")

    # Remove this run's container and check that the daemon no longer lists it.
    def _cleanup(self, name):
        deadline = time.monotonic() + self.profile.cleanup_seconds
        self._call(["rm", "--force", name], deadline - time.monotonic(), check=False)
        remaining = self._call(["ps", "--all", "--quiet", "--filter", f"name=^/{name}$"], deadline - time.monotonic()).stdout
        if remaining.strip():
            raise SandboxError(f"cleanup could not be verified for {name}")

    # Execute one request and return the guest outcome with its resource and cleanup record.
    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        payload = request.encode()
        with self._lock, tempfile.TemporaryDirectory(prefix="itm360-docker-") as config:
            # Use a fresh Docker config for each execution.
            Path(config, "config.json").write_text("{}", encoding="utf-8")
            self._command = [self.docker, "--config", config, "--host", self.endpoint]
            self._env = {key: value for key, value in os.environ.items() if key not in
                         {"DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "DOCKER_TLS", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH"}}
            self._preflight()
            name = "itm360-sandbox-" + uuid.uuid4().hex
            proc = None
            threads = []
            out, err = _Capture(self.profile.output_bytes, True), _Capture(self.profile.output_bytes)
            started = time.monotonic()
            reason = None
            try:
                setup_deadline = time.monotonic() + self.profile.startup_seconds
                self._call(self._create_args(name), setup_deadline - time.monotonic())
                self._verify_config(self._json(["inspect", name], max(0.01, setup_deadline - time.monotonic()))[0])
                proc = subprocess.Popen(self._command + ["start", "--attach", "--interactive", name],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self._env)
                for capture, stream in ((out, proc.stdout), (err, proc.stderr)):
                    thread = threading.Thread(target=capture.read, args=(stream,), daemon=True)
                    thread.start()
                    threads.append(thread)
                # Wait for the guest's own checks before sending any program text.
                if not out.ready.wait(max(0, setup_deadline - time.monotonic())) or not isinstance(out.header, dict) or out.header.get("ready") is not True:
                    raise SandboxError(f"guest isolation preflight failed: {out.header or out.error or 'no readiness record'}")
                execution_started = time.monotonic()

                def send():
                    try:
                        proc.stdin.write(payload)
                        proc.stdin.close()
                    except (OSError, ValueError):
                        pass  # Unexpected exit is checked through daemon state below.

                writer = threading.Thread(target=send, daemon=True)
                writer.start()
                threads.append(writer)
                while True:
                    if out.overflow.is_set() or err.overflow.is_set():
                        reason = "output_limit"
                        break
                    if time.monotonic() - execution_started >= self.profile.timeout_seconds:
                        reason = "timeout"
                        break
                    if proc.poll() is not None:
                        break
                    time.sleep(0.01)
                if reason:
                    self._call(["kill", "--signal", "KILL", name], self.profile.cleanup_seconds, check=False)
                state = self._json(["inspect", name])[0]["State"]
                if state["Running"]:
                    raise SandboxError("container remains running after termination")
                if state.get("Error"):
                    raise SandboxError("container runtime error: " + state["Error"])
                for thread in threads[:2]:
                    thread.join(timeout=1)
                if any(thread.is_alive() for thread in threads[:2]):
                    raise SandboxError("attached output streams did not close")
                if out.error or err.error:
                    raise SandboxError("output capture failure")
                if out.overflow.is_set() or err.overflow.is_set():
                    reason = "output_limit"
                # Use the daemon's exit and memory status to distinguish program errors from resource limits.
                status = reason or ("memory_limit" if state["OOMKilled"] else "ok" if state["ExitCode"] == 0 else "program_error")
                result = ExecutionResult(status, state["ExitCode"], out.data.decode(errors="replace"), err.data.decode(errors="replace"),
                                         out.total, err.total, time.monotonic() - started, state["OOMKilled"], True,
                                         name, self._image_id, self._version, dataclasses.asdict(self.profile))
            finally:
                try:
                    self._cleanup(name)
                finally:
                    if proc is not None:
                        if proc.poll() is None:
                            proc.kill()
                        proc.wait(timeout=self.profile.cleanup_seconds)
                        for thread in threads:
                            thread.join(timeout=1)
                        for stream in (proc.stdin, proc.stdout, proc.stderr):
                            if stream is not None:
                                stream.close()
            return result
