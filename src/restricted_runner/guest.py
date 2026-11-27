# Trusted bootstrap, sent as an interpreter argument (never a repository mount).

# The guest checks its limits and reports readiness before the host sends the program.
BOOTSTRAP = r'''
import json, os, pathlib, sys

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

try:
    expected = json.loads(sys.argv[1])
    require(sys.version_info[:3] == (3, 12, 14), "guest Python version")
    require(os.getuid() == 65532 and os.getgid() == 65532, "unprivileged identity")
    status = dict(line.split(":", 1) for line in pathlib.Path("/proc/self/status").read_text().splitlines() if ":" in line)
    require(status["NoNewPrivs"].strip() == "1", "no-new-privileges")
    require(status["Seccomp"].strip() == "2", "seccomp filter")
    for field in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"):
        require(int(status[field].strip(), 16) == 0, field)
    cg = pathlib.Path("/sys/fs/cgroup")
    require(os.statvfs(cg).f_flag & os.ST_RDONLY, "read-only cgroup control mount")
    for field, value in expected["cgroup"].items():
        require((cg / field).read_text().strip() == value, "cgroup " + field)
    require(os.statvfs("/").f_flag & os.ST_RDONLY, "read-only root")
    mounts = [line.split() for line in pathlib.Path("/proc/self/mountinfo").read_text().splitlines()]
    for target, size in expected["storage"].items():
        mount = next(m for m in mounts if m[4] == target)
        require(mount[mount.index("-") + 1] == "tmpfs", "tmpfs " + target)
        require(all(flag in mount[5].split(",") for flag in ("nosuid", "nodev", "noexec")), "tmpfs flags")
        fs = os.statvfs(target)
        require(fs.f_blocks * fs.f_frsize <= size, "storage size " + target)
    require(set(os.listdir("/sys/class/net")) == {"lo"}, "network interfaces")
    require(not any(pathlib.Path(p).exists() for p in ("/var/run/docker.sock", "/workspace", "/host", "/dev/nvidia0")), "forbidden host paths")
    require(set(os.environ) <= {"PATH", "HOME", "TMPDIR", "LANG", "LC_CTYPE"}, "environment allowlist")
    print(json.dumps({"ready": True, "python": sys.version.split()[0]}), flush=True)
except Exception as exc:
    print(json.dumps({"ready": False, "error": str(exc)}), flush=True)
    sys.exit(125)

# Only read untrusted input after the host has accepted the readiness record.
payload = json.loads(sys.stdin.buffer.readline(1048577))
require(set(payload) == {"code", "stdin"}, "payload fields")
require(isinstance(payload["code"], str) and isinstance(payload["stdin"], str), "payload types")
pathlib.Path("/work/program.py").write_text(payload["code"], encoding="utf-8")
pathlib.Path("/work/input.txt").write_text(payload["stdin"], encoding="utf-8")
fd = os.open("/work/input.txt", os.O_RDONLY)
os.dup2(fd, 0)
os.close(fd)
os.execv(sys.executable, [sys.executable, "-I", "-u", "/work/program.py"])
'''
