# Synthetic payloads always go through Docker; never exec them on the host.
#
# Run with PYTHONPATH=src python -m unittest discover -s tests -v.

import json
import os
import subprocess
import unittest
from unittest import mock

from restricted_runner import ExecutionRequest, Profile, Runner, SandboxError


class InterfaceTests(unittest.TestCase):
    def test_invalid_payload_and_limits(self):
        with self.assertRaises(ValueError):
            ExecutionRequest(123).encode()
        with self.assertRaises(ValueError):
            ExecutionRequest("x" * (1024 * 1024)).encode()
        for value in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Profile(timeout_seconds=value)

    def test_remote_daemon_rejected(self):
        with self.assertRaises(ValueError):
            Runner(endpoint="tcp://example.invalid:2375")


class DockerTests(unittest.TestCase):
    # Send each synthetic program through the same container interface used for evaluation.
    def run_code(self, code, *, profile=None, stdin=""):
        result = Runner(profile).execute(ExecutionRequest(code, stdin))
        self.assertTrue(result.cleanup_verified)
        # Independent daemon query, using the exact name returned by the runner.
        remaining = subprocess.run(["docker", "--host=" + Runner().endpoint, "ps", "-aq", "--filter",
                                    "name=^/" + result.container_name + "$"], check=True, capture_output=True, timeout=5)
        self.assertEqual(remaining.stdout.strip(), b"")
        self.assertLessEqual(len(result.stdout.encode()), result.profile["output_bytes"])
        self.assertLessEqual(len(result.stderr.encode()), result.profile["output_bytes"])
        return result

    def test_normal_execution_and_structured_input(self):
        result = self.run_code("import json; print(json.dumps({'answer': int(input()) + 1}))", stdin="41\n")
        self.assertEqual(result.status, "ok")
        self.assertEqual(json.loads(result.stdout), {"answer": 42})

    def test_fresh_container_and_storage(self):
        first = self.run_code("from pathlib import Path; Path('/work/marker').write_text('x')")
        second = self.run_code("from pathlib import Path; print(Path('/work/marker').exists())")
        self.assertNotEqual(first.container_name, second.container_name)
        self.assertEqual(second.stdout.strip(), "False")

    def test_program_failure(self):
        result = self.run_code("raise RuntimeError('synthetic failure')")
        self.assertEqual(result.status, "program_error")
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("synthetic failure", result.stderr)

    def test_infinite_loop_timeout_and_cleanup(self):
        result = self.run_code("while True: pass", profile=Profile(timeout_seconds=0.5))
        self.assertEqual(result.status, "timeout")
        self.assertNotEqual(result.exit_code, 0)

    def test_excessive_memory(self):
        result = self.run_code("x = bytearray(700 * 1024 * 1024)")
        self.assertEqual(result.status, "memory_limit")
        self.assertTrue(result.oom_killed)

    def test_excessive_processes_and_cleanup(self):
        result = self.run_code("""
import errno, os, time
children = []
try:
    for _ in range(200):
        pid = os.fork()
        if pid == 0:
            time.sleep(60)
            os._exit(0)
        children.append(pid)
except OSError as exc:
    assert exc.errno == errno.EAGAIN, exc
    print('pids-blocked', len(children), flush=True)
finally:
    for pid in children:
        os.kill(pid, 9)
    for pid in children:
        os.waitpid(pid, 0)
""")
        self.assertEqual(result.status, "ok")
        self.assertIn("pids-blocked", result.stdout)
        self.assertLess(int(result.stdout.split()[-1]), 64)

    def test_detached_children_die_on_timeout(self):
        result = self.run_code("""
import os, time
if os.fork() == 0:
    os.setsid()
    print('detached-child', flush=True)
while True:
    time.sleep(1)
""", profile=Profile(timeout_seconds=0.7))
        self.assertEqual(result.status, "timeout")
        self.assertIn("detached-child", result.stdout)

    def test_children_die_when_parent_exits(self):
        result = self.run_code("""
import os, time
if os.fork() == 0:
    os.setsid()
    time.sleep(60)
else:
    print('parent-exiting', flush=True)
    os._exit(0)
""", profile=Profile(timeout_seconds=2))
        self.assertEqual(result.status, "ok")
        self.assertIn("parent-exiting", result.stdout)

    def test_stdout_and_stderr_limits(self):
        for fd in (1, 2):
            with self.subTest(fd=fd):
                result = self.run_code(f"import os\nwhile True: os.write({fd}, b'x' * 8192)")
                self.assertEqual(result.status, "output_limit")
                count = result.stdout_bytes if fd == 1 else result.stderr_bytes
                self.assertGreater(count, 1024 * 1024)

    def test_network_access_denied(self):
        result = self.run_code("""
import socket
sock = socket.socket()
sock.settimeout(1)
try:
    sock.connect(('1.1.1.1', 80))
except OSError:
    print('network-denied')
else:
    raise AssertionError('network access succeeded')
""")
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.stdout.strip(), "network-denied")

    def test_filesystem_escape_and_forbidden_paths(self):
        result = self.run_code("""
import pathlib
for path in ('/workspace', '/host', '/var/run/docker.sock', '/dev/nvidia0', '/work/README.md'):
    assert not pathlib.Path(path).exists(), path
for path in ('/escape', '/etc/hosts', '/sys/fs/cgroup/memory.max', '/proc/1/root/escape'):
    try:
        pathlib.Path(path).write_text('escape')
    except OSError:
        pass
    else:
        raise AssertionError(path)
print('filesystem-denied')
""")
        self.assertEqual(result.status, "ok")
        self.assertIn("filesystem-denied", result.stdout)

    def test_bounded_writable_storage(self):
        result = self.run_code("""
import errno
for target in ('/work', '/tmp', '/dev/shm'):
    try:
        with open(target + '/fill', 'wb', buffering=0) as stream:
            for _ in range(80):
                stream.write(b'x' * 1024 * 1024)
    except OSError as exc:
        assert exc.errno == errno.ENOSPC, exc
        print(target + ':full')
    else:
        raise AssertionError('unbounded storage')
""")
        self.assertEqual(result.status, "ok")
        self.assertEqual(len(result.stdout.splitlines()), 3)

    def test_no_inherited_secrets(self):
        with mock.patch.dict(os.environ, {"RUNNER_SYNTHETIC_SECRET": "must-not-enter-guest"}):
            result = self.run_code("import os; assert 'RUNNER_SYNTHETIC_SECRET' not in os.environ; print('clean-env')")
        self.assertEqual(result.status, "ok")

    def test_missing_seccomp_fails_closed(self):
        runner = Runner()
        with mock.patch.object(runner, "_json", return_value={"OSType": "linux", "CgroupVersion": "2", "SecurityOptions": []}):
            with self.assertRaisesRegex(SandboxError, "seccomp"):
                runner.execute(ExecutionRequest("raise AssertionError('must not execute')"))

    def test_wrong_runtime_controls_fail_before_payload(self):
        # Actual restricted container, but expect a different enforced cgroup value.
        # Readiness must reject it before any payload is sent.
        with mock.patch.object(Profile, "guest_expectations", new_callable=mock.PropertyMock,
                               return_value={"cgroup": {"memory.max": "1"}, "storage": {}}):
            with self.assertRaisesRegex(SandboxError, "guest isolation preflight"):
                Runner().execute(ExecutionRequest("raise AssertionError('must not execute')"))

    def test_cleanup_failure_is_not_success(self):
        runner = Runner()
        original = runner._cleanup

        def clean_then_report_failure(name):
            original(name)
            raise SandboxError("synthetic cleanup verification failure")

        with mock.patch.object(runner, "_cleanup", side_effect=clean_then_report_failure):
            with self.assertRaisesRegex(SandboxError, "cleanup verification"):
                runner.execute(ExecutionRequest("print('ok')"))

    def test_daemon_configuration_mismatch_fails_closed(self):
        runner = Runner()
        original = runner._json

        def altered_metadata(args, timeout=None):
            result = original(args, timeout)
            if args[0] == "inspect":
                result[0]["HostConfig"]["ReadonlyRootfs"] = False
            return result

        with mock.patch.object(runner, "_json", side_effect=altered_metadata):
            with self.assertRaisesRegex(SandboxError, "required isolation configuration"):
                runner.execute(ExecutionRequest("raise AssertionError('must not execute')"))


if __name__ == "__main__":
    unittest.main()
