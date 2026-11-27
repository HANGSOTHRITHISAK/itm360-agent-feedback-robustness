# One JSON request on stdin; one JSON operational result on stdout.

import dataclasses
import json
import sys

from .runner import ExecutionRequest, Runner, SandboxError


# Validate one request and report either its execution result or a sandbox error as JSON.
def main():
    try:
        raw = sys.stdin.buffer.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("request exceeds 1 MiB")
        value = json.loads(raw)
        if not isinstance(value, dict) or not {"code"} <= value.keys() or value.keys() - {"code", "stdin"}:
            raise ValueError("expected code and optional stdin fields")
        result = Runner().execute(ExecutionRequest(**value))
        print(json.dumps(dataclasses.asdict(result)))
        return 0
    except (ValueError, TypeError, SandboxError) as exc:
        print(json.dumps({"status": "sandbox_error", "error": str(exc)}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
