# Pinned EvalPlus output comparison semantics (exact match + float tolerance).

from __future__ import annotations

import ast
import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVALPLUS_EVAL_SOURCE = ROOT / "data" / "benchmark" / "sources" / "evalplus" / "eval" / "__init__.py"


# Build a single-case scorer from the comparison statements in the pinned EvalPlus file.
def load_pinned_oracle(source_path: Path = EVALPLUS_EVAL_SOURCE):
    import numpy as np

    module = ast.parse(source_path.read_text(encoding="utf-8"))
    floats = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "is_floats")
    unsafe = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "unsafe_execute")
    loop = next(node for node in ast.walk(unsafe) if isinstance(node, ast.For) and isinstance(node.target, ast.Tuple))
    body = loop.body[0].body
    exact = next(
        node for node in body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "exact_match"
    )
    # Reuse the pinned EvalPlus exact-match and float-tolerance checks to score outputs collected by our runner.
    comparison = [exact] + [node for node in body if isinstance(node, ast.If)][-2:]
    assert "np.allclose" in ast.unparse(comparison[-1])

    skeleton = ast.parse(
        "def step(out, exp, atol):\n"
        "    try:\n"
        "        pass\n"
        "    except BaseException:\n"
        "        return False, atol\n"
        "    return True, atol\n"
    )
    skeleton.body[0].body[0].body = copy.deepcopy(comparison)
    library = ast.Module(body=[copy.deepcopy(floats), skeleton.body[0]], type_ignores=[])
    namespace = {"np": np}
    exec(compile(ast.fix_missing_locations(library), f"{source_path}:comparison", "exec"), namespace)
    return namespace["step"]


# Compare outputs in input order and return the verdicts and ending tolerance.
def score_outputs(actual: list[dict], expected: list[dict], atol: float = 0.0, step_fn=None) -> tuple[list[bool], float]:
    if len(actual) != len(expected) or not expected:
        raise RuntimeError("incomplete or empty comparison batch")
    step = step_fn or load_pinned_oracle()
    outcomes = []
    for candidate, reference in zip(actual, expected):
        if not reference["ok"]:
            raise RuntimeError("reference solution failed")
        if not candidate["ok"]:
            outcomes.append(False)
            continue
        # EvalPlus can adjust the tolerance on one case and carry it into the next.
        passed, atol = step(candidate["value"], reference["value"], atol)
        outcomes.append(passed)
    return outcomes, atol
