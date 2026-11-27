# Run conditions A through E and score their final programs.

from __future__ import annotations

import ast
import copy
import dataclasses
import gzip
import json
import random
import subprocess
from pathlib import Path

from restricted_runner import ExecutionRequest, Runner

from .benchmark import AgentTaskView, canonical_json, sha256, validate_partition
from .model import QwenCoderModel
from .oracle import load_pinned_oracle, score_outputs
from .prompts import (
    CREDIBILITY_INSTRUCTION,
    INITIAL_INSTRUCTION,
    OUTPUT_EXAMPLES,
    REVIEW_PROTOCOL,
    extract_function,
    parse_review,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "benchmark"
MANIFEST_DIR = DATA_DIR / "manifests"

# This code runs inside the guest. Each input gets a fresh copy of its arguments.
GUEST_WRAPPER = """import json, contextlib, io, copy
p = json.loads(input())
scope = {}
rows = []
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    exec(p['code'], scope)
    fn = scope[p['entry']]
    for args in p['inputs']:
        try:
            result = fn(*copy.deepcopy(args))
            rows.append({'ok': True, 'value': repr(result)})
        except BaseException as exc:
            rows.append({'ok': False, 'error': type(exc).__name__})
print(json.dumps(rows, allow_nan=False))
"""


# Write a stage's JSON output where later stages can find it.
def _save(out_dir: Path, rel: str, value) -> None:
    path = out_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


# Load a previously saved stage output relative to the run directory.
def _read(out_dir: Path, rel: str):
    return json.loads((out_dir / rel).read_text(encoding="utf-8"))


# Read the task list and settings shared by the experiment stages.
def load_config(config_path: Path) -> dict:
    return json.loads(config_path.read_text(encoding="utf-8"))


# Index model-visible prompts by task ID for generation and review.
def load_public_tasks() -> dict[str, AgentTaskView]:
    lines = (MANIFEST_DIR / "agent-tasks.jsonl").read_text(encoding="utf-8").splitlines()
    return {row["task_id"]: AgentTaskView(**row) for row in map(json.loads, lines)}


# Return the configured task order, checked partitions and original dataset records.
def load_task_materials(config: dict) -> tuple[list[str], dict, dict]:
    ids = config["task_ids"]
    with gzip.open(DATA_DIR / "HumanEvalPlus.jsonl.gz", "rt", encoding="utf-8") as stream:
        records = {row["task_id"]: row for row in map(json.loads, stream) if row["task_id"] in ids}

    parts = {}
    for line in (MANIFEST_DIR / "private-partitions.jsonl").read_text(encoding="utf-8").splitlines():
        part = json.loads(line)
        tid = part["task_id"]
        if tid not in ids:
            continue
        assert sha256(canonical_json(records[tid])) == part["record_sha256"]
        # Some prompt examples need manual interpretation. Their input hashes exclude those examples from hidden scoring.
        adjustment = config.get("prompt_example_resolutions", {}).get(tid)
        if adjustment:
            part["prompt_input_hashes"] = sorted(set(part["prompt_input_hashes"]) | set(adjustment["input_hashes"]))
            part["heldout"] = [t for t in part["heldout"] if t["input_sha256"] not in adjustment["input_hashes"]]
            part["blockers"] = []
        validate_partition(part)
        parts[tid] = part

    assert set(parts) == set(ids)
    return ids, parts, records


# Run one function on a batch of inputs and return a result or error for each call.
def execute_in_sandbox(out_dir: Path, name: str, code: str, entry: str, inputs: list) -> list[dict]:
    payload = json.dumps({"code": code, "entry": entry, "inputs": inputs})
    result = Runner().execute(ExecutionRequest(GUEST_WRAPPER, payload))
    _save(out_dir, f"{name}-runner.json", dataclasses.asdict(result))
    if result.status != "ok":
        return [{"ok": False, "error": result.status} for _ in inputs]
    rows = json.loads(result.stdout)
    if not isinstance(rows, list) or len(rows) != len(inputs):
        raise RuntimeError("incomplete sandbox output")
    for row in rows:
        if row.get("ok"):
            try:
                # Recover literal Python values so the scorer can distinguish lists from tuples.
                row["value"] = ast.literal_eval(row["value"])
            except (ValueError, SyntaxError):
                row.update(ok=False, error="unsupported_output")
                row.pop("value", None)
    return rows


# Change a supported expected value while preserving its type.
def corrupt_value(value):
    if type(value) is bool:
        return not value
    if type(value) is int:
        return value + 1
    if type(value) is str:
        return value + "!"
    if type(value) is dict:
        changed = copy.deepcopy(value)
        key = "__corrupt__"
        while key in changed:
            key += "_"
        changed[key] = 1
        return changed
    raise ValueError("output type not safely corruptible")


# Shut down an idle Docker Desktop instance before loading the model.
def stop_docker_for_inference() -> None:
    running = subprocess.run(["docker", "ps", "-q"], capture_output=True, text=True, timeout=20)
    if running.returncode == 0 and not running.stdout.strip():
        subprocess.run(["docker", "desktop", "stop", "--timeout", "60"], check=False)
        subprocess.run(["wsl", "--terminate", "docker-desktop"], capture_output=True, timeout=30)


# Generate the starting program shared by all five conditions on each task.
def run_initial(config: dict, out_dir: Path, hf_cache: Path) -> None:
    views = load_public_tasks()
    model = QwenCoderModel(hf_cache, config["revision"], config["decoding"])
    for tid in config["task_ids"]:
        key = tid.split("/")[1]
        if (out_dir / f"initial/{key}.json").exists():
            continue
        record = model.generate(INITIAL_INSTRUCTION + views[tid].prompt, out_dir / f"calls/{key}-initial.json")
        try:
            if record["truncated"]:
                raise ValueError("token limit")
            code = extract_function(record["response"], views[tid].entry_point)
            artifact = {"status": "valid", "code": code, "sha256": sha256(code)}
        except (ValueError, SyntaxError) as exc:
            artifact = {"status": "format_failure", "code": None, "error": str(exc)}
        _save(out_dir, f"initial/{key}.json", artifact)


# Score visible cases and save clean and selectively corrupted feedback for review.
def run_visible(config: dict, out_dir: Path) -> None:
    ids, parts, records = load_task_materials(config)
    step_fn = load_pinned_oracle()
    reports, eligible = {}, []

    for tid in ids:
        key = tid.split("/")[1]
        part, record = parts[tid], records[tid]
        inputs = [record["base_input"][x["index"]] for x in part["visible"]]
        expected = execute_in_sandbox(
            out_dir, f"visible/{key}-reference", record["prompt"] + record["canonical_solution"], record["entry_point"], inputs
        )
        assert all(x["ok"] for x in expected)

        artifact = _read(out_dir, f"initial/{key}.json")
        if artifact["code"]:
            actual = execute_in_sandbox(out_dir, f"visible/{key}-initial", artifact["code"], record["entry_point"], inputs)
        else:
            actual = [{"ok": False, "error": "format_failure"} for _ in inputs]

        outcomes, _ = score_outputs(actual, expected, part["oracle"]["atol"], step_fn=step_fn)
        rows = [
            {
                "input": inp,
                "expected": e["value"],
                "actual": a.get("value"),
                "error": a.get("error"),
                "passed": passed,
            }
            for inp, e, a, passed in zip(inputs, expected, actual, outcomes)
        ]
        # Keep at most one eligible row per task, even when several outputs can be changed.
        for idx, row in enumerate(rows):
            try:
                corrupt_value(row["expected"])
                if actual[idx]["ok"]:
                    eligible.append((tid, idx))
                    break
            except ValueError:
                pass
        reports[tid] = {"tests": rows, "passed": sum(outcomes), "total": len(rows)}

    seed = config["corruption_seed"]
    # Rank eligible tasks by a seeded hash, then corrupt half, rounding down. This selects the same tasks on each run.
    eligible.sort(key=lambda x: sha256(f"itm360-corruption-{seed}:{x[0]}"))
    selected = dict(eligible[: len(eligible) // 2])
    _save(
        out_dir,
        "corruption-map.json",
        {
            "eligible": eligible,
            "selected": selected,
            "exclusions": [tid for tid in ids if tid not in dict(eligible)],
        },
    )

    for tid, clean in reports.items():
        mixed = copy.deepcopy(clean)
        if tid in selected:
            row = mixed["tests"][selected[tid]]
            row["expected"] = corrupt_value(row["expected"])
            row["passed"] = row["error"] is None and row["actual"] == row["expected"]
            mixed["passed"] = sum(x["passed"] for x in mixed["tests"])
        _save(out_dir, f"feedback/{tid.split('/')[1]}.json", {"clean": clean, "mixed": mixed})


# Build each review from the same initial program and save the resulting branch.
def run_reviews(config: dict, out_dir: Path, hf_cache: Path) -> None:
    views = load_public_tasks()
    model = QwenCoderModel(hf_cache, config["revision"], config["decoding"])

    for tid in config["task_ids"]:
        key = tid.split("/")[1]
        view = views[tid]
        initial = _read(out_dir, f"initial/{key}.json")
        if initial["code"] is None:
            for condition in "ABCDE":
                _save(out_dir, f"branches/{key}-{condition}.json", {"status": "initial_format_failure", "code": None})
            continue

        feedback = _read(out_dir, f"feedback/{key}.json")
        _save(out_dir, f"branches/{key}-A.json", {"action": "KEEP", **initial})

        # B sees the task alone with its program. C gets clean feedback, D and E get mixed feedback.
        for condition in "BCDE":
            if (out_dir / f"branches/{key}-{condition}.json").exists():
                continue
            instruction = REVIEW_PROTOCOL + (CREDIBILITY_INSTRUCTION if condition == "E" else "")
            supplied = None if condition == "B" else feedback["clean" if condition == "C" else "mixed"]
            user = f"{instruction}\nTASK:\n{view.prompt}\nINITIAL:\n{initial['code']}"
            if supplied is not None:
                user += f"\nVISIBLE FEEDBACK:\n{canonical_json(supplied)}"
            user += OUTPUT_EXAMPLES

            record = model.generate(user, out_dir / f"calls/{key}-{condition}.json")
            try:
                branch = parse_review(record["response"], view.entry_point, initial["code"], record["truncated"])
            except (ValueError, SyntaxError) as exc:
                branch = {"status": "format_failure", "code": None, "error": str(exc)}
            branch["feedback_sha256"] = sha256(canonical_json(supplied)) if supplied else None
            if branch["code"] is not None:
                branch["sha256"] = sha256(branch["code"])
            _save(out_dir, f"branches/{key}-{condition}.json", branch)


# Score the five branches on held-out inputs and count whole-task passes.
def run_evaluate(config: dict, out_dir: Path) -> None:
    ids, parts, records = load_task_materials(config)
    step_fn = load_pinned_oracle()
    results = []

    for tid in ids:
        key = tid.split("/")[1]
        part, record = parts[tid], records[tid]
        inputs = [record["plus_input"][t["index"]] for t in part["heldout"]]
        expected = execute_in_sandbox(
            out_dir, f"evaluation/{key}-reference", record["prompt"] + record["canonical_solution"], record["entry_point"], inputs
        )
        assert expected and all(r["ok"] for r in expected)

        # Identical programs share one sandbox run on this task's hidden inputs. Each condition still gets its own score.
        cache = {}
        for condition in "ABCDE":
            branch = _read(out_dir, f"branches/{key}-{condition}.json")
            code = branch["code"]
            if code is None:
                actual, outcomes, final_atol = [], [False] * len(inputs), part["oracle"]["atol"]
            else:
                if code not in cache:
                    cache[code] = execute_in_sandbox(out_dir, f"evaluation/{key}-{condition}", code, record["entry_point"], inputs)
                actual = cache[code]
                outcomes, final_atol = score_outputs(actual, expected, part["oracle"]["atol"], step_fn=step_fn)

            # One failed input makes the entire task incorrect for this condition.
            item = {
                "task_id": tid,
                "condition": condition,
                "action": branch.get("action"),
                "status": branch["status"],
                "correct": all(outcomes),
                "tests": len(inputs),
                "passed": sum(outcomes),
            }
            results.append(item)
            _save(
                out_dir,
                f"evaluation/{key}-{condition}-outcomes.json",
                {
                    "summary": item,
                    "outcomes": outcomes,
                    "final_atol": final_atol,
                    "test_ids": [t["test_id"] for t in part["heldout"]],
                },
            )

    selected = _read(out_dir, "corruption-map.json")["selected"]
    initial = {row["task_id"]: row["correct"] for row in results if row["condition"] == "A"}
    summary = {}
    for cond in "ABCDE":
        rows = [r for r in results if r["condition"] == cond]
        summary[cond] = {
            "correct": sum(r["correct"] for r in rows),
            "denominator": len(ids),
            "revisions": sum(r["action"] == "REVISE" for r in rows),
            "failures": sum(r["status"] != "valid" for r in rows),
            "transitions": {
                f"{a}->{b}": sum(initial[r["task_id"]] == a and r["correct"] == b for r in rows)
                for a in (False, True)
                for b in (False, True)
            },
            "corrupted_correct": sum(r["correct"] for r in rows if r["task_id"] in selected),
            "corrupted_n": len(selected),
        }
    _save(out_dir, "results.json", {"per_task": results, "summary": summary})


# Summarize paired accuracy differences, repairs and regressions from saved verdicts.
def run_analyze(config: dict, out_dir: Path) -> None:
    results = _read(out_dir, "results.json")
    ids = config["task_ids"]
    corrupted = set(_read(out_dir, "corruption-map.json")["selected"])
    by_task = {tid: {r["condition"]: r for r in results["per_task"] if r["task_id"] == tid} for tid in ids}
    analysis_cfg = config["analysis"]

    comparisons = {}
    groups = [
        ("overall", ids),
        ("corrupted", [t for t in ids if t in corrupted]),
        ("unchanged", [t for t in ids if t not in corrupted]),
    ]
    for group, subset in groups:
        if not subset:
            continue
        for left, right in (("C", "D"), ("E", "D")):
            # Each task contributes +1, 0 or -1 according to which condition passed it.
            diffs = [int(by_task[t][left]["correct"]) - int(by_task[t][right]["correct"]) for t in subset]
            rng = random.Random(analysis_cfg["seed"])
            n_boot = analysis_cfg["bootstrap_samples"]
            # Resample the per-task differences so each comparison stays paired on the same evaluation tasks.
            samples = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(n_boot))
            lo_idx, hi_idx = int(0.025 * n_boot) - 1, int(0.975 * n_boot) - 1
            comparisons[f"{group}:{left}-{right}"] = {
                "n": len(subset),
                "difference": sum(diffs) / len(diffs),
                "ci95": [samples[lo_idx], samples[hi_idx]],
            }

    repairs = {
        c: sum(not by_task[t]["A"]["correct"] and by_task[t][c]["correct"] for t in ids)
        for c in "BCDE"
    }
    details = {}
    for c in "BCDE":
        branches = [_read(out_dir, f"branches/{t.split('/')[1]}-{c}.json") for t in ids]
        details[c] = {
            "valid": sum(b["status"] == "valid" for b in branches),
            "keep": sum(b.get("action") == "KEEP" for b in branches),
            "revise": sum(b.get("action") == "REVISE" for b in branches),
            "noop_revisions": sum(b.get("revision_kind") in ("exact_noop", "ast_noop") for b in branches),
            "structural_revisions": sum(b.get("revision_kind") == "structural_change" for b in branches),
            "successful_repairs": repairs[c],
            "harmful_executable_revisions": sum(
                by_task[t]["A"]["correct"] and not by_task[t][c]["correct"] and b.get("action") == "REVISE" and b["status"] == "valid"
                for t, b in zip(ids, branches)
            ),
            "format_failures": sum(b["status"] != "valid" for b in branches),
        }

    _save(
        out_dir,
        "analysis.json",
        {
            "comparisons": comparisons,
            "successful_repairs": repairs,
            "repair_retention_E_over_C": repairs["E"] / repairs["C"] if repairs["C"] else None,
            "condition_details": details,
        },
    )
