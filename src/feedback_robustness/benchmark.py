# HumanEval+ task partitioning, deterministic ordering, and leakage validation.

from __future__ import annotations

import ast
import dataclasses
import doctest
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass

# The seed and domain label fix the task order independently of the dataset's row order.
SEED = 20261030
DOMAIN = "itm360-dev-task-order-v1"
COMMIT = "e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2"
MAX_LINE_BYTES = 4 * 1024 * 1024
MAX_DATA_BYTES = 64 * 1024 * 1024
MAX_TASKS = 1024
INPUT_RULE = "structural-type-aware-v1"


class BenchmarkError(ValueError):
    """Raised when benchmark data or partitions fail validation."""


# Use one JSON spelling for each record so its hash survives a change in key order.
def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


# Hash text using the same encoding as the benchmark manifests.
def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Check the expected digest length before comparing a manifest entry.
def require_hash(value, name, length=64):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{" + str(length) + "}", value):
        raise BenchmarkError(f"invalid hash for {name}")


# Parse one record, rejecting duplicate fields and nonfinite numbers.
def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise BenchmarkError("duplicate JSON field")
            result[key] = value
        return result

    def constant(value):
        raise BenchmarkError(f"nonfinite JSON constant: {value}")

    try:
        value = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
        canonical_json(value)
        return value
    except (ValueError, TypeError, RecursionError) as exc:
        raise BenchmarkError("invalid benchmark JSON") from exc


# Tag each argument recursively so True, 1 and 1.0 have distinct test identities.
def typed_value(value):
    if value is None:
        return ["none"]
    if type(value) is bool:
        return ["bool", value]
    if type(value) is int:
        return ["int", str(value)]
    if type(value) is float and math.isfinite(value):
        return ["float", value.hex() if value != 0 else "0x0.0p+0"]
    if type(value) is str:
        return ["str", value]
    if type(value) in (list, tuple):
        return [type(value).__name__, [typed_value(x) for x in value]]
    if type(value) is dict:
        items = [[typed_value(k), typed_value(v)] for k, v in value.items()]
        return ["dict", sorted(items, key=lambda item: canonical_json(item[0]))]
    raise BenchmarkError("unsupported input type or nonfinite value")


# Identify a complete call by its ordered, type-tagged arguments.
def input_hash(arguments):
    if type(arguments) not in (list, tuple):
        raise BenchmarkError("test inputs must be argument sequences")
    return sha256(canonical_json(["args", [typed_value(x) for x in arguments]]))


# Rank task IDs by a seeded digest to reproduce the development split.
def development_order(task_ids, seed=SEED):
    ids = tuple(task_ids)
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r"HumanEval/\d+", x) for x in ids):
        raise BenchmarkError("invalid or duplicate task IDs")
    return tuple(
        sorted(
            ids,
            key=lambda task_id: (
                sha256(canonical_json({"domain": DOMAIN, "seed": seed, "task_id": task_id})),
                task_id,
            ),
        )
    )


# Read literal values and previously bound names from an example's syntax tree.
def _literal(node, bindings):
    if isinstance(node, ast.Name) and node.id in bindings:
        return bindings[node.id]
    if isinstance(node, ast.Constant):
        typed_value(node.value)
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [_literal(x, bindings) for x in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else values
    if isinstance(node, ast.Dict) and all(x is not None for x in node.keys):
        return {_literal(k, bindings): _literal(v, bindings) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _literal(node.operand, bindings)
        if type(value) not in (int, float):
            raise BenchmarkError("non-numeric literal sign")
        return -value if isinstance(node.op, ast.USub) else value
    raise BenchmarkError("prompt example requires nonliteral evaluation")


# Put positional arguments, keywords and defaults in function-signature order.
def _arguments(call, function, bindings):
    if function.args.vararg or function.args.kwarg or function.args.kwonlyargs:
        raise BenchmarkError("unsupported prompt signature")
    names = [x.arg for x in function.args.posonlyargs + function.args.args]
    if len(call.args) > len(names):
        raise BenchmarkError("too many prompt arguments")
    values = {name: _literal(value, bindings) for name, value in zip(names, call.args)}
    for keyword in call.keywords:
        if keyword.arg not in names or keyword.arg in values:
            raise BenchmarkError("ambiguous prompt keyword argument")
        values[keyword.arg] = _literal(keyword.value, bindings)
    for name, default in zip(names[len(names) - len(function.args.defaults):], function.args.defaults):
        if name not in values:
            values[name] = _literal(default, bindings)
    if set(values) != set(names):
        raise BenchmarkError("incomplete prompt call")
    return [values[name] for name in names]


# Yield complete calls from prose, including calls containing quoted parentheses.
def _call_texts(text, entry_point):
    for match in re.finditer(r"\b" + re.escape(entry_point) + r"\s*\(", text):
        depth, quote, escaped = 1, None, False
        for index in range(match.end(), len(text)):
            char = text[index]
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
            elif char in "\"'":
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    yield text[match.start():index + 1]
                    break
        else:
            raise BenchmarkError("unbalanced prompt example")


# Return the example input hashes and any cases that need manual review.
def prompt_examples(prompt, entry_point):
    # Extract literal example inputs from a task docstring without executing code.
    problems, hashes, bindings = [], set(), {}
    try:
        tree = ast.parse(prompt)
        functions = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == entry_point]
        if len(functions) != 1:
            raise BenchmarkError("entry point missing or ambiguous in prompt")
        function = functions[0]
        doc = ast.get_docstring(function, clean=False) or ""
        # Read the original spelling so an escape inside an example survives parsing the docstring.
        if function.body and isinstance(function.body[0], ast.Expr) and isinstance(function.body[0].value, ast.Constant):
            segment = ast.get_source_segment(prompt, function.body[0].value) or ""
            opening = re.match(r'(?i)(?:r|u)?("""|\x27\x27\x27)', segment)
            if opening:
                doc = segment[opening.end():-len(opening.group(1))]
        examples = doctest.DocTestParser().get_examples(doc)
        calls_seen = 0
        for example in examples:
            example_tree = ast.parse(example.source)
            for statement in example_tree.body:
                try:
                    for node in ast.walk(statement):
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == entry_point:
                            calls_seen += 1
                            hashes.add(input_hash(_arguments(node, function, bindings)))
                    if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
                        bindings[statement.targets[0].id] = _literal(statement.value, bindings)
                except BenchmarkError:
                    problems.append("nonliteral_or_ambiguous_doctest_input")
        # Some tasks describe calls in ordinary text outside the interactive examples.
        prose = "\n".join(line for line in doc.splitlines() if not line.lstrip().startswith((">>>", "...")))
        for text in _call_texts(prose, entry_point):
            calls_seen += 1
            try:
                call = ast.parse(text, mode="eval").body
                hashes.add(input_hash(_arguments(call, function, {})))
            except (BenchmarkError, SyntaxError, TypeError, ValueError):
                problems.append("nonliteral_or_ambiguous_prose_input")
        for match in re.finditer(r"\bFor\s+(\w+)\s*=\s*(.*?)\s+the output\b", prose, re.I):
            calls_seen += 1
            try:
                call = ast.Call(
                    func=ast.Name(id=entry_point),
                    args=[],
                    keywords=[ast.keyword(arg=match.group(1), value=ast.parse(match.group(2), mode="eval").body)],
                )
                hashes.add(input_hash(_arguments(call, function, {})))
            except (BenchmarkError, SyntaxError, TypeError, ValueError):
                problems.append("nonliteral_or_ambiguous_named_prose_input")
        if re.search(r"\bexamples?\b|\binput\s*:", doc, re.I) and not calls_seen:
            problems.append("unresolved_example_notation")
    except (SyntaxError, ValueError, TypeError, BenchmarkError) as exc:
        problems.append("prompt_parse_requires_review:" + type(exc).__name__)
    return tuple(sorted(hashes)), tuple(sorted(set(problems)))


# Record how EvalPlus compares outputs and flag tasks needing a special scoring rule.
def oracle_contract(entry_point, atol):
    if type(atol) not in (int, float) or not math.isfinite(atol) or atol < 0:
        raise BenchmarkError("invalid EvalPlus tolerance")
    return {
        "evalplus_commit": COMMIT,
        "dataset": "humaneval",
        "atol": atol,
        "entry_point": entry_point,
        "profile": "polynomial_residual" if entry_point == "find_zero" else "upstream_exact_and_float_tolerance",
        "blockers": ["find_zero_special_oracle"] if entry_point == "find_zero" else [],
    }


# Build one task's visible and held-out test lists from their original row indices.
def partition_record(record):
    required = {"task_id", "prompt", "entry_point", "canonical_solution", "contract", "base_input", "plus_input", "atol"}
    if not isinstance(record, dict) or not required <= record.keys():
        raise BenchmarkError("incomplete benchmark schema")
    if not re.fullmatch(r"HumanEval/\d+", record["task_id"]):
        raise BenchmarkError("invalid task identity")
    for name in ("prompt", "entry_point", "canonical_solution", "contract"):
        if not isinstance(record[name], str) or (name != "contract" and not record[name].strip()):
            raise BenchmarkError(f"invalid benchmark text field: {name}")
    if not record["entry_point"].isidentifier():
        raise BenchmarkError("invalid entry point")
    if type(record["base_input"]) is not list or type(record["plus_input"]) is not list:
        raise BenchmarkError("invalid input collection")

    prompt_hashes, problems = prompt_examples(record["prompt"], record["entry_point"])
    base_hashes = [input_hash(value) for value in record["base_input"]]
    all_base = set(base_hashes)

    # Use the first three distinct base inputs in their original order for feedback.
    visible, seen = [], set()
    for index, identity in enumerate(base_hashes):
        if identity not in seen and len(visible) < 3:
            visible.append({"index": index, "input_sha256": identity})
        seen.add(identity)

    # Keep hidden inputs distinct from every base test and prompt example, including base tests omitted from the visible report.
    heldout, seen_plus = [], set()
    counts = {"base_overlap": 0, "prompt_overlap": 0, "duplicate_plus": 0}
    for index, value in enumerate(record["plus_input"]):
        identity = input_hash(value)
        reason = (
            "base_overlap" if identity in all_base
            else "prompt_overlap" if identity in prompt_hashes
            else "duplicate_plus" if identity in seen_plus
            else None
        )
        if reason:
            counts[reason] += 1
        else:
            heldout.append({"index": index, "input_sha256": identity})
        seen_plus.add(identity)

    oracle = oracle_contract(record["entry_point"], record["atol"])
    blockers = list(problems) + oracle["blockers"]
    if not visible:
        blockers.append("empty_visible")
    if not heldout:
        blockers.append("empty_heldout")

    task_id = record["task_id"]
    for source, items in (("base", visible), ("plus", heldout)):
        for item in items:
            item["test_id"] = f"{task_id}/{source}/{item['index']}/{item['input_sha256']}"

    return {
        "task_id": task_id,
        "record_sha256": sha256(canonical_json(record)),
        "prompt_sha256": sha256(record["prompt"]),
        "entry_point": record["entry_point"],
        "base_count": len(base_hashes),
        "base_unique": len(all_base),
        "plus_count": len(record["plus_input"]),
        "all_base_hashes": sorted(all_base),
        "prompt_input_hashes": list(prompt_hashes),
        "visible": visible,
        "heldout": heldout,
        "removed": counts,
        "oracle": oracle,
        "blockers": sorted(set(blockers)),
        "input_rule": INPUT_RULE,
    }


@dataclass(frozen=True, slots=True)
class AgentTaskView:
    task_id: str
    prompt: str
    entry_point: str
    prompt_sha256: str


# Expose the prompt and function name to the model while keeping test inputs private.
def agent_view(record) -> AgentTaskView:
    return AgentTaskView(record["task_id"], record["prompt"], record["entry_point"], sha256(record["prompt"]))


# Check source indices, test identities and exclusion rules for a usable partition.
def validate_partition(partition):
    visible, heldout = partition["visible"], partition["heldout"]
    if partition.get("input_rule") != INPUT_RULE or not re.fullmatch(r"HumanEval/\d+", partition["task_id"]):
        raise BenchmarkError("invalid partition identity rule")
    for field in ("record_sha256", "prompt_sha256"):
        require_hash(partition[field], field)
    for field in ("all_base_hashes", "prompt_input_hashes"):
        hashes = partition[field]
        if hashes != sorted(set(hashes)):
            raise BenchmarkError("noncanonical or duplicate exclusion hashes")
        for value in hashes:
            require_hash(value, field)
    if not 1 <= len(visible) <= 3 or not heldout or partition["blockers"]:
        raise BenchmarkError("partition is empty or has unresolved blockers")
    for source, items, bound in (("base", visible, partition["base_count"]), ("plus", heldout, partition["plus_count"])):
        indices = []
        for item in items:
            if set(item) != {"index", "input_sha256", "test_id"} or type(item["index"]) is not int or not 0 <= item["index"] < bound:
                raise BenchmarkError("invalid source input index")
            require_hash(item["input_sha256"], "input identity")
            expected = f"{partition['task_id']}/{source}/{item['index']}/{item['input_sha256']}"
            if item["test_id"] != expected:
                raise BenchmarkError("test identity mismatch")
            indices.append(item["index"])
        if indices != sorted(set(indices)):
            raise BenchmarkError("source order changed or indices duplicated")
    vh = {x["input_sha256"] for x in visible}
    hh = {x["input_sha256"] for x in heldout}
    if len(vh) != len(visible) or len(hh) != len(heldout):
        raise BenchmarkError("duplicate partition inputs")
    if not vh <= set(partition["all_base_hashes"]) or hh & (set(partition["all_base_hashes"]) | set(partition["prompt_input_hashes"])):
        raise BenchmarkError("partition leakage between visible/prompt and heldout tests")
    if partition["oracle"]["evalplus_commit"] != COMMIT or partition["oracle"]["blockers"]:
        raise BenchmarkError("unsupported oracle")


# Stream the dataset into public prompts and private tests, returning a summary of both.
def build_catalog(stream, private_output, public_output, provenance, guard=lambda: None, development_count=20):
    summaries, material_hashes, ids = [], [], set()
    byte_hash = hashlib.sha256()
    total = 0
    for number in range(MAX_TASKS + 1):
        guard()
        line = stream.readline(MAX_LINE_BYTES + 1)
        if not line:
            break
        total += len(line)
        if number == MAX_TASKS or len(line) > MAX_LINE_BYTES or total > MAX_DATA_BYTES:
            raise BenchmarkError("benchmark size bound exceeded")
        byte_hash.update(line)
        if not line.strip():
            raise BenchmarkError("unexpected blank benchmark record")
        record = strict_json(line)
        part = partition_record(record)
        if part["task_id"] in ids:
            raise BenchmarkError("duplicate catalog task")
        ids.add(part["task_id"])
        material_hashes.append((part["task_id"], part["record_sha256"]))
        private_line = canonical_json(part)
        private_output.write(private_line + "\n")
        public_output.write(canonical_json(dataclasses.asdict(agent_view(record))) + "\n")
        summaries.append({
            "task_id": part["task_id"],
            "partition_sha256": sha256(private_line),
            "prompt_sha256": part["prompt_sha256"],
            "entry_point": part["entry_point"],
            "base_count": part["base_count"],
            "plus_count": part["plus_count"],
            "visible_count": len(part["visible"]),
            "heldout_count": len(part["heldout"]),
            "prompt_input_count": len(part["prompt_input_hashes"]),
            "removed": part["removed"],
            "blockers": part["blockers"],
            "oracle_profile": part["oracle"]["profile"],
        })
        if number % 16 == 0:
            time.sleep(0.005)
    if len(ids) < development_count:
        raise BenchmarkError("catalog too small for development split")
    order = development_order(ids)
    # Reserve the first ranked tasks for development before filtering final candidates.
    dev = order[:development_count]
    potential = tuple(x for x in order[development_count:] if not next(s for s in summaries if s["task_id"] == x)["blockers"])
    return {
        "provenance": provenance,
        "jsonl_sha256": byte_hash.hexdigest(),
        "jsonl_bytes": total,
        "catalog_sha256": sha256(canonical_json(sorted(material_hashes))),
        "task_count": len(ids),
        "selection": {"domain": DOMAIN, "seed": SEED, "ordering": list(order), "development_count": development_count},
        "development_ids": list(dev),
        "potential_final_ids": list(potential),
        "blocked_non_development_ids": [x for x in order[development_count:] if x not in potential],
        "tasks": summaries,
        "input_rule": INPUT_RULE,
    }


# Rebuild the split and cross-check both manifests against the saved review.
def verify_review(review, expected_sha256, private_stream, public_stream):
    require_hash(expected_sha256, "review")
    if sha256(canonical_json(review)) != expected_sha256:
        raise BenchmarkError("review hash mismatch")
    if review["provenance"]["evalplus_commit"] != COMMIT:
        raise BenchmarkError("unexpected EvalPlus commit")
    by_id = {row["task_id"]: row for row in review["tasks"]}
    if len(by_id) != review["task_count"] or len(by_id) != len(review["tasks"]):
        raise BenchmarkError("incomplete or duplicate task summaries")
    ordering = development_order(by_id)
    dev_count = review["selection"]["development_count"]
    if review["selection"]["ordering"] != list(ordering):
        raise BenchmarkError("task ordering mismatch")
    if review["development_ids"] != list(ordering[:dev_count]):
        raise BenchmarkError("development split mismatch")
    potential = [x for x in ordering[dev_count:] if not by_id[x]["blockers"]]
    if review["potential_final_ids"] != potential or set(potential) & set(review["development_ids"]):
        raise BenchmarkError("dev/final split overlap")

    seen, material = set(), []
    for line in private_stream:
        part = strict_json(line)
        task_id = part["task_id"]
        if task_id in seen or task_id not in by_id or sha256(canonical_json(part)) != by_id[task_id]["partition_sha256"]:
            raise BenchmarkError("private manifest mismatch")
        seen.add(task_id)
        material.append((task_id, part["record_sha256"]))
        if not part["blockers"]:
            validate_partition(part)
    if seen != set(by_id) or sha256(canonical_json(sorted(material))) != review["catalog_sha256"]:
        raise BenchmarkError("private manifest incomplete or catalog hash mismatch")

    seen = set()
    for line in public_stream:
        view = strict_json(line)
        if set(view) != {"task_id", "prompt", "entry_point", "prompt_sha256"}:
            raise BenchmarkError("unexpected field in public task view")
        if view["task_id"] in seen or view["task_id"] not in by_id or sha256(view["prompt"]) != view["prompt_sha256"]:
            raise BenchmarkError("public task view mismatch")
        summary = by_id[view["task_id"]]
        if view["prompt_sha256"] != summary["prompt_sha256"] or view["entry_point"] != summary["entry_point"]:
            raise BenchmarkError("public task does not match catalog")
        seen.add(view["task_id"])
    if seen != set(by_id):
        raise BenchmarkError("public task view incomplete")
