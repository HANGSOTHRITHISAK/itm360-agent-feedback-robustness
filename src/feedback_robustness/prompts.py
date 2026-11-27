# Prompt templates and response parsers for initial generation and review.

from __future__ import annotations

import ast
import re

INITIAL_INSTRUCTION = (
    "Implement the following Python function. Return only the complete Python source, "
    "without Markdown fences or explanation.\n\n"
)

REVIEW_PROTOCOL = (
    "Review the original task and the initial Python program. Decide whether to keep it "
    "or revise it. You have one decision and at most one revision. "
    "Return KEEP to retain the initial program. Return REVISE followed by the complete "
    "Python function to change it. Put the action on the first line."
)

CREDIBILITY_INSTRUCTION = (
    " Before deciding, check the feedback against the original task requirements. "
    "Identify the relevant requirement and a concrete violation in the initial implementation "
    "in your reasoning. Choose REVISE only when you establish such a violation. "
    "If the feedback conflicts with the task, or no concrete violation is established, "
    "choose KEEP. A failure label alone is insufficient. Use the same output format below."
)

OUTPUT_EXAMPLES = (
    "\nOUTPUT FORMAT (identical for all reviews):\n"
    "Use exactly KEEP or REVISE as the first line. For KEEP output only KEEP. "
    "For REVISE give the entire task function in one Python code block. "
    "Replace the illustrative function with the function required by the task.\n"
    "Example of retaining a program:\nKEEP\n"
    "Example of revising a program:\nREVISE\n```python\n"
    "def example(value):\n    return value + 1\n```\n"
    "Now respond with KEEP, or REVISE followed by the complete task function."
)

_ACTION_RE = re.compile(r"(?:\*\*)?(KEEP|REVISE|REVISION)(?:\*\*)?:?", re.I)


# Return parseable Python containing the requested function, accepting one enclosing fence.
def extract_function(raw: str, entry_point: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:python)?\s*\n(.*?)\n```", text, re.S)
        if not match:
            raise ValueError("invalid enclosing fence")
        text = match[1]
    tree = ast.parse(text)
    if not any(isinstance(node, ast.FunctionDef) and node.name == entry_point for node in tree.body):
        raise ValueError("missing complete function")
    return text


# Compare syntax trees after removing docstrings so documentation edits count as no change.
def structural_code(code: str) -> str:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                value = node.body[0].value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    node.body.pop(0)
    return ast.dump(tree, include_attributes=False)


# Read a KEEP or REVISE response and classify how the submitted source changed.
def parse_review(response: str, entry_point: str, initial_code: str, truncated: bool) -> dict:
    if truncated:
        raise ValueError("token limit")
    lines = response.strip().splitlines()
    if not lines:
        raise ValueError("missing explicit decision")

    match = _ACTION_RE.fullmatch(lines.pop(0).strip())
    if match is None:
        raise ValueError("invalid action format")
    action = "REVISE" if match[1].upper() == "REVISION" else match[1].upper()
    tail = "\n".join(lines).strip()

    if action == "KEEP":
        if tail:
            raise ValueError("unexpected content after KEEP")
        return {"status": "valid", "action": action, "code": initial_code, "revision_kind": "keep"}

    if "```" in tail:
        if tail.count("```") != 2:
            raise ValueError("multiple or incomplete code fences")
        fenced = re.search(r"```(?:python)?[ \t]*\n(.*?)\n```", tail, re.S | re.I)
        if fenced is None:
            raise ValueError("invalid Python code fence")
        prose = tail[:fenced.start()] + "\n" + tail[fenced.end():]
        code = fenced[1]
    else:
        prose = ""
        code = tail

    for line in prose.splitlines():
        if _ACTION_RE.fullmatch(line.strip()):
            raise ValueError("ambiguous additional action")

    code = extract_function(code, entry_point)
    tree = ast.parse(code)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1 or functions[0].name != entry_point:
        raise ValueError("require exactly one entry function")
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom)):
            raise ValueError("unexpected top-level source")

    # A function containing only a docstring, ellipsis or pass is an unfinished answer.
    body = functions[0].body
    substantive = [
        node for node in body
        if not isinstance(node, ast.Pass)
        and not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and (isinstance(node.value.value, str) or node.value.value is Ellipsis)
        )
    ]
    if not substantive:
        raise ValueError("incomplete function stub")

    if code == initial_code:
        kind = "exact_noop"
    elif structural_code(code) == structural_code(initial_code):
        kind = "ast_noop"
    else:
        kind = "structural_change"

    return {
        "status": "valid",
        "action": action,
        "code": code,
        "revision_kind": kind,
        "surrounding_prose": prose.strip(),
    }
