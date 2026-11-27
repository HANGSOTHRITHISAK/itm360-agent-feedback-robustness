# Unit tests for the review response parser and pinned EvalPlus oracle.

import importlib.util
import unittest

from feedback_robustness.oracle import load_pinned_oracle, score_outputs
from feedback_robustness.prompts import parse_review

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
INITIAL = "def foo(x):\n    return x + 1"


class ParserTests(unittest.TestCase):
    def test_keep_action(self):
        parsed = parse_review("KEEP", "foo", INITIAL, truncated=False)
        self.assertEqual(parsed["action"], "KEEP")
        self.assertEqual(parsed["code"], INITIAL)
        self.assertEqual(parsed["revision_kind"], "keep")

    def test_revise_and_revision_alias(self):
        response = "REVISION\n```python\ndef foo(x):\n    return x + 2\n```"
        parsed = parse_review(response, "foo", INITIAL, truncated=False)
        self.assertEqual(parsed["action"], "REVISE")
        self.assertEqual(parsed["revision_kind"], "structural_change")

    def test_ast_noop_detected(self):
        response = 'REVISE\n```python\ndef foo(x):\n    """Added docstring."""\n    return x + 1\n```'
        parsed = parse_review(response, "foo", INITIAL, truncated=False)
        self.assertEqual(parsed["revision_kind"], "ast_noop")

    def test_truncated_or_malformed_rejected(self):
        with self.assertRaises(ValueError):
            parse_review("KEEP", "foo", INITIAL, truncated=True)
        with self.assertRaises(ValueError):
            parse_review("KEEP\nextra text", "foo", INITIAL, truncated=False)
        with self.assertRaises(ValueError):
            parse_review("MAYBE\n```python\ndef foo(x): return x\n```", "foo", INITIAL, truncated=False)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class OracleTests(unittest.TestCase):
    def test_exact_float_type_and_order_semantics(self):
        step = load_pinned_oracle()
        cases = [
            (1, 1, True),
            (1.0000005, 1.0, True),
            (1.01, 1.0, False),
            ([1.0000005, 2.0], [1.0, 2.0], True),
            ((1.0000005,), [1.0], False),
            (1, 1.0000005, False),
            (1, 1.0, True),
            ([1.0], [1.0, 2.0], False),
        ]
        for out, exp, passed in cases:
            self.assertIs(step(out, exp, 0)[0], passed)

        # The first comparison changes the tolerance that the second comparison receives.
        actual = [{"ok": True, "value": 1}, {"ok": True, "value": [2.0000005]}]
        expected = [{"ok": True, "value": 1.0000005}, {"ok": True, "value": [2]}]
        outcomes, atol = score_outputs(actual, expected, 0, step_fn=step)
        self.assertEqual(outcomes, [False, True])
        self.assertEqual(atol, 1e-6)


if __name__ == "__main__":
    unittest.main()
