# Unit tests for HumanEval+ partitioning, prompt parsing, and catalog verification.

import copy
import gzip
import hashlib
import io
import unittest
from unittest import mock

from feedback_robustness.benchmark import (
    COMMIT,
    BenchmarkError,
    build_catalog,
    canonical_json,
    development_order,
    input_hash,
    oracle_contract,
    partition_record,
    prompt_examples,
    sha256,
    strict_json,
    validate_partition,
    verify_review,
)
from feedback_robustness.prepare_benchmark import HashingReader, verify_source_bytes


# Build a tiny task with deliberate duplicates across the prompt, base and extra tests.
def make_record(number=0, prompt=None):
    return {
        "task_id": f"HumanEval/{number}",
        "entry_point": "answer",
        "atol": 0,
        "prompt": prompt or 'def answer(x):\n    """Return x.\n    >>> answer(2)\n    2\n    """\n',
        "contract": "",
        "canonical_solution": "raise AssertionError('never execute reference')",
        "base_input": [[0], [1], [1]],
        "plus_input": [[1], [2], [2], [3]],
    }


# Create both in-memory manifests so tests can alter one without touching benchmark files.
def make_catalog():
    material = b"".join((canonical_json(make_record(i)) + "\n").encode() for i in range(24))
    private, public = io.StringIO(), io.StringIO()
    review = build_catalog(io.BytesIO(material), private, public, {"evalplus_commit": COMMIT})
    return material, review, private.getvalue(), public.getvalue()


class InputIdentityTests(unittest.TestCase):
    def test_types_and_order_are_distinct(self):
        values = ([True], [1], [1.0], ["1"], [[1]], [(1,)], [1, 2], [2, 1])
        self.assertEqual(len({input_hash(x) for x in values}), len(values))
        self.assertEqual(input_hash([{"a": 1, "b": 2}]), input_hash([{"b": 2, "a": 1}]))
        self.assertEqual(input_hash([0.0]), input_hash([-0.0]))

    def test_nonfinite_and_invalid_json_rejected(self):
        for value in ([float("nan")], [float("inf")], [{1, 2}], "not args"):
            with self.assertRaises(BenchmarkError):
                input_hash(value)
        for text in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}', "bad"):
            with self.assertRaises(BenchmarkError):
                strict_json(text)


class PromptExtractionTests(unittest.TestCase):
    def test_escaped_newline_parsed_without_execution(self):
        prompt = 'def answer(text):\n    """\n    >>> answer("a\\nb")\n    "a\\nb"\n    """\n'
        hashes, blockers = prompt_examples(prompt, "answer")
        self.assertFalse(blockers)
        self.assertEqual(hashes, (input_hash(["a\nb"]),))

    def test_named_literal_prose_example(self):
        prompt = 'def answer(num):\n    """Examples:\n    For num = "AB" the output should be 1.\n    """\n'
        hashes, blockers = prompt_examples(prompt, "answer")
        self.assertFalse(blockers)
        self.assertEqual(set(hashes), {input_hash(["AB"])})

    def test_nonliteral_calls_never_execute(self):
        prompt = 'def answer(x):\n    """Example:\n    >>> answer(__import__("os").system("noop"))\n    None\n    """\n'
        with mock.patch("os.system", side_effect=AssertionError("must not execute")):
            hashes, blockers = prompt_examples(prompt, "answer")
        self.assertFalse(hashes)
        self.assertTrue(blockers)


class PartitionAndCatalogTests(unittest.TestCase):
    def test_visible_order_and_overlap_removal(self):
        rec = make_record()
        rec["base_input"] = [[0], [1], [1], [4], [5]]
        rec["plus_input"] = [[5], [2], [3], [3]]
        part = partition_record(rec)
        self.assertEqual([x["index"] for x in part["visible"]], [0, 1, 3])
        self.assertEqual([x["index"] for x in part["heldout"]], [2])
        self.assertEqual(part["removed"], {"base_overlap": 1, "prompt_overlap": 1, "duplicate_plus": 1})
        validate_partition(part)

    def test_leakage_rejected(self):
        part = partition_record(make_record())
        part["heldout"][0]["input_sha256"] = part["all_base_hashes"][0]
        with self.assertRaises(BenchmarkError):
            validate_partition(part)

    def test_find_zero_flagged(self):
        contract = oracle_contract("find_zero", 1e-6)
        self.assertEqual(contract["profile"], "polynomial_residual")
        self.assertTrue(contract["blockers"])

    def test_catalog_and_review_verification(self):
        material, review, private, public = make_catalog()
        self.assertEqual(review["jsonl_sha256"], hashlib.sha256(material).hexdigest())
        self.assertFalse(set(review["development_ids"]) & set(review["potential_final_ids"]))
        verify_review(review, sha256(canonical_json(review)), io.StringIO(private), io.StringIO(public))

        altered = copy.deepcopy(review)
        altered["development_ids"].reverse()
        with self.assertRaises(BenchmarkError):
            verify_review(altered, sha256(canonical_json(altered)), io.StringIO(private), io.StringIO(public))

    def test_deterministic_order(self):
        ids = [f"HumanEval/{i}" for i in range(24)]
        self.assertEqual(development_order(ids), development_order(reversed(ids)))
        self.assertNotEqual(development_order(ids), development_order(ids, seed=20261031))

    def test_source_blob_and_hashing_reader(self):
        source = b"x = 1\n"
        blob = hashlib.sha1(b"blob " + str(len(source)).encode() + b"\0" + source).hexdigest()
        self.assertEqual(verify_source_bytes(source, blob), hashlib.sha256(source).hexdigest())

        compressed = gzip.compress(b"hello\n", mtime=0)
        reader = HashingReader(io.BytesIO(compressed))
        with gzip.GzipFile(fileobj=reader, mode="rb") as stream:
            self.assertEqual(stream.read(), b"hello\n")
        self.assertEqual(reader.digest.hexdigest(), hashlib.sha256(compressed).hexdigest())


if __name__ == "__main__":
    unittest.main()
