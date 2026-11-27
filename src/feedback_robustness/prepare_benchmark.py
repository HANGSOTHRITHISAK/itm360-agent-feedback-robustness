# Download pinned HumanEval+ dataset and build visible/held-out manifests.

from __future__ import annotations

import ast
import gzip
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from .benchmark import COMMIT, BenchmarkError, build_catalog, canonical_json, sha256, verify_review

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "benchmark"


# Stream a size-limited download and return its byte count and checksum.
def _download(url: str, destination: Path, maximum_bytes: int) -> dict:
    if destination.exists():
        raise BenchmarkError(f"refusing to overwrite existing file: {destination}")
    if not url.startswith("https://"):
        raise BenchmarkError("HTTPS URL required")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    digest, total = hashlib.sha256(), 0
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "feedback-robustness-prep"})
        with urllib.request.urlopen(req, timeout=30) as response, temporary.open("wb") as out:
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > maximum_bytes:
                    raise BenchmarkError("download size bound exceeded")
                out.write(chunk)
                digest.update(chunk)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {"url": url, "bytes": total, "sha256": digest.hexdigest()}


# Match the bytes to a Git blob and return their SHA-256 for the provenance record.
def verify_source_bytes(data: bytes, git_blob: str) -> str:
    actual = hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()
    if actual != git_blob:
        raise BenchmarkError("pinned EvalPlus git blob mismatch")
    ast.parse(data)
    return hashlib.sha256(data).hexdigest()


# Count and hash the compressed bytes as the gzip reader consumes them.
class HashingReader:
    def __init__(self, stream):
        self.stream, self.digest, self.total = stream, hashlib.sha256(), 0

    def read(self, size=-1):
        data = self.stream.read(size)
        self.digest.update(data)
        self.total += len(data)
        return data


# Fetch the locked dataset and source files and record where each one came from.
def retrieve(output_dir: Path = DATA_DIR) -> dict:
    lock = json.loads((ROOT / "configs" / "benchmark-source-lock.json").read_text(encoding="utf-8"))
    sources = {}
    for relative, blob in lock["source_blobs"].items():
        url = f"https://raw.githubusercontent.com/evalplus/evalplus/{COMMIT}/{relative}"
        path = output_dir / "sources" / relative
        receipt = _download(url, path, 64 * 1024)
        receipt["git_blob"] = blob
        receipt["sha256"] = verify_source_bytes(path.read_bytes(), blob)
        sources[relative] = receipt

    dataset_path = output_dir / "HumanEvalPlus.jsonl.gz"
    data = _download(lock["dataset_url"], dataset_path, 2 * 1024 * 1024)
    if data["bytes"] != lock["dataset_bytes"]:
        raise BenchmarkError("dataset byte size mismatch")

    provenance = {
        "evalplus_version": lock["evalplus_version"],
        "evalplus_commit": COMMIT,
        "dataset_release": lock["dataset_release"],
        "dataset_asset_id": lock["dataset_asset_id"],
        "dataset": data,
        "sources": sources,
        "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (output_dir / "provenance.json").write_text(canonical_json(provenance) + "\n", encoding="utf-8")
    return provenance


# Build and verify both manifests before publishing them under their final names.
def prepare(provenance: dict, data_dir: Path = DATA_DIR) -> tuple[dict, str]:
    manifest_dir = data_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    private_path = manifest_dir / "private-partitions.jsonl"
    public_path = manifest_dir / "agent-tasks.jsonl"
    review_path = manifest_dir / "review.json"
    private_tmp, public_tmp = private_path.with_suffix(".partial"), public_path.with_suffix(".partial")
    try:
        with (data_dir / "HumanEvalPlus.jsonl.gz").open("rb") as raw,              private_tmp.open("w", encoding="utf-8", newline="\n") as private,              public_tmp.open("w", encoding="utf-8", newline="\n") as public:
            compressed = HashingReader(raw)
            with gzip.GzipFile(fileobj=compressed, mode="rb") as stream:
                review = build_catalog(stream, private, public, provenance)
            if (compressed.digest.hexdigest(), compressed.total) != (
                provenance["dataset"]["sha256"],
                provenance["dataset"]["bytes"],
            ):
                raise BenchmarkError("compressed dataset hash mismatch")
        digest = sha256(canonical_json(review))
        with private_tmp.open(encoding="utf-8") as private, public_tmp.open(encoding="utf-8") as public:
            verify_review(review, digest, private, public)
        private_tmp.replace(private_path)
        public_tmp.replace(public_path)
        review_path.write_text(canonical_json(review) + "\n", encoding="utf-8")
    finally:
        private_tmp.unlink(missing_ok=True)
        public_tmp.unlink(missing_ok=True)
    return review, digest


if __name__ == "__main__":
    prov = retrieve()
    rev, _ = prepare(prov)
    print(f"Prepared {rev['task_count']} tasks ({len(rev['development_ids'])} dev, {len(rev['potential_final_ids'])} final candidates).")
