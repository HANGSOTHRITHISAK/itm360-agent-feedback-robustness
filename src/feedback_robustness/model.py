# Local CUDA inference wrapper for Qwen2.5-Coder-1.5B-Instruct.

from __future__ import annotations

import copy
import ctypes
import json
import os
import subprocess
import time
from pathlib import Path

SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


# Return available memory and GPU load, raising if the configured limits are exceeded.
def check_resources(min_ram_gb: int = 3, min_gpu_mib: int = 4608, max_gpu_util: int = 10) -> dict:
    info = {}
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong),
                ("available", ctypes.c_ulonglong),
                ("page_total", ctypes.c_ulonglong),
                ("page_available", ctypes.c_ulonglong),
                ("virtual_total", ctypes.c_ulonglong),
                ("virtual_available", ctypes.c_ulonglong),
                ("extended", ctypes.c_ulonglong),
            ]
        mem = MemoryStatus()
        mem.length = ctypes.sizeof(mem)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            raise RuntimeError("cannot inspect available RAM")
        info["ram_available_bytes"] = mem.available
        if mem.available < min_ram_gb * 1024**3:
            raise RuntimeError(f"insufficient free RAM (need {min_ram_gb} GiB)")

    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    ).strip()
    free_mib, util = map(int, raw.split(","))
    info.update(gpu_free_mib=free_mib, gpu_utilization_percent=util)
    if free_mib < min_gpu_mib or util > max_gpu_util:
        raise RuntimeError(f"insufficient GPU headroom (free={free_mib} MiB, util={util}%)")
    return info


class QwenCoderModel:
    # Load the requested local snapshot and keep its decoding settings for later calls.
    def __init__(self, cache_dir: Path, revision: str, decoding: dict):
        os.environ.setdefault("HF_HOME", str(cache_dir / "hf"))
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        check_resources()

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

        snapshot = cache_dir / "hf/hub/models--Qwen--Qwen2.5-Coder-1.5B-Instruct/snapshots" / revision
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            snapshot,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.float16,
            device_map={"": "cuda:0"},
        )
        self.model.eval()
        self.torch = torch
        self.decoding = decoding

    # Generate one response and save the prompt, token IDs and elapsed time together.
    def generate(self, user_prompt: str, out_path: Path) -> dict:
        if out_path.exists():
            raise RuntimeError(f"call output already exists: {out_path}")

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([rendered], return_tensors="pt").to("cuda:0")

        gen_cfg = copy.deepcopy(self.model.generation_config)
        for key, value in self.decoding.items():
            setattr(gen_cfg, key, value)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "status": "started",
            "messages": messages,
            "rendered_prompt": rendered,
            "input_ids": inputs.input_ids[0].tolist(),
            "config": gen_cfg.to_dict(),
        }
        out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

        # Synchronize the GPU on both sides of generation to time completed work.
        self.torch.cuda.synchronize()
        start = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, generation_config=gen_cfg)
        self.torch.cuda.synchronize()

        # The model returns the prompt as a prefix. Decode only the tokens it added.
        ids = output[0, inputs.input_ids.shape[1]:].tolist()
        max_new = self.decoding.get("max_new_tokens", 1024)
        record.update(
            status="generated",
            seconds=time.perf_counter() - start,
            output_ids=ids,
            raw=self.tokenizer.decode(ids, skip_special_tokens=False),
            response=self.tokenizer.decode(ids, skip_special_tokens=True),
            truncated=len(ids) == max_new,
        )
        out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        return record
