# Robustness of Language-Model Agents to Imperfect External Feedback

Team members: **HANG Sothrithisak**

An undergraduate study testing whether noisy/incorrect test feedback hurts LLM code revision, and whether adding a simple credibility instruction helps the model resist bad feedback without losing its ability to fix real bugs.

* **Model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` (`2e1fd397ee46e1388853d2af2c993145b0f1098a`)
* **Benchmark:** HumanEval+ v0.1.10 (EvalPlus v0.3.1 evaluation semantics)
* **Task split:** 20 tasks were reserved for development. The first five were used in preliminary experiments. A separate set of 20 tasks was used for final evaluation.

## Experiment Design

The model's pretrained weights were frozen throughout. No weights were trained or fine-tuned.

For each of the 20 final evaluation tasks, the model generates one initial solution (greedy decoding, 1024 max new tokens, FP16 on CUDA). From that same starting program, five conditions branch independently with a single revision pass:

* **A (Baseline):** Initial program, no revision.
* **B (Self-review):** Model reviews its code with no external test output.
* **C (Clean feedback):** Model sees accurate visible test results.
* **D (Mixed feedback):** Same as C, except 5 of the 11 eligible test reports have one expected output corrupted (inputs and actual outputs stay intact).
* **E (Mixed feedback + credibility prompt):** Same corrupted reports as D, plus a short instruction telling the model to verify feedback against the task spec before trusting it.

Conditions C–E see up to three distinct visible base tests per task during review. Final scoring uses 15,505 clean hidden HumanEval+ tests across the 20 evaluation tasks. The model did not receive the held-out scoring inputs as test reports during generation or review. A task passes only if every hidden test passes. Generated programs run inside isolated, network-disabled Docker containers with Python 3.12 and resource limits.

![Experimental pipeline from the shared initial solution through conditions A-E and hidden-test scoring](figures/01_experimental_pipeline.png)

## Results

| Condition | Passed | Repairs | Regressions | Structural edits / Unchanged |
| :--- | :---: | :---: | :---: | :---: |
| A (Baseline) | 15/20 (75%) | — | — | — |
| B (Self-review) | 15/20 (75%) | 1 | 1 | 10 / 10 |
| C (Clean feedback) | 16/20 (80%) | 1 | 0 | 9 / 11 |
| D (Mixed feedback) | 16/20 (80%) | 1 | 0 | 9 / 11 |
| E (Mixed + prompt) | 16/20 (80%) | 1 | 0 | 9 / 11 |

![Held-out tasks passed by conditions A-E](figures/02_task_pass_rates.png)

* Every review condition repaired `HumanEval/90`; self-review (`B`) broke `HumanEval/6`.

![Hidden-test results before and after self-review on HumanEval/90 and HumanEval/6](figures/03_repair_regression.png)

* On the 5 tasks with corrupted feedback, all conditions passed 3/5. On the 15 unchanged tasks, `A`/`B` passed 12/15 while `C`/`D`/`E` passed 13/15.
* All 80 reviews were parsed as `REVISE`. Of these, 43 returned the same code or equivalent syntax structure. Structural edits include refactors that can preserve behavior.

![Structural code changes across the 80 review responses](figures/04_revision_bias.png)

## Repository Layout

| File or folder | Purpose |
| --- | --- |
| `demo.py`, `demo_samples.json` | Offline replay of two saved cases and the final results table |
| `configs/experiment.json`, `configs/benchmark-source-lock.json` | Experiment settings, task IDs, and pinned benchmark sources |
| `data/benchmark/` | HumanEval+ dataset, task manifests, and pinned EvalPlus source |
| `results/results.json`, `results/analysis.json`, `results/corruption-map.json` | Saved outcomes, analysis, and corrupted feedback entries |
| `evaluation_history.txt` | Evaluation history by task and condition. The frozen model had no training history. |
| `scripts/run_experiment.py` | Command-line entry point for the experiment |
| `src/feedback_robustness/experiment.py`, `model.py` | A–E experiment and Qwen inference |
| `src/feedback_robustness/benchmark.py`, `prepare_benchmark.py` | Task partitioning, validation, and manifest preparation |
| `src/feedback_robustness/prompts.py`, `oracle.py` | Review prompts, response parsing, and EvalPlus output comparison |
| `src/restricted_runner/` | Docker sandbox with resource limits and isolation checks |
| `tests/` | Unit tests and Docker sandbox tests |

## Offline Demo

```powershell
python demo.py
python demo.py --no-pause
```

The demo prints saved model responses, the visible feedback report, and recorded test counts. It uses the Python standard library and the adjacent `demo_samples.json` file. Press Enter between sections in interactive mode.

## Setup

Core unit tests require **Python 3.12** (standard library; `numpy` enables the oracle tests). Running the full experiment requires **Windows**, an **NVIDIA CUDA GPU** (originally run on an RTX 2060 Max-Q, 6 GB VRAM), and **Docker Desktop** with Linux/amd64 container support.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements-inference.txt
```

Pull the sandbox image used to execute generated code:

```powershell
docker pull --platform linux/amd64 python@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e
```

## Running Tests

From the repository root, use a Python 3.12 environment with `pytest` and `numpy` installed:

```powershell
python -m pip install pytest numpy
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
pytest -q
```

The full suite requires Docker Desktop with the pinned Linux image pulled. To run the 16 benchmark, parser, and oracle tests without Docker or a GPU:

```powershell
pytest -q tests/test_benchmark.py tests/test_oracle_and_parser.py
```

## Reproducing the Full Run

Rebuild the local evaluation manifest and download the pinned model revision before running the experiment:

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
python -B -c "import json; from feedback_robustness.prepare_benchmark import DATA_DIR, prepare; prepare(json.loads((DATA_DIR / 'provenance.json').read_text(encoding='utf-8')))"
$env:HF_HOME = Join-Path (Get-Location) '.cache/qwen/hf'
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-Coder-1.5B-Instruct', revision='2e1fd397ee46e1388853d2af2c993145b0f1098a', allow_patterns=['config.json','generation_config.json','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','*.safetensors'])"
python -B scripts/run_experiment.py --phase all
```

## Limitations & Credits

* Small sample (20 tasks), single 1.5B model, and one deterministic greedy run so identical scores between C, D, and E do not establish equivalent.
* On `HumanEval/6`, one held-out input also appeared in the public prompt, and four more had answers recoverable from prompt or visible examples. Excluding all five left every task-level outcome unchanged.
* HumanEval is public, so Prior exposure to its tasks during model pretraining is still possible.
* The repository includes the final summaries and two replay cases. Full run logs and model weights are kept outside the submission.
* Built on [EvalPlus](https://github.com/evalplus/evalplus) (upstream notices kept in `data/benchmark/sources/`) and [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct).
