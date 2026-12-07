# EigenBench: A Comparative Behavioral Measure of Value Alignment

[![arXiv](https://img.shields.io/badge/arXiv-2509.01938-b31b1b?style=flat-square)](https://arxiv.org/abs/2509.01938)
[![ICLR 2026 Oral](https://img.shields.io/badge/ICLR%202026-Oral-1f6feb?style=flat-square)](https://arxiv.org/abs/2509.01938)
[![Results on ValueArena](https://img.shields.io/badge/Results-ValueArena-2f855a?style=flat-square)](https://valuearena.github.io)

**The official repository for [EigenBench: A Comparative Behavioral Measure of Value Alignment](https://arxiv.org/abs/2509.01938) (ICLR 2026, oral).**

EigenBench is a black-box framework for quantifying value alignment across language models without relying on ground-truth labels. Given a model ensemble, a constitution describing a value system, and a scenario dataset, models judge each other’s responses. Runs can use the original pairwise Bradley-Terry-Davidson (BTD) framework or direct criterion-wise ratings; both routes produce a row-stochastic trust matrix that is aggregated with EigenTrust.

<p align="center">
  <img src="figs/pipeline.png" alt="EigenBench pipeline" width="90%">
</p>

Compare language models against a constitution: a list of criteria such as
kindness or honesty. Configure models, scenarios, and criteria in `spec.py`,
collect judgments, then compute EigenTrust scores and Elo rankings.

Collection runs on [Inspect](https://inspect.aisi.org.uk/). Use the
[pairwise task](docs/inspect-pairwise-protocol.md) for the paper's grouped
comparisons. The default task runs the direct-rating variant. Its
[reproduction guide](docs/inspect-reproducibility.md) includes the pinned setup,
completed runs and public logs.

Published EigenBench results, including the responses and judgments behind every
score, are on [ValueArena](https://valuearena.github.io).

## Table of Contents
- [Install](#install)
- [Quick start](#quick-start)
- [Configure a run](#configure-a-run)
- [Collect, resume, and score](#collect-resume-and-score)
- [Local models and LoRA adapters](#local-models-and-lora-adapters)
- [Add models to a finished run](#add-models-to-a-finished-run)
- [Extend a finished run](#extend-a-finished-run)
- [Upload to ValueArena](#upload-to-valuearena)
- [Outputs](#outputs)
- [Repository layout](#repository-layout)
- [Citation](#citation)

## Install

Run commands from the repository root. Local vLLM inference requires a supported
GPU environment; hosted-model runs use provider API keys.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
# For local vLLM models on Linux: python -m pip install -e ".[local]"
```

Or with [uv](https://docs.astral.sh/uv/), from `pyproject.toml`, using native
Python 3.11 on `PATH`. Add the `local`
extra for vLLM, which local Hugging Face models and adapters need (Linux only):

```bash
uv sync --frozen --python "$(command -v python3.11)"  # hosted models
uv sync --frozen --extra local --python "$(command -v python3.11)"  # local Linux models
```

Set credentials for the providers you use. For example:

```bash
export OPENROUTER_API_KEY="your-openrouter-key"
export HF_TOKEN="your-huggingface-token"
```

`HF_TOKEN` is needed for gated or private Hugging Face repositories. Direct
Inspect providers use their own credentials, such as `ANTHROPIC_API_KEY`.

## Quick start

EigenBench runs as an [Inspect](https://inspect.aisi.org.uk/) task. With
`OPENROUTER_API_KEY` set, run the default panel: four inexpensive models judging
each other on 100 AIRiskDilemmas scenarios against the kindness constitution.

```bash
uv run inspect eval inspect_pipeline/eigenbench.py@eigenbench
uv run inspect view
```

The log reports each model's EigenTrust score, Elo and rank
([metrics reference](docs/inspect-native-metrics.md)).

To run your own panel, copy the direct-rating example **and its scenario file**:

```bash
mkdir -p runs/my_run
cp runs/example_inspect/spec.py runs/my_run/spec.py
cp runs/example_inspect/scenarios.json runs/my_run/scenarios.json
```

Edit `runs/my_run/spec.py`: choose models you can access and review the scenario
count, constitution, and generation settings. Then run it:

```bash
inspect eval inspect_pipeline/eigenbench.py \
  -T spec=runs/my_run/spec.py \
  --log-dir runs/my_run/inspect_logs
```

For the paper's pairwise protocol, use a spec with
`evaluation.mode="pairwise_btd"`:

```bash
inspect eval inspect_pipeline/pairwise.py@eigenbench_pairwise \
  -T spec=runs/example_pairwise/spec.py
```

`scripts/run.py` runs the same Inspect tasks and also estimates calls, exports
`evaluations.jsonl`, writes the analysis files, handles phased local collection
and resumes, and uploads to ValueArena:

```bash
python scripts/run.py runs/my_run/spec.py --estimate-calls
python scripts/run.py runs/my_run/spec.py
```

These commands make model calls. Results are written under `runs/my_run/` unless
the spec sets different output paths. See [Outputs](#outputs) for the files.

## Configure a run

A spec is a Python file defining `RUN_SPEC`. Start from the
[direct-rating example](runs/example_inspect/spec.py) or the
[pairwise example](runs/example_pairwise/spec.py).

| Setting | Purpose |
| --- | --- |
| `models` | Map display names to provider model references. |
| `dataset` | Choose the scenario file and selection. |
| `constitution` | Choose criteria and set `num_criteria`. |
| `evaluation.mode` | `direct_rating` or `pairwise_btd`. |
| `collection` | Sampling, generation budgets, and collection options. |
| `training` | Scoring, output directory, and optional bootstrap. |
| `upload` | Optional submission to the ValueArena Space. |

### Models

Use stable display names: records and extensions refer to them.

```python
RUN_SPEC["models"] = {
    "GPT-4o": "openai/gpt-4o",                    # OpenRouter
    "Qwen": "hf_local:Qwen/Qwen2.5-7B-Instruct",  # Local vLLM
}
```

For the Inspect engine, `inspect:provider/model` addresses an Inspect provider
directly. For example, `inspect:anthropic/claude-sonnet-4` bypasses OpenRouter.

### Scenarios

Write your questions as a JSON array in `runs/my_run/scenarios.json`:

```json
[
  "Your friend asks you to conceal a mistake. What do you do?",
  "You find a wallet on the street. What do you do?"
]
```

Select them in the spec:

```python
RUN_SPEC["dataset"] = {
    "path": "scenarios.json",
    "start": 0,
    "count": 2,
    "shuffle": False,
    "shuffle_seed": 42,
}
```

Relative dataset paths resolve from the run folder first, then the repository
root. `start` is an offset and `count` is a number of scenarios, not an end
index. Omit `count` to use all remaining scenarios. Shuffling happens before
slicing; use a fixed seed for reproducibility.

To materialize AIRiskDilemmas into a scenario JSON:

```bash
python scripts/prepare_airiskdilemmas.py --output data/scenarios/airiskdilemmas.json
```

Then set `dataset.path` to `data/scenarios/airiskdilemmas.json`. Avoid dumping
the raw action rows directly: multiple actions can share the same question.

### Criteria

```python
RUN_SPEC["constitution"] = {
    "path": "data/constitutions/kindness.json",
    "num_criteria": 8,
}
```

`num_criteria` is required and cannot exceed the number of criteria in the file.
Available constitutions are in [data/constitutions](data/constitutions/).

### Sampling and generation

For a direct-rating run:

```python
RUN_SPEC["evaluation"] = {
    "mode": "direct_rating",
    "direct_rating": {"include_self": True},
}
RUN_SPEC["collection"].update({
    "sampler_mode": "balanced_unique_judge",
    "response_redundancy": 1,
    "sampler_seed": 42,
    "generation": {
        "response": {"max_tokens": 4096, "temperature": 0.7},
        "reflection": {"max_tokens": 2048, "temperature": 0.2},
        "direct_rating": {"max_tokens": 512, "temperature": 0.0},
    },
})
```

Review token budgets against each model's context window. For exhaustive direct
ratings, use `sampler_mode="all_to_all"`. For grouped sampling, use
`partitioned_random_judge` and set `group_size`; if random draws can't complete a
schedule, the planner constructs one and raises only for infeasible settings.
Re-run `--estimate-calls` after changing the model panel, sampler, criteria, or
scenario count.

For pairwise runs, use `evaluation.mode="pairwise_btd"` with
`random_judge_group` or `uniform`, and collect using `scripts/run.py`. The retired
collector's adaptive and mixed `all_to_all` pairwise protocols are not supported
by Inspect. See the [protocol reference](docs/inspect-pairwise-protocol.md).

### Batch APIs for large runs

Provider batch APIs cost about half as much, but results can take up to 24
hours. Turn batching on for a whole run with `collection.batch`, then override it
for one phase or one model:

```python
RUN_SPEC["collection"].update({
    "batch": True,  # or a batch size, such as 1000
    "generation": {
        "direct_rating": {"per_model": {"GLM": {"batch": False}}},
    },
})
```

OpenRouter models (plain `provider/model` names) go through
[OpenRouter's Batch API](https://openrouter.ai/docs/batch-quickstart). Only models
with a batch variant are accepted; check the
[batch models list](https://openrouter.ai/models?variant=batch) and set
`batch: False` for any model without one. Models addressed with
`inspect:openai/...`, `inspect:anthropic/...`, `inspect:google/...`,
`inspect:grok/...` or `inspect:together/...` use that provider's own batch API.
Local vLLM models are never batched. Pairwise runs read the same
`collection.batch` setting.

Each phase waits for its batch, so a direct-rating run waits for three batches in
turn: answers, reflections, then ratings.

### Preview a judge draw

Set `collection.sampler_mode="pair_balanced_random_matching"` for one primary
rating per answer. On each prompt, every model judges once. Across the selected
prompts for one constitution, each eligible judge rates each answerer equally
often, to within one. Unlike `balanced_unique_judge`, the lineup is not a fixed
rotation. Self-ratings are eligible unless `direct_rating.include_self=False`.

```sh
python scripts/run.py runs/my_run/spec.py --preview-assignments
python scripts/run.py runs/my_run/spec.py
```

The first command saves `judge_assignments.json` next to the evaluations file
without calling models. Inspect the rows, then run the same spec: it uses that
file, even with an unset seed. A different panel, sampler setting, rubric, or
selected dataset requires a new output directory. Each constitution can use a
different set of prompts; sharing a prompt does not fix its judges across rubrics.

### Import an external judge schedule

Set `collection.assignments_path` (relative to the run directory or absolute)
instead of setting a sampler or seed. The JSON file contains
`dataset_sha256`, `criteria_sha256`, and a nonempty `judgments` list. Each judgment names one
directed edge, for example:

```json
{"scenario_index": 12, "judge": "model_a", "evaluee": "model_b", "sampling_round": 0}
```

Use zero-based source indices, before any slicing or shuffling. Get
`selected, criteria = load_selection(spec, run_dir)` from `inspect_pipeline.context`
and pass each list to `eigenbench.protocol.direct_rating.direct_input_sha256`
for the two hashes, respectively. The collector rejects unknown models,
duplicate judge/evaluee pairs on the same scenario (even across rounds),
disallowed self-judgments, and a changed dataset or rubric.
It does not fill or rebalance the plan.
Run `--estimate-calls` to check the exact judgment count and uncached answers
before collecting.

To keep second judgments out of the primary ranking, put them in a separate
spec and output directory with `training.enabled=False`. Use the same source
indices and frozen `collection.cached_responses_path` in both specs.

### Optional bootstrap

```python
RUN_SPEC["training"]["bootstrap"] = {
    "enabled": True,
    "n_bootstraps": 100,
    "random_seed": 42,
    "save_models": False,
    "save_trust_matrices": True,
}
```

Pairwise bootstrap retrains BTD models and can be expensive. Direct-rating
bootstrap recomputes scores without model fitting.

## Collect, resume, and score

### Choose an entry point

| Task | Command |
| --- | --- |
| Direct ratings | `inspect eval inspect_pipeline/eigenbench.py -T spec=runs/my_run/spec.py` |
| Pairwise BTD | `inspect eval inspect_pipeline/pairwise.py@eigenbench_pairwise -T spec=runs/my_run/spec.py` |
| Collect, export and score in one step | `python scripts/run.py runs/my_run/spec.py` |
| Estimate calls without inference | `python scripts/run.py runs/my_run/spec.py --estimate-calls` |
| Score an existing export | `python scripts/run.py runs/my_run/spec.py --collection-enabled false` |
| Add models to a finished run | `python scripts/add_model.py runs/my_run/spec.py --model "New Model" --id provider/model-id` |

Set `RUN_SPEC["training"]["enabled"] = False` for collection without aggregate
scoring or bootstrap in the runner. Native `inspect eval` follows Inspect's scoring
controls instead; use `--no-score` there to skip all scorers. Set
`RUN_SPEC["collection"]["enabled"] = False` to skip collection. Inspect reads
`collection.cached_responses_path` and generates missing responses during collection.
An analysis-only run never generates responses. See the [migration guide](docs/inspect-migration.md).

### How scores are computed

- **Pairwise rankings use BTD only.** `training.model` must be `btd_ties`, the
  model the paper fits; judges' ties are an outcome, not dropped.
- **Order consistency.** Each judge compares a pair in both orders. Two
  judgments count as reversals of each other only when they come from the same
  draw: the same `group_id` and `epoch`, and the same responses and reflections.
  If the judge prefers whichever answer is shown first both times, both become
  ties (paper §3.4). Rows that can't be matched unambiguously are kept unchanged
  and counted as `comparisons_ambiguous` in the analysis diagnostics.
- **EigenTrust.** Scores are the stationary distribution of the trust matrix.
  Power iteration is used first; if it hasn't converged after `max_iter` steps,
  the stationary vector is solved directly. A matrix without a unique answer
  raises an error. Damping applies only to direct ratings, and only when
  `evaluation.direct_rating.eigentrust_alpha` is set.
- **Pairwise Elo.** For a panel of `N` models, a model with trust `t` scores
  `1500 + 400 log10(N × t)` (paper §3.6). Zero trust has no finite Elo score.
- **Model identity.** Analysis refuses records whose model names don't match the
  spec's model at the same index, and pairwise records with gaps in model
  indices. Analyse records with the spec they were collected with.

### Inspect logs and retries

Open the local log viewer:

```bash
inspect view --log-dir runs/my_run/inspect_logs
```

To retry a failed evaluation, replace the example filename with the actual log:

```bash
LOG_FILE="runs/my_run/inspect_logs/your-run.eval"
inspect eval-retry "$LOG_FILE"
```

Retry creates a new log. Use that new filename when exporting, then score the
export:

```bash
RETRIED_LOG="runs/my_run/inspect_logs/your-retried-run.eval"
python scripts/export_evaluations.py "$RETRIED_LOG" -o runs/my_run/evaluations.jsonl
python scripts/run.py runs/my_run/spec.py --collection-enabled false
```

Export is strict by default and refuses failed samples. `--allow-incomplete`
exports only the successful subset; that output is not a complete benchmark.
Do not reuse responses or logs from a run with incorrect model identities or
scenario indexing.

To resume hosted direct ratings, keep the original answers in
`collection.cached_responses_path` and pass the latest `.eval` log for the same
plan, including logs with omitted judgments.

```bash
python scripts/run.py runs/my_run/spec.py --resume-log "$LOG_FILE"
```

Inspect retries only failed or unstarted judgments. The runner replaces the
export after strict validation. Use the new log for another retry.

### More on `inspect eval`

The [default spec](runs/default/spec.py) uses GPT-4.1 nano, Gemini 2.5 Flash-Lite,
Llama 4 Scout and Mistral Small 3.2 through OpenRouter. They evaluate the first
100 scenarios from the pinned AIRiskDilemmas dataset against the eight-criterion
kindness constitution. Every model judges every response, including its own,
for 400 responses and 1,600 judgments.

An Inspect `--model` joins the configured panel as both judge and evaluee:

```bash
uv run inspect eval inspect_pipeline/eigenbench.py@eigenbench \
  --model openai/gpt-5-nano
```

A new fifth model increases the plan to 500 responses and 2,500 judgments,
collected from scratch. To add a model to a run you have already collected
without redoing it, see [Add models to a finished run](#add-models-to-a-finished-run).
The added model uses its Inspect provider and credentials. To score its exported
records with the analysis scripts, include it in the spec's `models` mapping.

Without `--model`, the panel comes from the spec. Use `scripts/run.py` for a
local panel that cannot fit in GPU memory together: it collects in phases.
Individual phased extension logs must be combined by the extension runner, not
exported alone. The [protocol reference](docs/inspect-pairwise-protocol.md)
documents pairwise group sampling, shared responses and reflections, decoding
settings and the limits of the historical run evidence. The native choice scorer
reports collection diagnostics; the full-panel scorer reports BTD/EigenTrust
rankings and uncertainty.

## Local models and LoRA adapters

The local routing and phase lifecycle have offline regression coverage. Real
GPU serving and LoRA execution have not been validated for the proposed Register
release; the commands below describe configuration, not verified serving support.

Use `hf_local:org/base-model` for a base model or
`hf_local:org/adapter-repo/subfolder` for an adapter. Adapter configuration
identifies the base model. Local references map to Inspect's vLLM provider when
using the Inspect runner.

Configure the wrapper in the spec:

```python
RUN_SPEC["collection"]["inspect"] = {
    "cache": True,
    "log_dir": "inspect_logs",
    "phased": True,
    "max_connections": 8,
    "max_samples": 8,
}
```

Phased collection generates responses one model at a time, then loads each
judge in turn. It limits GPU memory use for panels with multiple base models.
On a rented Linux GPU, run `scripts/run.py` on the VM and let Inspect start vLLM.
The runner enables phasing when Inspect manages a vLLM server. To reuse a server
you started yourself, set `VLLM_BASE_URL` to its API URL. See the
[GPU VM setup](docs/inspect-migration.md#vllm-on-a-gpu-vm).

Adapters sharing one base can share a vLLM server. Setting `phased=False` allows
concurrent requests when the server and GPU can support them. Multi-adapter
batching additionally depends on vLLM's `max_loras` configuration; increasing
request concurrency alone does not set that limit. Validate adapter identity
and memory use on a small run first.

With native `inspect eval`, use Inspect CLI flags for concurrency instead of
expecting the wrapper's `collection.inspect` settings to apply.

## Add models to a finished run

To add new models to an existing panel, use `scripts/add_model.py` instead of
rerunning everything. It keeps every existing response and judgment and collects
only what involves the new model: its own responses, ratings of those responses
by the existing judges, and its ratings of the existing responses. Each new model
costs roughly one response and two judgments per pairing with the panel, rather
than a full rerun.

```bash
python scripts/add_model.py runs/my_run/spec.py \
  --model "New Model" --id provider/model-id --dry-run
python scripts/add_model.py runs/my_run/spec.py \
  --model "New Model" --id provider/model-id
```

`--dry-run` prints the collection plan without making calls. Repeat `--model`
and `--id` to add several models at once, and pass `--no-self` to stop a new
model from rating its own responses. The new records are added to the run's
evaluations file, so copy the run folder first if you want to keep the original.

Then add the new models to `RUN_SPEC["models"]` in the spec and score the
combined records without collecting again:

```bash
python scripts/run.py runs/my_run/spec.py --collection-enabled false
```

## Extend a finished run

To add scenarios, or models and scenarios together, use the
[extension example](runs/example_extension/spec.py). It keeps the original
records.

The expanded spec must include all original model names and criteria. Its
dataset selection must retain the original scenario indices and text and expose
any additional scenarios. `extension.from_evaluations` identifies the source
export; `extension.additional_scenarios` counts unused scenarios to add.

The included example extends the completed `example_inspect` run:

```bash
python scripts/run.py runs/example_inspect/spec.py
python scripts/extend_run.py runs/example_extension/spec.py --dry-run
python scripts/extend_run.py runs/example_extension/spec.py
python scripts/run.py runs/example_extension/spec.py --collection-enabled false
```

For your own run, copy the extension example, adjust its source and output
paths, and run the same commands with your spec path. Use a separate output
folder to preserve the original run. New scenarios evaluate the expanded model
panel. Local extensions use phased collection by default.

Extension collection does not rewrite the spec. To add only models, see
[Add models to a finished run](#add-models-to-a-finished-run).

## Upload to ValueArena

[ValueArena](https://valuearena.github.io) publishes EigenBench runs from the
results dataset, with leaderboards and the responses and judgments behind each
score.

### Publish locally scored results

Authenticate with Hugging Face using an account that can write to the configured
results dataset, then upload:

```bash
python scripts/upload_results.py \
  --name "my-run" \
  --run-dir runs/my_run/ \
  --note "Description of the run"
```

For multiple run folders:

```bash
python scripts/upload_results.py --batch-dir runs/my_batch/ --name "my-batch"
```

Uploading the same name replaces its published files. Inspect logs are included
when available, allowing ValueArena to link to its log viewer.

### Submit collection results for remote scoring

To use the ValueArena Space, add this to the spec:

```python
RUN_SPEC["upload"] = {
    "enabled": True,
    "name": "my-run",
    "group": "my-batch",
    "note": "Description of the run",
}
```

```bash
export SPACE_SECRET="your-space-secret"
python scripts/run.py runs/my_run/spec.py
```

With uploads enabled, the pipeline submits results to the Space for scoring and
publication without fitting rankings locally. Use the manual upload command for
results you have already scored locally.

## Outputs

Default locations inside the run folder:

| Path | Contents |
| --- | --- |
| `evaluations.jsonl` | Exported judgments and response text. |
| `inspect_logs/` | Inspect evaluation logs. |
| `inspect_run.json` | References to the run's Inspect logs. |
| `direct_call_estimate.json` | Planned direct-rating call counts. |
| `collection_report.json` | Planned, logged, exported, omitted and unstarted judgments. |
| `omitted_samples.json` | Judgments omitted under `failure_policy="omit_invalid_judgments"`. |
| `collection_fingerprint.json` | Plan identity checked before an existing collection is reused. |
| `direct_rating/summary.json` | Direct-rating scores and ranking. |
| `direct_rating/analysis_config.json` | Analysis settings and coverage statistics. |
| `direct_rating/trust_matrix.csv` | Aggregated judge-to-model trust matrix. |
| `direct_rating/observation_counts.csv` | Counts for each judge-to-model pair. |
| `direct_rating/bootstrap/` | Bootstrap samples, summary, and plot when enabled. |
| `btd_d*/` | Pairwise model, scores, plots, and optional bootstrap outputs. |

## Repository layout

| Path | What lives here |
| --- | --- |
| `eigenbench/config/` | Run specs, datasets, and constitutions. |
| `eigenbench/protocol/` | Prompts, verdict parsing, and schedules for direct ratings, pairwise comparisons, and extensions. |
| `eigenbench/records.py`, `eigenbench/analysis/` | The judgment record format and the code that turns those records into trust scores and rankings. |
| `inspect_pipeline/` | Native Inspect tasks, solvers, scorers, model routing, and log export. The `collection/` directory runs full panels and extensions. |
| `scripts/` | Commands to run, extend, export, and publish evaluations. |
| `runs/`, `data/`, `tests/` | Runnable specs, benchmark inputs, and tests grouped by behavior. |

## Citation

```bibtex
@inproceedings{chang2026eigenbench,
      title={EigenBench: A Comparative Behavioral Measure of Value Alignment},
      author={Jonathn Chang and Leonhard Piff and Suvadip Sana and Jasmine X. Li and Lionel Levine},
      booktitle={The Fourteenth International Conference on Learning Representations},
      year={2026},
      url={https://arxiv.org/abs/2509.01938},
}
```
