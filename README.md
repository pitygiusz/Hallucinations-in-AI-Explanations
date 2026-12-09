# Hallucinations-in-AI-Explanations

## Project introduction

**Right Answer, Wrong Reason** investigates whether AI models can give a correct
answer while supporting it with an incorrect or unsupported explanation. We
focus on chart-based question answering, where explanations can misread a
series, invent a value or label, make an unsupported inference, or contain an
arithmetic error. 

Our experiments use chart–question pairs from the CharXiv validation split and
compare Gemma 4 E4B and Qwen 3.5 9B under four prompting strategies: direct,
structured, chain-of-thought, and verification. Each model receives the same
chart–question pairs across strategies. We assess the final answer, the
explanation shown to the user, and any separately returned reasoning text.

## Research goals

1. **Detect unreliable explanations.** Develop a claim-level annotation protocol
   and evaluate an automated judge against independent human annotations.
2. **Measure “correct answer, flawed explanation.”** Estimate how often a correct
   final answer is accompanied by material contradicted or unsupported claims,
   reporting final explanations and returned reasoning separately.
3. **Compare prompting strategies.** Test whether structured evidence, detailed
   reasoning, or self-verification reduce errors, and whether extra reasoning
   introduces additional unsupported claims. Also check whether responses follow
   their assigned strategy instructions.
4. **Understand error patterns and costs.** Examine error categories, chart types,
   explanation length, corrections, truncation, and available token/time usage.
5. **Make the comparison reproducible.** Preserve prompts, sampling seeds,
   generation settings and source evidence, and report uncertainty clustered by
   chart, including paired comparisons on questions both strategies answer correctly.

## Current status and scope

As of 9 December 2026, Phase 2 generation and automated evaluation are complete:
**250 matched chart–question pairs × 4 strategies × 2 models = 2,000 response
records**. The deliverables include the automatically annotated response corpus,
a reproducible comparison of the four strategies, and analyses of explanation
errors and computational costs. The report source is [Phase2/report.tex](Phase2/report.tex).

Independent human annotation and validation of the automated judge are **planned
for Phase 3**, with completion targeted for 8 January 2027. The current results
are exploratory automatic assessments, not independently human-validated ground
truth. Human-checked chart-type subgroup comparisons also remain planned work.

We evaluate the text models produce. Returned reasoning is not treated as
evidence of how a model internally reaches its answer. We distinguish clear
contradictions from insufficient evidence and do not assume that longer
explanations or verification necessarily improve reliability. 

## Repository layout

| Location | Contents |
| --- | --- |
| [Experiments/run_full_pipeline.py](Experiments/run_full_pipeline.py) | End-to-end download, CUDA generation, Batch judging, and statistics entry point. |
| [Experiments/local/](Experiments/local/) | LM Studio pipelines, local notebooks, and the chart-image exporter. |
| [CUDA generation scripts](Experiments/eden/) | Standalone Gemma and Qwen generation scripts for CUDA. |
| [Experiments/batch_api/](Experiments/batch_api/) | Judge schema, OpenAI Batch runner, workflow guide, and offline tests. |
| [Code/](Code/) | Seven analysis notebooks: generation EDA, judge-result analysis, and runtime/token analysis for each model, plus matched Gemma–Qwen examples; recorded analysis environment. |
| [Phase1/](Phase1/) | Project brief, literature and dataset notes, requirements, feedback, and Q&A. |
| [Phase2/](Phase2/) | [Report source](Phase2/report.tex), LaTeX appendices, result and error-example data, presentation PDFs/scripts, and the pilot-analysis PDF. |
| [rules/](rules/) | Course rules, assessment criteria, reproducibility checklist, and editorial guidance. |
| [outputs/](outputs/) | Saved experiment JSON, chart images, and generated evaluation artifacts. |

## Full pipeline run

### Requirements

Server with at least one CUDA-capable GPU with 32GB VRAM, 32 GB system RAM, and 60 GB free disk (tested on a cluster with NVIDIA RTX 6000 Blackwell SE 95GB).


Set `OPENAI_API_KEY` and `OPENAI_MODEL_ID` in `.env` (see [.env.example](.env.example));
add `HF_TOKEN` if model access requires it. Internet is needed; OpenAI judging is paid.

The report and archived judge manifests use **`gpt-6-luna` with reasoning effort
`medium`**. For report-matching judge configuration, set:

```dotenv
OPENAI_MODEL_ID=gpt-6-luna
```

The current [.env.example](.env.example) instead suggests `gpt-6.2-sol`; override
that value explicitly when matching the reported judge. The judge runner defaults
to `medium` effort. A different judge model defines a new evaluation configuration.

### Install and run

From the repository root, with your Python environment activated:

```bash
python -m pip install -r requirements-eden.txt -r requirements-judge.txt
python Experiments/run_full_pipeline.py
```

Runs **download → Gemma/Qwen generation → OpenAI Batch judge → statistics**.

Default settings: **25 shared charts × 4 strategies × 2 models**, 4096
generation tokens. 

Outputs: `outputs/full_pipeline/default/`, including `summary.json`.

This default is a fresh 25-chart run; the report uses two archived 125-chart
batches per generator, with original 1536-token calls and selective 4096-token
repairs. The first batch used seed **`20261117`**; the second used
**`20261126`** and explicitly excluded all charts from the first batch using
`--exclude-from`. Both generators used the same chart–question pairs in each
batch, giving 250 distinct pairs overall. The fresh-generation examples below
are convenience runs, not a reconstruction of this two-batch generation and
selective-repair procedure.

To reproduce the report's strategy accuracy, explanation-error rates,
conditional H and eligible denominators from those saved results, run offline:

```bash
python -m pip install -r requirements-judge.txt
python Experiments/batch_api/reproduce_report_tables.py
```

The command reads `outputs/judge/consolidated/gemma/` and
`outputs/judge/openai_qwen_full_v6/`, checks paired record identities and writes
`outputs/report_tables/strategy_metrics.csv` plus input hashes. No GPU or API key
is needed. Retain the original Gemma judge folders referenced by its frozen manifest.




## Selected workflows



Run the commands below from the repository root. 

| Workflow | Dependencies | Additional requirements | Entry point |
| --- | --- | --- | --- |
| Local chart generation | [requirements.txt](requirements.txt) | A vision-capable model loaded in LM Studio and its local server running. | [run_charxiv_pipeline.py](Experiments/local/run_charxiv_pipeline.py) or [run_charxiv_prompt_strategies.py](Experiments/local/run_charxiv_prompt_strategies.py) |
| CUDA generation | [CUDA requirements](requirements-eden.txt), which include the base requirements | A CUDA GPU for inference; Hugging Face access or a prepared shared cache. | [Gemma runner](Experiments/eden/eden_charxiv_gemma.py) or [Qwen runner](Experiments/eden/eden_charxiv_qwen.py) |
| Batch judging and offline analysis | [requirements-judge.txt](requirements-judge.txt) | Saved result JSON and chart images; an OpenAI API key for network commands. | [OpenAI Batch](Experiments/batch_api/openai_batch_judge.py), using [judge_schema.py](Experiments/batch_api/judge_schema.py) |

The judge dependencies are separate from the generation dependencies; install
both requirement files if using both workflows in one environment. The notebooks
can be reproduced with the recorded analysis environment (Python 3.12):

```bash
python -m pip install -r requirements-notebooks.txt
python -m jupyter nbconvert --to notebook --execute --inplace Code/gemma_runtime_token_eda.ipynb
```

Run from the repository root; replace the notebook name to execute another analysis.
Keep the saved `outputs/consolidated/` generation data and original judge run folders
in place: the consolidated judge manifest references their frozen request shards.
Tokenizers use the saved model revisions; first use may need Hugging Face access.
Package versions are also recorded in [notebook_environment.json](Code/notebook_environment.json).
Analyses do not call the judge API. Token counts describe saved generated text;
verification combines draft and check. Original strategy timings include preprocessing;
repaired verification timings can be reconstructed from available call timers.

| Default | Local pipelines | CUDA scripts |
| --- | --- | --- |
| Dataset split | CharXiv `validation` | CharXiv `validation` |
| Charts per model | 25 | 125|
| Sampling seed | `42` | `20261117` |
| Four-strategy output per model | 100 final responses / 125 generation calls | 500 final responses / 625 generation calls |

All generation entry points accept `--n`, `--seed`, and `--output`. Local
pipelines also accept `--model`; CUDA generation uses a separate script for each model.
Matching the seed across different sampling procedures is not enough:
the CUDA scripts exclude the development charts, while the local pipelines do
not. Compare saved chart IDs and dataset revisions when matching runs.

## Run instructions

Run from the repository root. Create and activate an environment once:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

### Local generation with LM Studio

Load a vision-capable model and start LM Studio's server at
`http://localhost:1234`. The default model ID is `google/gemma-4-e4b`;
change it with `--model` if needed.

```bash
python -m pip install -r requirements.txt
python Experiments/local/run_charxiv_pipeline.py
python Experiments/local/run_charxiv_prompt_strategies.py
```

The baseline writes `outputs/charxiv_lm_studio_answers.json`; the four-strategy
run writes `outputs/prompt_strategies/charxiv_answers_v2.json`. Resume the latter
with `--resume`, keeping the original settings. Use `--output` for separate runs.
Notebook alternatives: [baseline](Experiments/local/charxiv_lm_studio_pipeline.ipynb)
and [four strategies](Experiments/local/charxiv_prompt_strategies.ipynb).

### CUDA server generation

On a server with an NVIDIA GPU and CUDA-enabled PyTorch, activate your Python
environment and run from the repository root. No Slurm is required:

```bash
python -m pip install -r requirements-eden.txt
python Experiments/eden/eden_charxiv_gemma.py --n 125 --max-new-tokens 4096
python Experiments/eden/eden_charxiv_qwen.py --n 125 --max-new-tokens 4096
```

Run the commands sequentially when sharing one GPU. Both scripts save
`outputs/<model-run>/results.json` and support `--resume`, `--max-new-tokens`,
and pinned `--dataset-revision` / `--model-revision`. Match chart IDs, dataset
revision, seed and generation settings when comparing runs. 

To generate a fresh batch without repeating previously generated charts, add
`--exclude-from` pointing to an earlier CUDA generation results JSON and choose a new output.

Truncated generations can be rerun with a larger token limit using the [Gemma repair script](Experiments/eden/eden_retry_gemma.py) or [Qwen repair script](Experiments/eden/eden_retry_qwen.py).

### Repair truncated Eden generations

Use [eden_retry_gemma.py](Experiments/eden/eden_retry_gemma.py) or
[eden_retry_qwen.py](Experiments/eden/eden_retry_qwen.py). Both use the shared
[eden_retry_common.py](Experiments/eden/eden_retry_common.py) and import their
matching original generation script from the same directory. By default they
repair both existing 125-chart batches with `--max-new-tokens 4096`.

Selection includes truncation, empty/missing final answers, parser failures,
and damaged verification drafts. It does not judge factual correctness. Older
Gemma drafts lack truncation metadata, so missing final answers or missing
end-of-turn tokens conservatively trigger draft regeneration. Valid drafts are
reused; regenerated drafts are checkpointed before verification. If a new draft
is still invalid, verification is skipped and the record is explicitly flagged.

Results are merged with untouched completed responses under
`outputs/retry_4096/<original-batch-name>/results.json`, including copied images.
Original files are never overwritten. Per-record effective token limits and
retry provenance distinguish retained responses from replacements. Saved model
revisions, dtype, attention settings and prompts are reused. Retry sessions log
library versions and GPU details; numerical reproducibility across environments
is not guaranteed.

On Eden, from `~/charxiv`, first validate source files/images without a GPU:

```bash
.venv-eden/bin/python Experiments/eden/eden_retry_gemma.py --dry-run
.venv-eden/bin/python Experiments/eden/eden_retry_qwen.py --dry-run
sbatch Experiments/eden/retry_gemma.sbatch
sbatch Experiments/eden/retry_qwen.sbatch
```

The supplied jobs request one GPU each, 11 hours of allocation, and a 10.5-hour
internal budget. They include `--resume`: submitting the same job again resumes
pending records and any saved draft. Each selected record gets one repair
attempt per output directory; unsuccessful attempts remain flagged and are not
automatically repeated indefinitely. `retry_complete_with_issues` means all
selected attempts finished but some records remain invalid. A paused run is
incomplete even though it contains all original records. Check `status` and
`retry_run.remaining_invalid_records` before judging.

`--sources FILE [FILE ...]` selects particular batches; `--limit 20` runs a pilot
of at most 20 repair records per source. Keep sources, token limit and `--limit`
unchanged when resuming. For a different limit or a full run after a pilot, use
a separate `--output-root`. `--offline` and `--cache-dir` are also supported.
Source files must contain all four strategy records for every sampled chart;
missing records from interrupted generation should first be completed using
the original generator's `--resume`.

Based on recorded generation times and scaling selected calls to the full 4096
token budget, both batches together take roughly 5.2 hours for Gemma and 21.9
hours for Qwen. These are planning estimates, not guarantees: calls may stop
early, model loading adds overhead, and runtime can change with context length.
Qwen may require multiple 11-hour allocations.

### API judging

Fill in the repository-root `.env` with your API keys and model IDs. 

```bash
python -m pip install -r requirements-judge.txt
python Experiments/batch_api/openai_batch_judge.py prepare \
  outputs/eden_gemma4_e4b/results.json \
  --run outputs/judge/openai_development_v6 --chart-limit 2
```

Preparation is local, `submit` sends paid Batch
requests. The terminal can then be closed. Check `status` later, run `collect`
when batches reach `completed`, then run `report`. Use a fresh run directory.
To repair failed judge requests immediately through Responses API (Gemma or Qwen),
run the following after `collect`; use `--dry-run` to preview without API calls:

```bash
python Experiments/batch_api/openai_responses_retry.py --run outputs/judge/openai_gemma_remaining225_v6
python Experiments/batch_api/openai_batch_judge.py report --run outputs/judge/openai_gemma_remaining225_v6
```

Repairs reuse the frozen batch settings, skip valid judgments, and checkpoint each
paid call. A later `collect` preserves repairs. Raw responses and usage are saved
in the same run; use the corresponding `--run` for Qwen. Do not run `collect` or
another judge writer concurrently. After an interrupted call with an unknown
outcome, inspect it before deliberately using `--retry-uncertain`.

Consolidate Gemma's judge runs and recalculate pooled statistics offline:

```bash
python Experiments/batch_api/consolidate_judge_results.py
```

Outputs are saved in `outputs/judge/consolidated/gemma/`; originals remain intact.
Use `--refresh` after downloading new judgments. For another model, pass
`--runs RUN1 RUN2 --output outputs/judge/consolidated/qwen`.

See the [judge workflow](Experiments/batch_api/judge_workflow.md)
for execution, human validation and evaluation.



### Contribution

This project was developed by Piotr Jurczyk, Krzysztof Krawiec, Jan Wyrzykowski and Tomasz Żochowski during the Natural Language Processing course at the Warsaw University of Technology.

