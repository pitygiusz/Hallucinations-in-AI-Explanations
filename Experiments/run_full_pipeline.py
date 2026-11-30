"""CharXiv download -> CUDA generation -> OpenAI Batch judging -> statistics.

No Slurm is used. Existing generators and judge runner are invoked as separate
Python processes in the current environment. Run --dry-run on any computer for
an offline plan. Default: 25 shared charts, Gemma and Qwen sequentially, 4096
generation tokens, development judging. Paid API work starts at the judge stage.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from batch_api.run_openai_judge_pipeline import run_lock

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"gemma": ("eden_charxiv_gemma.py", "google/gemma-4-E4B-it"),
          "qwen": ("eden_charxiv_qwen.py", "Qwen/Qwen3.5-9B")}
STRATEGIES = {"direct", "structured", "chain_of_thought", "verification"}
JUDGE = ROOT / "Experiments/batch_api/run_openai_judge_pipeline.py"


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def absolute(path: Path) -> Path:
    path = path.expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/full_pipeline/default")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--n", type=int, default=25, help="Same chart sample size for every generator.")
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--generation-hours", type=float, default=23,
                        help="Per-model time budget. A paused model blocks judging until the next invocation.")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--dataset-revision")
    parser.add_argument("--gemma-revision")
    parser.add_argument("--qwen-revision")
    parser.add_argument("--exclude-from", type=Path, action="append", default=[])
    parser.add_argument("--judge-model", help="Overrides OPENAI_MODEL_ID from .env for a new full run.")
    parser.add_argument("--judge-stage", choices=["development", "validation", "evaluation"], default="development")
    parser.add_argument("--validated-run", type=Path)
    parser.add_argument("--human-labels", type=Path)
    parser.add_argument("--exclude-run", type=Path, action="append", default=[])
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--judge-wait-hours", type=float, default=26)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan only: no downloads, GPU, API or file writes.")
    parser.add_argument("--prepare-only", action="store_true", help="Download/cache models and data, then stop; no CUDA or OpenAI needed.")
    parser.add_argument("--generate-only", action="store_true", help="Stop after generating answers, without judge API calls.")
    parser.add_argument("--refresh-cache", action="store_true", help="Re-check/download pinned cached data and models on resume.")
    args = parser.parse_args(argv)
    if not 1 <= args.n <= 1250 or args.max_new_tokens < 1:
        parser.error("--n must be 1..1250 and --max-new-tokens positive.")
    if min(args.generation_hours, args.judge_wait_hours) <= 0 or not 1 <= args.poll_seconds <= 60:
        parser.error("Time budgets must be positive; --poll-seconds must be 1..60.")
    if args.judge_stage == "evaluation" and not (args.validated_run and args.human_labels):
        parser.error("Evaluation requires --validated-run and --human-labels.")
    if args.judge_stage == "validation" and not args.exclude_run:
        parser.error("Validation requires --exclude-run pointing to development data.")
    args.models = sorted(set(args.models))
    args.run = absolute(args.run)
    for field in ("cache_dir", "validated_run", "human_labels"):
        if getattr(args, field) is not None:
            setattr(args, field, absolute(getattr(args, field)))
    args.exclude_from = [absolute(p) for p in args.exclude_from]
    args.exclude_run = [absolute(p) for p in args.exclude_run]
    return args


def result_path(args: argparse.Namespace, model: str) -> Path:
    return args.run / "generation" / model / "results.json"


def generation_command(args: argparse.Namespace, model: str, resolved: dict[str, Any],
                       prepare: bool = False) -> list[str]:
    command = [sys.executable, "-u", str(ROOT / "Experiments/eden" / MODELS[model][0]),
               "--n", str(args.n), "--seed", str(args.seed),
               "--max-new-tokens", str(args.max_new_tokens), "--output", str(result_path(args, model))]
    if args.cache_dir:
        command.extend(["--cache-dir", str(args.cache_dir)])
    dataset_revision = resolved.get("dataset_revision") or args.dataset_revision
    model_revision = resolved.get("models", {}).get(model, {}).get("model_revision") or getattr(args, model + "_revision")
    for flag, value in (("--dataset-revision", dataset_revision), ("--model-revision", model_revision)):
        if value:
            command.extend([flag, value])
    for path in args.exclude_from:
        command.extend(["--exclude-from", str(path)])
    if prepare:
        command.append("--prepare-only")
    else:
        command.extend(["--offline", "--time-budget-hours", str(args.generation_hours)])
        if result_path(args, model).exists():
            command.append("--resume")
    return command


def judge_command(args: argparse.Namespace, model: str | None) -> list[str]:
    command = [sys.executable, "-u", str(JUDGE),
               *[str(result_path(args, name)) for name in args.models],
               "--run", str(args.run / "judge"), "--chart-limit", str(args.n),
               "--stage", args.judge_stage, "--poll-seconds", str(args.poll_seconds),
               "--max-wait-hours", str(args.judge_wait_hours)]
    if model:
        command.extend(["--model", model])
    for flag, path in (("--validated-run", args.validated_run), ("--human-labels", args.human_labels)):
        if path:
            command.extend([flag, str(path)])
    for path in args.exclude_run:
        command.extend(["--exclude-run", str(path)])
    return command


def execute(command: list[str]) -> None:
    print("\n" + shlex.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def preflight(args: argparse.Namespace) -> None:
    modules = ["datasets", "huggingface_hub", "PIL", "dotenv"]
    if not args.prepare_only:
        modules += ["torch", "transformers", "accelerate", "tqdm"]
    if not (args.prepare_only or args.generate_only):
        modules += ["openai", "numpy", "jsonschema"]
    missing = [module for module in modules if importlib.util.find_spec(module) is None]
    if missing:
        raise RuntimeError(f"Missing dependencies: {', '.join(missing)}. Install requirements-eden.txt and requirements-judge.txt in this environment.")
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False, interpolate=False)
    if not (args.prepare_only or args.generate_only) and not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY in .env or the environment before starting the full pipeline.")
    if not args.prepare_only:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("This pipeline needs a CUDA GPU, like Eden. Use --dry-run for an offline plan or --prepare-only to cache data without a GPU.")


def requested_config(args: argparse.Namespace) -> dict[str, Any]:
    """Freeze experimental inputs; monitoring/time-budget options can change on resume."""
    def fingerprint(path: Path | None) -> dict[str, str] | None:
        return ({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                if path is not None else None)
    return {"models": args.models, "n": args.n, "seed": args.seed,
            "max_new_tokens": args.max_new_tokens, "cache_dir": str(args.cache_dir) if args.cache_dir else None,
            "dataset_revision": args.dataset_revision,
            "model_revisions": {m: getattr(args, m + "_revision") for m in args.models},
            "exclude_from": [fingerprint(p) for p in args.exclude_from],
            "judge_stage": args.judge_stage, "judge_model_override": args.judge_model,
            "validated_run": str(args.validated_run) if args.validated_run else None,
            "human_labels": fingerprint(args.human_labels),
            "exclude_runs": [str(p) for p in args.exclude_run]}


def validate_generation(args: argparse.Namespace, model: str,
                        resolved: dict[str, Any]) -> dict[str, Any] | None:
    path = result_path(args, model)
    if not path.exists():
        return None
    document = read(path)
    expected = {"model": MODELS[model][1], "dataset": "princeton-nlp/CharXiv", "split": "validation",
                "dataset_revision": resolved["dataset_revision"],
                "model_revision": resolved["models"][model]["model_revision"],
                "sample_size": args.n, "seed": args.seed, "max_new_tokens": args.max_new_tokens}
    for key, value in expected.items():
        if document.get(key) != value:
            raise ValueError(f"{path}: {key} differs from the frozen pipeline configuration.")
    if document.get("status") != "complete":
        return None
    records = document["results"]
    identities = [(r["example_id"], r["prompt_strategy"]) for r in records]
    charts = {r["example_id"] for r in records}
    expected_cells = {(figure, strategy) for figure in charts for strategy in STRATEGIES}
    if len(charts) != args.n or len(identities) != args.n * 4 or set(identities) != expected_cells:
        raise ValueError(f"Incomplete/duplicate chart-strategy inventory in {path}")
    if set(document["selected_indices"]) != {r["dataset_index"] for r in records}:
        raise ValueError(f"Selected indices do not match saved responses in {path}")
    for record in records:
        if record["system_prompt"] != document["strategy_prompts"][record["prompt_strategy"]]:
            raise ValueError(f"Saved strategy prompt mismatch in {path}")
        image = path.parent / record["image_path"]
        if hashlib.sha256(image.read_bytes()).hexdigest() != record["image_sha256"]:
            raise ValueError(f"Missing/corrupt generation image: {image}")
    return document


def paired_sources(documents: dict[str, dict[str, Any]]) -> None:
    expected = None
    prompt_fingerprint = None
    for model, document in documents.items():
        if prompt_fingerprint is not None and document["prompt_fingerprint"] != prompt_fingerprint:
            raise ValueError("Models used different strategy prompts.")
        prompt_fingerprint = document["prompt_fingerprint"]
        facts = {}
        for row in document["results"]:
            value = (row["question"], row["correct_answer"], row["image_sha256"], row["dataset_index"])
            if row["example_id"] in facts and facts[row["example_id"]] != value:
                raise ValueError(f"Conflicting evidence within {model}")
            facts[row["example_id"]] = value
        if expected is not None and facts != expected:
            raise ValueError("Models received different charts/questions/reference answers/images.")
        expected = facts


def workflow(args: argparse.Namespace) -> int:
    if args.dry_run:
        print("Plan only; no files, downloads, CUDA inference or API calls.")
        for model in args.models:
            print("Cache:", shlex.join(generation_command(args, model, {}, prepare=True)))
        for model in args.models:
            print("Generate:", shlex.join(generation_command(args, model, {})))
        print("Judge/report:", shlex.join(judge_command(args, args.judge_model)))
        print("The first cache manifest pins the dataset revision for all subsequent steps.")
        return 0
    preflight(args)
    with run_lock(args.run):
        config_path = args.run / "pipeline_config.json"
        requested = requested_config(args)
        if config_path.exists():
            config = read(config_path)
            if config["requested"] != requested:
                raise ValueError("Experimental settings or source labels changed; choose a new --run.")
        else:
            if args.run.exists():
                raise FileExistsError(f"Run directory already exists without a pipeline configuration: {args.run}")
            config = {"version": 1, "requested": requested,
                      "judge_model": args.judge_model or os.environ.get("OPENAI_MODEL_ID") or None,
                      "resolved": {"models": {}}}
            save(config_path, config)
        state_path = args.run / "pipeline_state.json"
        try:
            resolved = config["resolved"]
            for model in args.models:
                manifest_path = result_path(args, model).parent / "cache_manifest.json"
                if args.refresh_cache or model not in resolved["models"] or not manifest_path.exists():
                    save(state_path, {"stage": "download", "model": model})
                    execute(generation_command(args, model, resolved, prepare=True))
                    manifest = read(manifest_path)
                    if manifest["model_id"] != MODELS[model][1]:
                        raise ValueError(f"Wrong cached model: {manifest_path}")
                    if resolved.get("dataset_revision") and manifest["dataset_revision"] != resolved["dataset_revision"]:
                        raise ValueError("Dataset revisions differ between model caches.")
                    resolved["dataset_revision"] = manifest["dataset_revision"]
                    resolved["models"][model] = {"model_revision": manifest["model_revision"]}
                    save(config_path, config)
            if args.prepare_only:
                save(state_path, {"stage": "cached", "status": "ready_for_generation"})
                return 0
            documents = {}
            for model in args.models:
                document = validate_generation(args, model, resolved)
                if document is None:
                    save(state_path, {"stage": "generation", "model": model})
                    execute(generation_command(args, model, resolved))
                    document = validate_generation(args, model, resolved)
                if document is None:
                    save(state_path, {"stage": "generation", "model": model, "status": "paused"})
                    print(f"{model} is incomplete. Judging was not started. Repeat the same command to resume.", flush=True)
                    return 3
                documents[model] = document
            paired_sources(documents)
            if args.generate_only:
                save(state_path, {"stage": "generation", "status": "complete"})
                return 0
            save(state_path, {"stage": "judge"})
            judge_exit = 0
            try:
                execute(judge_command(args, config["judge_model"]))
            except subprocess.CalledProcessError as error:
                if error.returncode not in {2, 3}:
                    raise
                judge_exit = error.returncode
            judge_summary = args.run / "judge/summary.json"
            summary = {"status": "complete" if judge_exit == 0 else (
                "judge_incomplete" if judge_exit == 2 else "judge_pending"),
                "judge_exit_code": judge_exit, "judge_summary": "judge/summary.json",
                "generation": {model: {"charts": doc["sample_size"], "responses": len(doc["results"]),
                    "truncated_final_generations": sum(bool(r.get("generation_truncated")) for r in doc["results"]),
                    "missing_final_answers": sum(not bool(str(r.get("model_answer", "")).strip()) for r in doc["results"])}
                    for model, doc in documents.items()}}
            if judge_summary.exists():
                summary["judge_statistics"] = read(judge_summary)
            save(args.run / "summary.json", summary)
            save(state_path, {"stage": "finished" if judge_exit != 3 else "judge", "status": summary["status"]})
            print(f"Pipeline summary: {args.run / 'summary.json'}", flush=True)
            return judge_exit
        except (Exception, KeyboardInterrupt) as error:
            stage = read(state_path) if state_path.exists() else {}
            save(state_path, {**stage, "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                              "error": f"{type(error).__name__}: {error}"})
            raise


def main() -> int:
    args = parse_args()
    try:
        return workflow(args)
    except KeyboardInterrupt:
        print("\nInterrupted; repeat the same command to resume. Remote judge batches are not cancelled.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print(f"Full pipeline stopped: {error}", file=sys.stderr)
        return error.returncode if isinstance(error, subprocess.CalledProcessError) else 1


if __name__ == "__main__":
    raise SystemExit(main())
