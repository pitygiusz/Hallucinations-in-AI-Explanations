"""Checkpointed repair of saved Eden results without resampling charts."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import signal
import time
from pathlib import Path
from typing import Any


def check_gpu_placement(model: Any) -> set[str]:
    """Check actual parameters as well as the optional Accelerate device map."""
    device_map = getattr(model, "hf_device_map", None) or {}
    placements = {str(device) for device in device_map.values()}
    placements.update(str(parameter.device) for parameter in model.parameters())
    if not placements:
        placements.add(str(getattr(model, "device", "unknown")))
    # Accelerate maps can use integer GPU indices instead of torch.device.
    invalid = {device for device in placements
               if not (device == "cuda" or device.startswith("cuda:") or device.isdigit())}
    if invalid:
        raise RuntimeError(f"Model has non-CUDA placements {sorted(invalid)}; "
                           "request enough GPU memory and check device placement.")
    return placements


def problems(record: dict[str, Any]) -> list[str]:
    reasons = []
    if record.get("generation_truncated"):
        reasons.append("truncated")
    if record.get("answer_missing") or not str(record.get("model_answer", "")).strip():
        reasons.append("missing_answer")
    if record.get("parse_method") in {"raw_fallback", "unfinished_thinking"}:
        reasons.append("parse_failure")
    if not re.search(r"final answer:\s*\S", str(record.get("model_answer", "")), re.I):
        reasons.append("missing_final_answer")
    if record.get("error"):
        reasons.append("error")
    return reasons


def draft_record(record: dict[str, Any]) -> dict[str, Any]:
    return {key.removeprefix("draft_"): value for key, value in record.items()
            if key.startswith("draft_")}


def draft_problems(record: dict[str, Any], backend: Any) -> list[str]:
    if record["prompt_strategy"] != "verification":
        return []
    draft = draft_record(record)
    reasons = problems(draft)
    # Old Gemma runs did not save draft token counts or truncation flags.
    # Its explicit end-of-turn token provides conservative completion evidence.
    if backend.MODEL_ID.startswith("google/gemma") and "generation_truncated" not in draft:
        raw = str(draft.get("raw_model_output", "")).rstrip()
        if not raw.endswith(("<turn|>", "<|turn|>")):
            reasons.append("draft_has_no_end_token")
    return reasons


def plan(document: dict[str, Any], backend: Any) -> list[dict[str, Any]]:
    tasks = []
    for index, record in enumerate(document["results"]):
        final_reasons = problems(record)
        draft_reasons = draft_problems(record, backend)
        if final_reasons or draft_reasons:
            tasks.append({"index": index, "reasons": final_reasons,
                          "draft_reasons": draft_reasons,
                          "redo_draft": bool(draft_reasons)})
    return tasks


def load_source(path: Path, backend: Any, target: int) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    document = json.loads(raw)
    if document.get("model") != backend.MODEL_ID:
        raise ValueError(f"Wrong model in {path}")
    if document.get("dataset") != backend.DATASET_ID or document.get("split") != backend.SPLIT:
        raise ValueError(f"Wrong dataset or split in {path}")
    if not document.get("model_revision") or not document.get("dataset_revision"):
        raise ValueError(f"Missing pinned revisions in {path}")
    if target <= document["max_new_tokens"]:
        raise ValueError("Retry token limit must exceed the original limit.")
    records = document["results"]
    keys = [(r["example_id"], r["prompt_strategy"]) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate chart/strategy records in {path}")
    expected = {(r["example_id"], strategy) for r in records
                for strategy in document["strategy_prompts"]}
    if set(keys) != expected or len(expected) != document["sample_size"] * 4:
        raise ValueError(f"{path} is missing records; this tool repairs saved generations only.")
    for record in records:
        if record["system_prompt"] != document["strategy_prompts"][record["prompt_strategy"]]:
            raise ValueError(f"Inconsistent saved prompt in {path}")
        if record["prompt_strategy"] == "verification":
            if record.get("draft_system_prompt") != document["verification_draft_prompt"]:
                raise ValueError(f"Inconsistent draft prompt in {path}")
    return document, hashlib.sha256(raw).hexdigest()


def checked_images(source: Path, document: dict[str, Any]) -> dict[str, Path]:
    images = {}
    for record in document["results"]:
        relative = record["image_path"]
        if relative in images:
            continue
        path = (source.parent / relative).resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["image_sha256"]:
            raise ValueError(f"Image checksum mismatch: {path}")
        images[relative] = path
    return images


def new_checkpoint(document: dict[str, Any], source: Path, digest: str,
                   tasks: list[dict[str, Any]], target: int, backend: Any) -> dict[str, Any]:
    result = copy.deepcopy(document)
    result.pop("completed_at_utc", None)
    result.pop("last_error", None)
    result["status"] = "in_progress"
    result["max_new_tokens"] = target
    result["generation"]["max_new_tokens"] = target
    result["created_at_utc"] = backend.now_utc()
    result["updated_at_utc"] = backend.now_utc()
    result["retry_run"] = {"source_name": source.parent.name,
                           "source_sha256": digest,
                           "original_max_new_tokens": document["max_new_tokens"],
                           "target_max_new_tokens": target, "tasks": tasks,
                           "completed_indices": [], "drafts": {}, "sessions": []}
    for record in result["results"]:
        record["effective_max_new_tokens"] = document["max_new_tokens"]
        record["effective_draft_max_new_tokens"] = document["max_new_tokens"]
    return result


def repair_record(record: dict[str, Any], task: dict[str, Any], retry: dict[str, Any],
                  backend: Any, generate: Any, image: Path, limit: int,
                  checkpoint: Any, should_stop: Any) -> dict[str, Any] | None:
    """Save drafts separately so a stop between calls never loses a completed draft."""
    started = time.monotonic()
    index = str(task["index"])
    draft = None
    calls = 0
    if record["prompt_strategy"] == "verification":
        if task["redo_draft"]:
            draft = retry["drafts"].get(index)
            if draft is None:
                draft = generate(image, record["question"], record["draft_system_prompt"], limit)
                calls += 1
                retry["drafts"][index] = draft
                checkpoint()
            if should_stop():
                return None
        else:
            draft = draft_record(record)
    result = copy.deepcopy(record)
    if draft is not None:
        for key, value in draft.items():
            result[f"draft_{key}"] = value
    if draft is not None and problems(draft):
        # An old complete final is invalid once its replacement draft failed.
        result.update(model_answer="", model_reasoning="", raw_model_output="",
                      answer_missing=True, parse_method="retry_draft_failed",
                      generation_truncated=False, generated_tokens=0, generation_seconds=0)
        outcome = "draft_failed"
    else:
        kwargs = {"draft": draft["model_answer"]} if draft is not None else {}
        final = generate(image, record["question"], record["system_prompt"], limit, **kwargs)
        calls += 1
        result.update(final)
        outcome = "still_invalid" if problems(final) else "repaired"
    result["effective_max_new_tokens"] = limit
    if task["redo_draft"]:
        result["effective_draft_max_new_tokens"] = limit
    result["retry"] = {"reasons": task["reasons"], "draft_reasons": task["draft_reasons"],
                       "outcome": outcome, "at_utc": backend.now_utc(),
                       "calls_this_session": calls,
                       "draft_regenerated": task["redo_draft"],
                       "elapsed_seconds_this_session": round(time.monotonic() - started, 3)}
    result["request_count"] = 2 if draft is not None else 1
    result["elapsed_seconds"] = round(result["generation_seconds"] +
                                      (draft.get("generation_seconds", 0) if draft else 0), 3)
    return result


def main(backend: Any) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", default=[backend.DEFAULT_OUTPUT,
                        backend.DEFAULT_OUTPUT.parent.with_name(backend.DEFAULT_OUTPUT.parent.name + "_batch2") / "results.json"])
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--time-budget-hours", type=float, default=10.5)
    parser.add_argument("--output-root", type=Path, default=backend.PROJECT_ROOT / "outputs" / "retry_4096")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs/images and print retry counts without GPU imports.")
    parser.add_argument("--limit", type=int, help="Retry at most this many records per source (pilot run).")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.time_budget_hours <= 0 or (args.limit is not None and args.limit < 1):
        parser.error("Time budget and limit must be positive.")
    started = time.monotonic()
    requested_stop = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal requested_stop
        requested_stop = True

    def should_stop() -> bool:
        return requested_stop or time.monotonic() - started >= args.time_budget_hours * 3600

    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    sources = [(p if p.is_absolute() else backend.PROJECT_ROOT / p).resolve() for p in args.sources]
    if len({p.parent.name for p in sources}) != len(sources):
        raise ValueError("Source directory names must be unique.")
    output_root = args.output_root.expanduser().resolve()
    jobs = []
    for source in sources:
        document, digest = load_source(source, backend, args.max_new_tokens)
        images = checked_images(source, document)
        tasks = plan(document, backend)
        if args.limit is not None:
            tasks = tasks[:args.limit]
        output = output_root / source.parent.name / "results.json"
        if output == source or output.parent == source.parent:
            raise ValueError("Retry output must be separate from the source.")
        if output.exists():
            if not args.resume and not args.dry_run:
                raise FileExistsError(f"{output} exists; use --resume.")
            saved = json.loads(output.read_text())
            for key, value in {"source_sha256": digest, "target_max_new_tokens": args.max_new_tokens,
                               "tasks": tasks}.items():
                if saved["retry_run"].get(key) != value:
                    raise ValueError(f"Cannot resume {output}: {key} changed.")
        else:
            saved = new_checkpoint(document, source, digest, tasks, args.max_new_tokens, backend)
        pending = [t for t in tasks if t["index"] not in saved["retry_run"]["completed_indices"]]
        calls = sum(1 + int(t["redo_draft"] and str(t["index"]) not in saved["retry_run"]["drafts"]) for t in pending)
        print(f"{source.parent.name}: {len(tasks)} retry records, {len(pending)} pending, "
              f"up to {calls} generation calls; output: {output}", flush=True)
        jobs.append((source, document, images, output, saved, pending))
    if args.dry_run:
        return

    model = processor = loaded_key = None
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    for source, original, images, output, saved, pending in jobs:
        output.parent.mkdir(parents=True, exist_ok=True)
        # Copy all images, making each repaired batch self-contained for judging/download.
        for relative, image in images.items():
            destination = (output.parent / relative).resolve()
            if not destination.is_relative_to(output.parent.resolve()):
                raise ValueError(f"Unsafe image path: {relative}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists() or hashlib.sha256(destination.read_bytes()).hexdigest() != hashlib.sha256(image.read_bytes()).hexdigest():
                shutil.copy2(image, destination)

        def checkpoint() -> None:
            saved["updated_at_utc"] = backend.now_utc()
            backend.write_json_atomic(output, saved)

        saved.pop("last_error", None)
        saved["status"] = "in_progress"
        checkpoint()
        if should_stop():
            saved["status"] = "paused"
            checkpoint()
            return
        try:
            if pending:
                import torch
                import transformers
                if not torch.cuda.is_available():
                    raise RuntimeError("Run retries inside a Slurm CUDA GPU allocation.")
                cache = args.cache_dir
                if cache is None:
                    manifest = source.parent / "cache_manifest.json"
                    cache = json.loads(manifest.read_text()).get("cache_dir") if manifest.exists() else None
                load_key = (original["model_revision"], original["dtype"], str(cache))
                if loaded_key != load_key:
                    if model is not None:
                        del model, processor
                        import gc
                        gc.collect()
                        torch.cuda.empty_cache()
                    from transformers import AutoProcessor
                    model_class = (transformers.AutoModelForImageTextToText if backend.MODEL_ID.startswith("google/")
                                   else transformers.AutoModelForMultimodalLM)
                    kwargs = {"revision": original["model_revision"], "cache_dir": str(cache) if cache else None,
                              "local_files_only": args.offline}
                    processor = AutoProcessor.from_pretrained(backend.MODEL_ID, **kwargs)
                    dtype = getattr(torch, original["dtype"].removeprefix("torch."))
                    model = model_class.from_pretrained(backend.MODEL_ID, **kwargs, dtype=dtype,
                            device_map="auto", attn_implementation=original["attn_implementation"])
                    model.eval()
                    placements = check_gpu_placement(model)
                    print(f"Model placements: {sorted(placements)}", flush=True)
                    loaded_key = load_key
                saved["retry_run"]["sessions"].append({"started_at_utc": backend.now_utc(),
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "torch_version": torch.__version__,
                    "transformers_version": transformers.__version__, "gpu_name": torch.cuda.get_device_name(0)})
                checkpoint()

                def generate(*positional: Any, **keyword: Any) -> dict[str, Any]:
                    return backend.generate_response(model, processor, torch, *positional, **keyword)

                for task in pending:
                    if should_stop():
                        saved["status"] = "paused"
                        checkpoint()
                        return
                    index = task["index"]
                    record = saved["results"][index]
                    fixed = repair_record(record, task, saved["retry_run"], backend, generate,
                            output.parent / record["image_path"], args.max_new_tokens, checkpoint, should_stop)
                    if fixed is None:
                        saved["status"] = "paused"
                        checkpoint()
                        return
                    saved["results"][index] = fixed
                    saved["retry_run"]["completed_indices"].append(index)
                    checkpoint()
                    print(f"[{len(saved['retry_run']['completed_indices'])}/{len(saved['retry_run']['tasks'])}] "
                          f"{record['example_id']} / {record['prompt_strategy']}: {fixed['retry']['outcome']}", flush=True)
        except (Exception, KeyboardInterrupt) as error:
            saved["status"] = "failed"
            saved["last_error"] = f"{type(error).__name__}: {error}"
            checkpoint()
            raise
        unresolved = plan(saved, backend)
        saved["retry_run"]["remaining_invalid_records"] = len(unresolved)
        saved["status"] = "retry_complete_with_issues" if unresolved else "complete"
        saved["completed_at_utc"] = backend.now_utc()
        checkpoint()
        print(f"Saved {output}; {len(unresolved)} records still need attention.", flush=True)
