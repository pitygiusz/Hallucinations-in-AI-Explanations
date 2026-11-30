"""Deterministically consolidate original batches and completed repair attempts.

Run from the repository root:
    python Experiments/eden/consolidate_results.py

Writes outputs/consolidated/{gemma,qwen}/results.json, copied images, and a
summary.json. Inputs are never modified. Repeating with identical inputs is a
no-op; changed inputs require a new --output-root. Failed attempts stay in the
denominator. This is technical consolidation, not answer correctness grading.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from eden_retry_common import draft_problems, problems

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"gemma": "eden_gemma4_e4b", "qwen": "eden_qwen3_5_9b"}
STRATEGIES = ("direct", "structured", "chain_of_thought", "verification")
INVARIANTS = ("model", "model_revision", "dataset", "dataset_revision", "split",
              "prompt_fingerprint", "strategy_prompts", "verification_draft_prompt",
              "dtype", "attn_implementation")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def read(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    return json.loads(raw), sha(raw)


def resolve_image(record: dict[str, Any], selected: Path, original: Path,
                  original_record: dict[str, Any]) -> Path:
    """Use the first hash-matching copy, including fallback from interrupted downloads."""
    candidates = [(selected.parent / record["image_path"]).resolve(),
                  (original.parent / original_record["image_path"]).resolve()]
    for path in candidates:
        if path.is_file() and sha(path.read_bytes()) == record["image_sha256"]:
            return path
    raise ValueError(f"No image copy matches the expected checksum: {candidates}")


def cell(record: dict[str, Any]) -> tuple[str, str]:
    return record["example_id"], record["prompt_strategy"]


def valid_indices(indices: list[int], size: int, name: str) -> set[int]:
    if (len(indices) != len(set(indices)) or
            any(type(i) is not int or not 0 <= i < size for i in indices)):
        raise ValueError(f"Invalid or duplicate {name} indices")
    return set(indices)


def merge_batch(original: dict[str, Any], rerun: dict[str, Any], original_hash: str,
                original_name: str, rerun_name: str) -> list[tuple[dict[str, Any], str]]:
    """Use a rerun only for completed attempts; never choose by factual accuracy."""
    if any(original[k] != rerun[k] for k in INVARIANTS):
        raise ValueError("Original/rerun model, data, prompts or inference settings differ")
    retry = rerun["retry_run"]
    if retry["source_sha256"] != original_hash:
        raise ValueError("Rerun belongs to a different original file (source hash mismatch)")
    old, new = original["results"], rerun["results"]
    if len(old) != len(new) or [cell(r) for r in old] != [cell(r) for r in new]:
        raise ValueError("Rerun has a different record order or chart/strategy inventory")
    completed = valid_indices(retry["completed_indices"], len(old), "completed")
    planned = valid_indices([t["index"] for t in retry["tasks"]], len(old), "planned")
    if not completed <= planned:
        raise ValueError("Completed attempt is absent from retry plan")
    expected_cells = {(r["example_id"], s) for r in old for s in STRATEGIES}
    if len({cell(r) for r in old}) != len(old) or set(map(cell, old)) != expected_cells:
        raise ValueError("Original batch must have exactly four strategies per chart")
    if len(expected_cells) != original["sample_size"] * 4:
        raise ValueError("Original sample_size does not match chart inventory")
    backend = SimpleNamespace(MODEL_ID=original["model"])
    merged = []
    for i, (before, after) in enumerate(zip(old, new)):
        for key in ("example_id", "dataset_index", "prompt_strategy", "question",
                    "correct_answer", "image_sha256", "system_prompt"):
            if before[key] != after[key]:
                raise ValueError(f"Changed identity/evidence/prompt: record {i}, {key}")
        attempted = i in completed
        if attempted and after.get("retry", {}).get("outcome") not in {
                "repaired", "still_invalid", "draft_failed"}:
            raise ValueError(f"Missing repair outcome for completed record {i}")
        record = copy.deepcopy(after if attempted else before)
        source_name = rerun_name if attempted else original_name
        record["effective_max_new_tokens"] = (after.get("effective_max_new_tokens",
            retry["target_max_new_tokens"]) if attempted else original["max_new_tokens"])
        record["effective_draft_max_new_tokens"] = (after.get("effective_draft_max_new_tokens",
            original["max_new_tokens"]) if attempted else original["max_new_tokens"])
        final_issues = problems(record)
        draft_issues = draft_problems(record, backend)
        pending = i in planned - completed
        record["consolidation"] = {
            "source": source_name, "source_record_index": i,
            "original_source": original_name, "sampling_seed": original["seed"],
            "selection": "completed_rerun" if attempted else "original",
            "retry_pending": pending,
            "technical_status": "retry_pending" if pending else (
                "needs_review" if final_issues or draft_issues else "ready"),
            "final_issues": final_issues, "draft_issues": draft_issues,
        }
        merged.append((record, source_name))
    return merged


def build_model(name: str, source_root: Path) -> tuple[dict[str, Any], dict[str, Path], dict[str, Any]]:
    folder = MODELS[name]
    records, sources, images = [], [], {}
    template = None
    target_limits = set()
    seen = set()
    chart_facts = {}
    for batch in (folder, folder + "_batch2"):
        original_name = f"{batch}/results.json"
        rerun_name = f"{folder}_rerun/{batch}/results.json"
        original, original_hash = read(source_root / original_name)
        rerun, rerun_hash = read(source_root / rerun_name)
        if template is None:
            template = original
        if any(original[k] != template[k] for k in INVARIANTS):
            raise ValueError(f"Incompatible batches for {name}")
        target_limits.add(rerun["retry_run"]["target_max_new_tokens"])
        sources.append({"original": original_name, "original_sha256": original_hash,
                        "rerun": rerun_name, "rerun_sha256": rerun_hash,
                        "rerun_status": rerun["status"], "sampling_seed": original["seed"],
                        "completed_attempts": len(rerun["retry_run"]["completed_indices"]),
                        "planned_attempts": len(rerun["retry_run"]["tasks"]),
                        "original_generation": original.get("generation"),
                        "original_torch_version": original.get("torch_version"),
                        "original_transformers_version": original.get("transformers_version"),
                        "retry_sessions": rerun["retry_run"].get("sessions", [])})
        for record, selected in merge_batch(original, rerun, original_hash, original_name, rerun_name):
            if cell(record) in seen:
                raise ValueError(f"Duplicate chart/strategy across batches: {cell(record)}")
            seen.add(cell(record))
            facts = (record["question"], record["correct_answer"], record["image_sha256"], record["dataset_index"])
            figure = record["example_id"]
            if figure in chart_facts and chart_facts[figure] != facts:
                raise ValueError(f"Conflicting evidence for {figure}")
            chart_facts[figure] = facts
            source_image = resolve_image(record, source_root / selected,
                source_root / original_name,
                original["results"][record["consolidation"]["source_record_index"]])
            image_hash = record["image_sha256"]
            record["consolidation"]["image_source"] = source_image.relative_to(source_root).as_posix()
            record["consolidation"]["image_fallback_used"] = source_image != (
                (source_root / selected).parent / record["image_path"]).resolve()
            suffix = source_image.suffix.lower()
            if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
                raise ValueError(f"Unsupported image format: {source_image}")
            relative = f"images/{image_hash}{suffix}"
            images[relative] = source_image
            record["image_path"] = relative
            records.append(record)
    if len(target_limits) != 1:
        raise ValueError("Batches have different target token limits")
    records.sort(key=lambda r: (r["dataset_index"], r["example_id"], STRATEGIES.index(r["prompt_strategy"])))
    order = {figure: i + 1 for i, figure in enumerate(dict.fromkeys(r["example_id"] for r in records))}
    for record in records:
        record["consolidation"]["original_sample_number"] = record["sample_number"]
        record["sample_number"] = order[record["example_id"]]
    ready_final = sum(not r["consolidation"]["final_issues"] for r in records)
    ready_full = sum(not r["consolidation"]["final_issues"] and
                     not r["consolidation"]["draft_issues"] for r in records)
    pending = sum(r["consolidation"]["retry_pending"] for r in records)
    complete_charts = sum(all(not r["consolidation"]["final_issues"] and
                         not r["consolidation"]["draft_issues"] for r in records if r["example_id"] == figure)
                         for figure in order)
    stats = {"model": template["model"], "charts": len(order), "records": len(records),
             "completed_rerun_records": sum(r["consolidation"]["selection"] == "completed_rerun" for r in records),
             "pending_retries": pending, "technically_ready_final": ready_final,
             "technically_ready_including_draft": ready_full, "complete_charts": complete_charts,
             "charts_with_image_fallback": len({r["example_id"] for r in records
                 if r["consolidation"]["image_fallback_used"]}),
             "repair_outcomes": dict(sorted(Counter(r["retry"]["outcome"] for r in records if "retry" in r).items()))}
    result = {k: copy.deepcopy(template[k]) for k in INVARIANTS}
    result.update({"status": "consolidated_with_pending_retries" if pending else (
        "complete" if ready_full == len(records) else "consolidated_with_issues"),
        "sample_size": len(order), "selected_indices": sorted({r["dataset_index"] for r in records}),
        "max_new_tokens": next(iter(target_limits)),
        "generation": {**template["generation"], "max_new_tokens": next(iter(target_limits))},
        "consolidation": {"version": 1,
            "policy": "completed rerun replaces original, including unsuccessful attempts; otherwise retain original",
            "technical_checks_are_not_correctness_labels": True,
            "token_limit_note": "max_new_tokens is the target cap; effective limits are recorded per response",
            "sources": sources, "summary": stats}, "results": records})
    return result, images, stats


def consolidate(source_root: Path, output_root: Path) -> dict[str, Any]:
    """Validate everything before writing; refuse to change existing outputs."""
    source_root, output_root = source_root.resolve(), output_root.resolve()
    forbidden = [source_root / folder for folder in MODELS.values()]
    forbidden += [source_root / (folder + "_batch2") for folder in MODELS.values()]
    forbidden += [source_root / (folder + "_rerun") for folder in MODELS.values()]
    if output_root == source_root or any(output_root.is_relative_to(p.resolve()) for p in forbidden):
        raise ValueError("Output must be separate from all source batch/rerun directories")
    artifacts, summary = {}, {}
    for name in sorted(MODELS):
        document, images, stats = build_model(name, source_root)
        artifacts[output_root / name / "results.json"] = encode(document)
        summary[name] = stats
        for relative, path in images.items():
            artifacts[output_root / name / relative] = path
    artifacts[output_root / "summary.json"] = encode(summary)
    # Also verify model pairing: same charts, questions, reference answers and image bytes.
    documents = [json.loads(artifacts[output_root / name / "results.json"]) for name in sorted(MODELS)]
    facts = [{r["example_id"]: (r["question"], r["correct_answer"], r["image_sha256"])
              for r in doc["results"]} for doc in documents]
    if facts[0] != facts[1]:
        raise ValueError("Models do not cover the same charts/questions/images")
    for destination, content in artifacts.items():
        if destination.exists():
            expected = content if isinstance(content, bytes) else content.read_bytes()
            if destination.read_bytes() != expected:
                raise FileExistsError(f"Refusing to overwrite {destination}; choose a new --output-root")
    for destination, content in artifacts.items():
        if destination.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            destination.write_bytes(content)
        else:
            shutil.copyfile(content, destination)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "consolidated")
    args = parser.parse_args()
    print(encode(consolidate(args.source_root, args.output_root)).decode(), end="")


if __name__ == "__main__":
    main()
