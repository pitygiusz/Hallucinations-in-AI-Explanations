"""Read-only combined analysis of compatible judge runs; no API requests."""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import judge_common as shared


def load_analysis(run_paths: list[Path], *, iterations: int = 2000, seed: int = 42) -> dict:
    """Recalculate metrics from available final assessments across disjoint runs.

    Pending task slots are retained in the audit inventory, but not described as
    assessed responses. Each metric independently excludes unresolved labels.
    """
    manifests, all_rows, judgments, usage, files = [], [], [], [], []
    seen_responses, seen_cells, seen_tasks = set(), set(), set()
    compatibility = ["version", "provider", "model", "effort", "prompts", "schemas", "policy",
                     "answer_max_output_tokens", "grounding_max_output_tokens"]
    for run in run_paths:
        run = run.resolve()
        manifest = shared.load_manifest(run)
        if manifests and any(manifest.get(k) != manifests[0].get(k) for k in compatibility):
            raise ValueError(f"Incompatible judge configuration: {run}")
        rows, _ = shared.joined(run, manifest)
        for row in rows:
            identity = (row["chart_id"], row["model"], row["strategy"])
            if row["response_id"] in seen_responses or identity in seen_cells:
                raise ValueError(f"Overlapping response across runs: {identity}")
            seen_responses.add(row["response_id"]); seen_cells.add(identity)
            row["analysis_source_run"] = str(run)
        for task in manifest["tasks"]:
            if task["custom_id"] in seen_tasks:
                raise ValueError(f"Duplicate task: {task['custom_id']}")
            seen_tasks.add(task["custom_id"])
        manifests.append(manifest); all_rows.extend(rows)
        judgments.extend(shared.lines(run / "judgments.jsonl"))
        if (run / "usage.jsonl").exists(): usage.extend(shared.lines(run / "usage.jsonl"))
        files.extend(run / name for name in ["manifest.json", "records.jsonl", "judgments.jsonl", "usage.jsonl"]
                     if (run / name).exists())
    outcomes = {r["custom_id"]: r for r in judgments}
    active = [r for r in all_rows if r["judge_answer_status"] == "valid" or r["judge_grounding_status"] == "valid"]
    if not active: raise ValueError("No available final-response assessments")
    groups = {"all": active}
    for row in active:
        groups.setdefault(f"model={row['model']}", []).append(row)
        groups.setdefault(f"model={row['model']}|strategy={row['strategy']}", []).append(row)
    estimates = {name: {metric: shared.estimate(group, metric, iterations, seed)
                       for metric in shared.metric_values(group[0])} for name, group in groups.items()}
    repeats = {}
    for field in [*shared.FIELDS, "either"]:
        for kind in ["contradicted", "unsupported"]:
            pairs = []
            for row in active:
                repeated = outcomes.get(row["response_id"] + "-grounding-1", {}).get("judgment")
                if not repeated: continue
                if field == "either":
                    values = [shared.field_metrics(repeated, row, f)[kind] for f in shared.FIELDS if row[f]]
                    after = True if any(v is True for v in values) else False if values and all(v is False for v in values) else None
                    before = row["either_" + kind]
                else:
                    after = shared.field_metrics(repeated, row, field)[kind]
                    before = row[field + "_metrics"][kind]
                if before is not None and after is not None: pairs.append((before, after))
            repeats[field + "_" + kind] = shared.agreement(pairs)
    totals = {key: sum(u["usage"].get(key, 0) for u in usage)
              for key in ["input_tokens", "output_tokens", "total_tokens"]}
    totals["reasoning_tokens"] = sum((u["usage"].get("output_tokens_details") or {}).get("reasoning_tokens", 0) for u in usage)
    totals["cached_input_tokens"] = sum((u["usage"].get("input_tokens_details") or {}).get("cached_tokens", 0) for u in usage)
    progress = {
        "available_task_judgments": sum(r["status"] == "valid" for r in judgments),
        "responses_with_available_final_assessment": len(active),
        "charts_with_available_final_assessment": len({r["chart_id"] for r in active}),
        "available_final_answer_judgments": sum(r["judge_answer_status"] == "valid" for r in all_rows),
        "resolved_final_answer_labels": sum(r["answer_correct"] is not None for r in all_rows),
        "available_final_grounding_judgments": sum(r["judge_grounding_status"] == "valid" for r in all_rows),
        "resolved_final_explanation_labels": sum(r["final_explanation_metrics"]["unsupported"] is not None for r in all_rows),
        "jointly_resolved_responses": sum(r["answer_correct"] is not None and r["final_explanation_metrics"]["unsupported"] is not None for r in all_rows),
        "source_response_records": len(all_rows), "source_charts": len({r["chart_id"] for r in all_rows}),
    }
    combined_manifest = copy.deepcopy(manifests[0])
    combined_manifest.update(chart_limit=None,
        tasks=[t for m in manifests for t in m["tasks"]], chunks=[c for m in manifests for c in m["chunks"]])
    runtime = {c["batch_id"]: c["batch_snapshot"]["completed_at"] - c["batch_snapshot"]["created_at"]
               for m in manifests for c in m["chunks"] if c.get("batch_snapshot", {}).get("completed_at")}
    summary = {"groups": estimates, "primary_metric": "correct_answer_final_explanation_unsupported",
        "paired_strategy_comparisons": shared.paired_comparisons(active, iterations, seed),
        "progress": progress, "repeat_stability": repeats, "judgment_coverage": dict(Counter(r["status"] for r in judgments)),
        "usage_including_retries_and_repeats": totals, "batch_runtime_seconds": runtime,
        "judge_model_requested": manifests[0]["model"], "stage": manifests[0].get("stage"),
        "bootstrap": {"unit": "chart", "iterations": iterations, "seed": seed},
        "human_agreement": {"available": False, "reason": "Independent human labels not supplied."},
        "validation": {"status": "not_validated"}, "estimated_api_cost": None}
    return {"summary": summary, "manifest": combined_manifest, "rows": active, "all_rows": all_rows,
            "judgments": judgments, "usage": usage, "input_files": files,
            "input_hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
