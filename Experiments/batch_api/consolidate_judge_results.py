"""Consolidate disjoint judge runs and recalculate pooled statistics, offline.

Defaults to the two Gemma runs and outputs/judge/consolidated/gemma. For Qwen,
pass --runs RUN1 RUN2 --output outputs/judge/consolidated/qwen. Original runs
are never changed. Identical inputs are a no-op; --refresh replaces a previous
export made by this script after the new export has been fully validated.
"""
from __future__ import annotations

import argparse
import copy
import os
import shutil
import tempfile
import uuid
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import judge_common as shared

DEFAULT_ROOT = shared.ROOT / "outputs" / "judge"
DEFAULT_RUNS = [DEFAULT_ROOT / "openai_gemma_combined_v6",
                DEFAULT_ROOT / "openai_gemma_remaining225_v6"]
FORMAT = "consolidated-judge-v1"


def consolidate(runs: list[Path], output: Path, *, bootstrap: int = 2000,
                seed: int = 42, refresh: bool = False) -> dict:
    runs = sorted({p.resolve() for p in runs})
    output = output.resolve()
    if not runs or any(output == p or p.is_relative_to(output) or output.is_relative_to(p) for p in runs):
        raise ValueError("Output must be separate from all source runs.")
    manifests, records, judgments, usage, images, hashes = [], [], [], [], {}, {}
    seen_responses, seen_cells, seen_tasks = set(), set(), set()
    for run in runs:
        manifest = shared.load_manifest(run)
        if manifest.get("consolidation"):
            raise ValueError("Use original runs, not an already consolidated export.")
        if manifests and (shared.judging_hash(manifest) != shared.judging_hash(manifests[0]) or
                         any(manifest.get(k) != manifests[0].get(k)
                             for k in ["stage", "validation_evidence"])):
            raise ValueError(f"Incompatible judge configuration: {run}")
        manifests.append(manifest)
        rows = shared.lines(run / "records.jsonl")
        row_map = {r["response_id"]: r for r in rows}
        task_map = {t["custom_id"]: t for t in manifest["tasks"]}
        if len(task_map) != len(manifest["tasks"]):
            raise ValueError(f"Duplicate task in {run}")
        for row in rows:
            identity = (row["chart_id"], row["model"], row["strategy"])
            if row["response_id"] in seen_responses or identity in seen_cells:
                raise ValueError(f"Overlapping response: {identity}")
            seen_responses.add(row["response_id"]); seen_cells.add(identity)
            image = Path(row["image_path"])
            image = image if image.is_absolute() else run / image
            data_hash = shared.digest(image.read_bytes())
            if data_hash != row["image_sha256"]:
                raise ValueError(f"Image hash mismatch: {image}")
            relative = f"images/{data_hash}{image.suffix.lower()}"
            images[relative] = image
            row = copy.deepcopy(row)
            row["image_path"] = str(output / relative)
            row["judge_source_run"] = str(run)
            records.append(row)
        source_judgments = shared.lines(run / "judgments.jsonl")
        ids = [r["custom_id"] for r in source_judgments]
        if len(set(ids)) != len(ids) or set(ids) - task_map.keys():
            raise ValueError(f"Duplicate or unexpected judgment in {run}")
        outcome_map = {r["custom_id"]: r for r in source_judgments}
        for key, task in task_map.items():
            if key in seen_tasks:
                raise ValueError(f"Duplicate task across runs: {key}")
            seen_tasks.add(key)
            outcome = outcome_map.get(key, {"custom_id": key, "status": "missing"})
            if outcome["status"] == "valid":
                shared.validate_judgment(task["kind"], outcome["judgment"],
                                         row_map[task["response_id"]], manifest["schemas"])
            elif outcome["status"] not in {"invalid", "missing"}:
                raise ValueError(f"Unknown outcome status: {outcome['status']}")
            judgments.append({**outcome, "judge_source_run": str(run)})
        if (run / "usage.jsonl").exists():
            for entry in shared.lines(run / "usage.jsonl"):
                if entry["custom_id"] not in task_map:
                    raise ValueError(f"Unexpected usage task in {run}")
                usage.append({**entry, "judge_source_run": str(run)})
        for name in ["manifest.json", "records.jsonl", "judgments.jsonl", "usage.jsonl"]:
            path = run / name
            if path.exists():
                hashes[str(path)] = shared.digest(path.read_bytes())
    if len({r["model"] for r in records}) != 1:
        raise ValueError("Export one generation model at a time (Gemma or Qwen).")
    facts = {}
    for row in records:
        value = (row["question"], row["correct_answer"], row["image_sha256"])
        if row["chart_id"] in facts and facts[row["chart_id"]] != value:
            raise ValueError(f"Conflicting chart/question identity: {row['chart_id']}")
        facts[row["chart_id"]] = value
    provenance = {"format": FORMAT, "source_runs": list(map(str, runs)), "input_sha256": hashes,
                  "bootstrap": bootstrap, "seed": seed}
    marker = output / "consolidation.json"
    if output.exists():
        if not marker.is_file() or shared.read(marker).get("format") != FORMAT:
            raise FileExistsError(f"Not an export made by this script: {output}")
        previous = shared.read(marker)
        if all(previous.get(k) == v for k, v in provenance.items()):
            if all((output / p).is_file() and shared.digest((output / p).read_bytes()) == h
                   for p, h in previous["output_sha256"].items()):
                print(f"Unchanged: {output}")
                return shared.read(output / "summary.json")
        if not refresh:
            raise FileExistsError("Inputs/export changed. Use --refresh or a different --output.")
    records.sort(key=lambda r: (r.get("dataset_index") is None, r.get("dataset_index"),
                                r["chart_id"], r["strategy"]))
    judgments.sort(key=lambda r: r["custom_id"])
    merged = copy.deepcopy(manifests[0])
    merged.update(chart_limit=None, tasks=[t for m in manifests for t in m["tasks"]],
                  consolidation={"format": FORMAT, "source_runs": list(map(str, runs)),
                                 "read_only_export": True}, initial_requests=[], chunks=[])
    merged["sources"] = [s for m in manifests for s in m["sources"]]
    # Keep frozen request shards in their source runs rather than duplicating
    # hundreds of MB of embedded chart images. Paths remain relative to export.
    for run, manifest in zip(runs, manifests):
        for field in ["initial_requests", "chunks"]:
            for original in manifest[field]:
                item = copy.deepcopy(original)
                path = (run / item["path"]).resolve()
                if shared.digest(path.read_bytes()) != item["sha256"]:
                    raise ValueError(f"Request shard hash mismatch: {path}")
                item["path"] = os.path.relpath(path, output)
                merged[field].append(item)
    for key in ["excluded_chart_ids", "excluded_image_sha256"]:
        merged[key] = sorted(set.intersection(*(set(m.get(key, [])) for m in manifests)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".judge-consolidate-", dir=output.parent) as temp:
        staging = Path(temp) / "export"
        staging.mkdir()
        shared.jsonl(staging / "records.jsonl", records)
        shared.jsonl(staging / "judgments.jsonl", judgments)
        shared.jsonl(staging / "usage.jsonl", usage)
        merged["records_sha256"] = shared.digest((staging / "records.jsonl").read_bytes())
        merged["protocol_sha256"] = shared.protocol_hash(merged)
        # Reporting from staging needs shard paths relative to staging. Store
        # absolute references temporarily, then restore the final relative paths.
        final_manifest = copy.deepcopy(merged)
        for field in ["initial_requests", "chunks"]:
            for item in merged[field]:
                item["path"] = str((output / item["path"]).resolve())
        merged["protocol_sha256"] = shared.protocol_hash(merged)
        shared.save(staging / "manifest.json", merged)
        shared.report(SimpleNamespace(run=staging, human_labels=None, bootstrap=bootstrap, seed=seed,
            input_usd_per_million=None, output_usd_per_million=None, cached_input_usd_per_million=None))
        shared.save(staging / "manifest.json", final_manifest)
        for relative, image in images.items():
            destination = staging / relative
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(image, destination)
        # Validate source snapshots again before publishing the complete export.
        if any(shared.digest(Path(p).read_bytes()) != h for p, h in hashes.items()):
            raise ValueError("A source run changed while consolidating; rerun after collection finishes.")
        provenance["output_sha256"] = {p.relative_to(staging).as_posix(): shared.digest(p.read_bytes())
                                        for p in staging.rglob("*") if p.is_file()}
        shared.save(staging / "consolidation.json", provenance)
        backup = output.with_name(output.name + ".previous-" + uuid.uuid4().hex)
        if output.exists():
            output.rename(backup)
        try:
            staging.rename(output)
        except BaseException:
            if backup.exists(): backup.rename(output)
            raise
        if backup.exists(): shutil.rmtree(backup)
    summary = shared.read(output / "summary.json")
    print(f"Consolidated: {len(records)} responses / {len(facts)} charts; "
          f"{dict(Counter(j['status'] for j in judgments))}; output: {output}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT / "consolidated" / "gemma")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.bootstrap < 100: parser.error("--bootstrap must be at least 100")
    consolidate(args.runs, args.output, bootstrap=args.bootstrap, seed=args.seed, refresh=args.refresh)


if __name__ == "__main__":
    main()
