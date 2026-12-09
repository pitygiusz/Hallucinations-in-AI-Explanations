"""Repair invalid/missing collected Batch judgments using synchronous Responses.

Reuses frozen request bodies, never rejudges a valid task, and checkpoints each
response before updating judgments/usage. No automatic network retries.
"""
from __future__ import annotations

import argparse
import fcntl
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import judge_common as shared
import openai_batch_judge as batch


def repair(run: Path, *, dry_run: bool = False, limit: int | None = None,
           retry_uncertain: bool = False, api: Any = None) -> dict[str, int]:
    run = run.resolve()
    manifest = batch.load_manifest(run)
    if any(c.get("status") not in batch.TERMINAL or not c.get("batch_id")
           for c in manifest["chunks"]):
        raise ValueError("Run collect after all submitted batches finish before synchronous repair.")
    records = {r["response_id"]: r for r in shared.lines(run / "records.jsonl")}
    outcomes = {r["custom_id"]: r for r in shared.lines(run / "judgments.jsonl")}
    usage = shared.lines(run / "usage.jsonl") if (run / "usage.jsonl").exists() else []
    batch.merge_direct(run, manifest, records, outcomes, usage)
    tasks = {t["custom_id"]: t for t in manifest["tasks"]}
    wanted = {key for key in tasks if outcomes.get(key, {}).get("status") != "valid"}
    requests = {}
    for chunk in manifest["chunks"]:
        path = run / chunk["path"]
        if shared.digest(path.read_bytes()) != chunk["sha256"]:
            raise ValueError(f"Request file changed: {path}")
        for item in shared.lines(path):
            key = item["custom_id"]
            if key in wanted:
                if key in requests and item != requests[key]:
                    raise ValueError(f"Conflicting request bodies: {key}")
                requests[key] = item
    if set(requests) != wanted:
        raise ValueError("Some failed tasks have no saved request body.")
    selected = sorted(wanted)[:limit]
    print(f"{run.name}: {len(wanted)} invalid/missing tasks; {len(selected)} selected; "
          f"model={manifest['model']}; transport=Responses API", flush=True)
    for key in selected:
        print(f"  {key}", flush=True)
    if dry_run:
        return dict(Counter(r["status"] for r in outcomes.values()))

    folder = run / "responses_retry"
    folder.mkdir(exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        outcomes = {r["custom_id"]: r for r in shared.lines(run / "judgments.jsonl")}
        usage = shared.lines(run / "usage.jsonl") if (run / "usage.jsonl").exists() else []
        batch.merge_direct(run, manifest, records, outcomes, usage)
        selected = [key for key in selected if outcomes.get(key, {}).get("status") != "valid"]
        # A started call without a saved response may have been billed. Require
        # explicit opt-in rather than silently paying for the same call again.
        for path in folder.glob("*.started.json"):
            entry = shared.read(path)
            response_path = path.with_name(path.name.replace(".started.json", ".response.json"))
            if entry["custom_id"] in selected and not response_path.exists() and not retry_uncertain:
                raise RuntimeError(f"Uncertain previous API call: {path.name}. Check the dashboard; "
                                   "use --retry-uncertain only to deliberately send another paid call.")

        def checkpoint() -> None:
            batch.merge_direct(run, manifest, records, outcomes, usage)
            for name, rows in [("judgments.jsonl", list(outcomes.values())), ("usage.jsonl", usage)]:
                temporary = run / (name + ".tmp")
                shared.jsonl(temporary, rows)
                temporary.replace(run / name)

        checkpoint()
        if selected:
            api = api if api is not None else batch.client()
        for number, key in enumerate(selected, 1):
            stem = f"{key}-{uuid.uuid4().hex}"
            entry = {"custom_id": key, "started_at": shared.stamp(),
                     "protocol_hash": manifest["protocol_sha256"],
                     "request_sha256": shared.digest(shared.encode(requests[key]))}
            shared.save(folder / (stem + ".started.json"), entry)
            # client() disables SDK retries. Preserve an unfinished marker on
            # exceptions/interruption because completion and billing are unknown.
            response = api.responses.create(**requests[key]["body"])
            item = {**entry, "response": {"status_code": 200,
                    "body": response.model_dump(mode="json")}}
            shared.save(folder / (stem + ".response.json"), item)
            checkpoint()
            print(f"[{number}/{len(selected)}] {key}: {outcomes[key]['status']}", flush=True)
    counts = dict(Counter(r["status"] for r in outcomes.values()))
    print(counts, flush=True)
    print("Refresh metrics with openai_batch_judge.py report --run " + str(run), flush=True)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="List selected tasks without API calls or writes.")
    parser.add_argument("--limit", type=int, help="Maximum paid calls in this invocation.")
    parser.add_argument("--retry-uncertain", action="store_true",
                        help="Allow another paid call after an interrupted request with unknown outcome.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    repair(args.run, dry_run=args.dry_run, limit=args.limit, retry_uncertain=args.retry_uncertain)


if __name__ == "__main__":
    main()
