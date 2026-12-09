"""Prepare -> submit -> poll -> collect -> report, resuming the same OpenAI run.

Default: all charts from consolidated Gemma, using .env configuration and the
openai_gemma_full_v6 run if present. Running this script submits
paid requests for shards not yet submitted. --prepare-only is fully offline.
No automatic paid retries are performed. Ctrl+C stops local monitoring only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).with_name("openai_batch_judge.py")
DEFAULT_INPUT = ROOT / "outputs/consolidated/gemma/results.json"
DEFAULT_RUN = ROOT / "outputs/judge/openai_gemma_full_v6"
TERMINAL = {"completed", "failed", "expired", "cancelled"}


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path, default=[DEFAULT_INPUT])
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--model", help="New run: overrides OPENAI_MODEL_ID. Existing run: must match its frozen model.")
    parser.add_argument("--chart-limit", type=int, default=None,
                        help="Optional chart limit. Default: every eligible chart in the inputs.")
    parser.add_argument("--stage", choices=["development", "validation", "evaluation"], default="development")
    parser.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--answer-tokens", type=int, default=2048)
    parser.add_argument("--grounding-tokens", type=int, default=12000)
    parser.add_argument("--repeat-fraction", type=float, default=0.05)
    parser.add_argument("--max-shard-mb", type=float, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--validated-run", type=Path)
    parser.add_argument("--human-labels", type=Path)
    parser.add_argument("--exclude-run", type=Path, action="append", default=[])
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--chart-metadata", type=Path)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--max-wait-hours", type=float, default=26)
    parser.add_argument("--prepare-only", action="store_true", help="Prepare/check local files and stop without API requests.")
    parser.add_argument("--no-wait", action="store_true", help="Submit missing shards and return; rerun later to collect/report.")
    args = parser.parse_args(argv)
    if not 1 <= args.poll_seconds <= 60 or args.max_wait_hours <= 0:
        parser.error("--poll-seconds must be 1..60 and --max-wait-hours must be positive.")
    if (args.chart_limit is not None and args.chart_limit < 1) or args.bootstrap < 100:
        parser.error("Use a positive chart limit and at least 100 bootstrap replicates.")
    if min(args.answer_tokens, args.grounding_tokens) < 1 or not 0 <= args.repeat_fraction <= 1 or not 0 < args.max_shard_mb <= 190:
        parser.error("Invalid token limit, repeat fraction, or shard size.")
    if args.stage == "evaluation" and not (args.validated_run and args.human_labels):
        parser.error("Evaluation requires --validated-run and --human-labels.")
    if args.stage == "validation" and not args.exclude_run:
        parser.error("Validation requires --exclude-run pointing to development data.")
    args.run = resolve(args.run)
    args.inputs = [resolve(path) for path in args.inputs]
    for field in ("validated_run", "human_labels", "policy", "chart_metadata"):
        if getattr(args, field) is not None:
            setattr(args, field, resolve(getattr(args, field)))
    args.exclude_run = [resolve(path) for path in args.exclude_run]
    return args


def prepare_options(args: argparse.Namespace) -> list[str]:
    options = [str(path) for path in args.inputs]
    for field in ("stage", "chart_limit", "effort", "answer_tokens", "grounding_tokens",
                  "repeat_fraction", "max_shard_mb", "seed", "model", "validated_run",
                  "human_labels", "policy", "chart_metadata"):
        value = getattr(args, field)
        if value is not None:
            options.extend(["--" + field.replace("_", "-"), str(value)])
    for path in args.exclude_run:
        options.extend(["--exclude-run", str(path)])
    return options


def execute(command: str, run: Path, options: list[str] | None = None) -> None:
    print(f"\nPipeline: {command} — {run}", flush=True)
    subprocess.run([sys.executable, "-u", str(RUNNER), command,
                    "--run", str(run), *(options or [])], cwd=ROOT, check=True)


@contextmanager
def run_lock(run: Path) -> Iterator[None]:
    """Prevent two local pipeline processes from submitting the same run (Mac/Linux)."""
    import fcntl
    run.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock file: unlinking a locked inode can let another process bypass it.
    with (run.parent / f".{run.name}.pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another pipeline process is using {run}") from error
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def check_resume(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    if manifest.get("provider", "openai") != "openai":
        raise ValueError("The run belongs to another provider.")
    sources = manifest["sources"]
    if [Path(s["path"]).resolve() for s in sources] != args.inputs:
        raise ValueError("Inputs differ from the existing run; choose a new --run.")
    for path, source in zip(args.inputs, sources):
        if digest(path) != source["sha256"]:
            raise ValueError(f"Source changed after preparation: {path}. Choose a new --run.")
    expected = {"stage": args.stage, "chart_limit": args.chart_limit,
                "effort": args.effort, "seed": args.seed, "repeat_fraction": args.repeat_fraction,
                "max_shard_mb": args.max_shard_mb, "answer_max_output_tokens": args.answer_tokens,
                "grounding_max_output_tokens": args.grounding_tokens}
    if args.model is not None:
        expected["model"] = args.model
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"{key} differs from the frozen run; use its settings or a new --run.")
    if args.policy and read(args.policy) != manifest["policy"]:
        raise ValueError("Policy differs from the frozen run; choose a new --run.")
    evidence = manifest.get("validation_evidence") or {}
    if args.validated_run and Path(evidence.get("run", "")).resolve() != args.validated_run:
        raise ValueError("Validation run differs from the saved evidence.")
    if args.stage == "evaluation" and digest(args.human_labels) != evidence.get("human_labels_sha256"):
        raise ValueError("Human validation labels changed.")
    # The existing runner validates the complete frozen protocol/request hashes.
    # Do this offline even for --prepare-only and before any submit/status call.
    import openai_batch_judge as judge
    judge.load_manifest(args.run)


def workflow(args: argparse.Namespace) -> int:
    manifest_path = args.run / "manifest.json"
    with run_lock(args.run):
        if not manifest_path.exists():
            if args.run.exists():
                raise FileExistsError(f"Incomplete/unrecognized run directory: {args.run}; choose a new --run.")
            execute("prepare", args.run, prepare_options(args))
        manifest = read(manifest_path)
        check_resume(args, manifest)
        records = [json.loads(line) for line in (args.run / "records.jsonl").read_text().splitlines() if line.strip()]
        print(f"Frozen model: {manifest['model']}; stage: {manifest['stage']}; "
              f"charts: {len({r['chart_id'] for r in records})}; responses: {len(records)}; "
              f"chart limit: {manifest['chart_limit'] or 'all'}; requests: {len(manifest['tasks'])}", flush=True)
        if args.prepare_only:
            print("Local preparation/check complete. No API requests sent.", flush=True)
            return 0
        if any(not chunk.get("batch_id") for chunk in manifest["chunks"]):
            # The runner refuses an uncertain earlier submission; never retry it blindly.
            execute("submit", args.run)
        else:
            print("Using existing batch IDs; no duplicate submission.", flush=True)
        if args.no_wait:
            print("Submission recorded. Rerun this command without --no-wait to monitor and report.", flush=True)
            return 0
        started = time.monotonic()
        while True:
            execute("status", args.run)
            manifest = read(manifest_path)
            chunks = manifest["chunks"]
            if chunks and all(c.get("batch_id") and c.get("status") in TERMINAL for c in chunks):
                break
            if time.monotonic() - started >= args.max_wait_hours * 3600:
                print("Monitoring time limit reached; remote batches keep running. Rerun the same command.", flush=True)
                return 3
            time.sleep(args.poll_seconds)
        execute("collect", args.run)
        report_options = ["--bootstrap", str(args.bootstrap), "--seed", str(args.seed)]
        if args.human_labels:
            report_options.extend(["--human-labels", str(args.human_labels)])
        execute("report", args.run, report_options)
        outcomes = [json.loads(line) for line in (args.run / "judgments.jsonl").read_text().splitlines() if line.strip()]
        by_id = {row["custom_id"]: row for row in outcomes}
        counts = Counter(by_id.get(t["custom_id"], {"status": "missing"})["status"] for t in manifest["tasks"])
        complete = (all(c["status"] == "completed" for c in chunks) and counts["valid"] == len(manifest["tasks"]))
        print(f"Judgment coverage: {dict(counts)}", flush=True)
        print(f"Report: {args.run / 'summary.json'}\nMetrics: {args.run / 'metrics.csv'}", flush=True)
        if not complete:
            print("Report contains incomplete/invalid results. No paid retries were submitted automatically.", flush=True)
            return 2
        return 0


def main() -> int:
    args = parse_args()
    try:
        return workflow(args)
    except KeyboardInterrupt:
        print("\nLocal monitoring stopped. Remote batches are not cancelled; rerun the same command.", file=sys.stderr)
        return 130
    except subprocess.CalledProcessError as error:
        print(f"Pipeline stopped at the failed step (exit {error.returncode}). "
              "State is preserved; inspect the error before rerunning.", file=sys.stderr)
        return error.returncode or 1
    except (ValueError, RuntimeError, FileExistsError, OSError) as error:
        print(f"Pipeline stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
