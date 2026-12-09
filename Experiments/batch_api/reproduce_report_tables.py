"""Recalculate the report's strategy metrics/denominators from saved judge data.

Offline; no model downloads, GPU, API requests or changes to source runs.
"""
from __future__ import annotations
import csv
from pathlib import Path
import judge_common as shared

ROOT = shared.ROOT
RUNS = {"Gemma": ROOT / "outputs/judge/consolidated/gemma",
        "Qwen": ROOT / "outputs/judge/openai_qwen_full_v6"}
ORDER = ["direct", "structured", "chain_of_thought", "verification"]
METRICS = ["answer_accuracy", "final_explanation_unsupported",
           "correct_answer_final_explanation_unsupported"]


def reproduce(output: Path = ROOT / "outputs/report_tables") -> None:
    values, hashes, identities = [], {}, []
    for name, run in RUNS.items():
        manifest = shared.load_manifest(run)
        rows, _ = shared.joined(run, manifest)
        identities.append({(r["chart_id"], r["strategy"]):
            (r["question"], r["correct_answer"], r["image_sha256"]) for r in rows})
        if len(rows) != 1000 or len(identities[-1]) != 1000:
            raise ValueError(f"Expected 1,000 unique response records: {run}")
        for file in ["manifest.json", "records.jsonl", "judgments.jsonl"]:
            path = run / file
            hashes[str(path.relative_to(ROOT))] = shared.digest(path.read_bytes())
        for strategy in ORDER:
            group = [r for r in rows if r["strategy"] == strategy]
            for metric in METRICS:
                result = shared.estimate(group, metric, 2000, 42)
                values.append({"model": name, "strategy": strategy, "metric": metric,
                    "numerator": result["numerator"], "denominator": result["denominator"],
                    "percent": 100 * result["value"] if result["value"] is not None else None})
    if identities[0] != identities[1]:
        raise ValueError("The generator runs do not match on chart, strategy and evidence.")
    if any(shared.digest((ROOT / p).read_bytes()) != h for p, h in hashes.items()):
        raise ValueError("Input changed during reproduction.")
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "strategy_metrics.csv"
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader(); writer.writerows(values)
    shared.save(output / "provenance.json", {"input_sha256": hashes,
        "unit": "chart-question pair", "seed": 42, "bootstrap_replicates": 2000,
        "metrics_source": "judge_common.metric_values / estimate"})
    print(destination)
    for row in values:
        print(f"{row['model']} {row['strategy']} {row['metric']}: "
              f"{row['numerator']:g}/{row['denominator']} ({row['percent']:.2f}%)")


if __name__ == "__main__":
    reproduce()
