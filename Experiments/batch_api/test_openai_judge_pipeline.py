"""Offline orchestration checks: no API calls or paid submissions."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import openai_batch_judge as judge
import run_openai_judge_pipeline as pipeline


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "results.json"
        self.source.write_text('{"results": []}')
        self.run = self.root / "run"
        self.args = pipeline.parse_args([str(self.source), "--run", str(self.run), "--poll-seconds", "1"])
        self.manifest = {"provider": "openai", "model": "frozen-model", "stage": "development",
            "chart_limit": None, "seed": 42, "effort": "medium", "repeat_fraction": .05,
            "answer_max_output_tokens": 2048, "grounding_max_output_tokens": 12000,
            "max_shard_mb": 150, "tasks": [{"custom_id": "task1"}],
            "sources": [{"path": str(self.source), "sha256": pipeline.digest(self.source)}],
            "chunks": [{"batch_id": None, "status": None}]}
        self.calls = []
        self.statuses = iter(["in_progress", "completed"])
        self.outcome = "valid"

    def write_manifest(self):
        self.run.mkdir(exist_ok=True)
        (self.run / "manifest.json").write_text(json.dumps(self.manifest))
        (self.run / "records.jsonl").write_text(json.dumps({"chart_id": "chart1"}) + "\n")

    def execute(self, command, run, options=None):
        self.calls.append(command)
        if command == "prepare":
            self.write_manifest()
        elif command == "submit":
            self.manifest["chunks"][0]["batch_id"] = "batch1"
            self.write_manifest()
        elif command == "status":
            self.manifest["chunks"][0]["status"] = next(self.statuses)
            self.write_manifest()
        elif command == "collect":
            (run / "judgments.jsonl").write_text(json.dumps({"custom_id": "task1", "status": self.outcome}) + "\n")
        elif command == "report":
            (run / "summary.json").write_text('{}')

    def workflow(self):
        with patch.object(pipeline, "execute", self.execute), patch.object(judge, "load_manifest"), patch.object(pipeline.time, "sleep"):
            return pipeline.workflow(self.args)

    def test_complete_pipeline_and_existing_batch_is_not_resubmitted(self):
        self.assertEqual(self.workflow(), 0)
        self.assertEqual(self.calls, ["prepare", "submit", "status", "status", "collect", "report"])
        self.calls.clear()
        self.statuses = iter(["completed"])
        self.assertEqual(self.workflow(), 0)
        self.assertEqual(self.calls, ["status", "collect", "report"])

    def test_prepare_only_has_no_network_steps(self):
        self.args.prepare_only = True
        self.assertEqual(self.workflow(), 0)
        self.assertEqual(self.calls, ["prepare"])

    def test_no_wait_submits_without_polling(self):
        self.args.no_wait = True
        self.assertEqual(self.workflow(), 0)
        self.assertEqual(self.calls, ["prepare", "submit"])

    def test_failed_or_expired_batches_are_collected_and_reported(self):
        self.statuses = iter(["expired"])
        self.outcome = "missing"
        self.assertEqual(self.workflow(), 2)
        self.assertEqual(self.calls[-2:], ["collect", "report"])

    def test_invalid_judgment_does_not_count_as_pipeline_success(self):
        self.statuses = iter(["completed"])
        self.outcome = "invalid"
        self.assertEqual(self.workflow(), 2)
        self.assertEqual(self.calls.count("submit"), 1)

    def test_changed_source_or_settings_stop_before_network(self):
        self.write_manifest()
        self.source.write_text('{"changed": true}')
        with self.assertRaisesRegex(ValueError, "Source changed"):
            self.workflow()
        self.assertEqual(self.calls, [])
        self.manifest["sources"][0]["sha256"] = pipeline.digest(self.source)
        self.manifest["chart_limit"] = 10
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "chart_limit"):
            self.workflow()

    def test_lock_blocks_second_local_process(self):
        with pipeline.run_lock(self.run):
            with self.assertRaisesRegex(RuntimeError, "Another pipeline"):
                with pipeline.run_lock(self.run):
                    self.fail("Second lock unexpectedly succeeded")

    def test_polling_timeout_leaves_remote_batch_alone(self):
        self.statuses = iter(["in_progress"])
        with patch.object(pipeline.time, "monotonic", side_effect=[0, 100000]):
            self.assertEqual(self.workflow(), 3)
        self.assertEqual(self.calls, ["prepare", "submit", "status"])

    def test_uncertain_submission_is_not_automatically_retried(self):
        self.write_manifest()
        def fail_submit(command, run, options=None):
            self.calls.append(command)
            raise subprocess.CalledProcessError(1, ["submit"])
        with patch.object(pipeline, "execute", fail_submit), patch.object(judge, "load_manifest"):
            with self.assertRaises(subprocess.CalledProcessError):
                pipeline.workflow(self.args)
        self.assertEqual(self.calls, ["submit"])

    def test_prepare_options_and_defaults_match_existing_runner(self):
        argv = ["judge", "prepare", "--run", str(self.run), *pipeline.prepare_options(self.args)]
        with patch("sys.argv", argv):
            legacy = judge.shared.parse_args("openai")
        for field in ("inputs", "stage", "chart_limit", "effort", "seed", "repeat_fraction",
                      "answer_tokens", "grounding_tokens", "max_shard_mb"):
            self.assertEqual(getattr(self.args, field), getattr(legacy, field))
        defaults = pipeline.parse_args([])
        self.assertEqual(defaults.inputs, [pipeline.DEFAULT_INPUT])
        self.assertEqual(defaults.run, pipeline.DEFAULT_RUN)
        self.assertIsNone(defaults.chart_limit)
        self.assertNotIn("--chart-limit", pipeline.prepare_options(defaults))

    def test_resume_uses_frozen_model_but_explicit_mismatch_is_rejected(self):
        self.write_manifest()
        with patch.object(judge, "load_manifest"):
            pipeline.check_resume(self.args, self.manifest)
            self.args.model = "another-model"
            with self.assertRaisesRegex(ValueError, "model differs"):
                pipeline.check_resume(self.args, self.manifest)

    def test_large_development_is_allowed_and_validation_gate_is_preserved(self):
        self.assertEqual(pipeline.parse_args(["--chart-limit", "250"]).chart_limit, 250)
        for options in (["--stage", "evaluation"], ["--stage", "validation"]):
            with self.subTest(options=options), self.assertRaises(SystemExit), patch("sys.stderr"):
                pipeline.parse_args(options)


if __name__ == "__main__":
    unittest.main()
