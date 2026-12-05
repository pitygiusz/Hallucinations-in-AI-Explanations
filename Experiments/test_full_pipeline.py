"""Offline end-to-end orchestration checks; no CUDA, downloads, Slurm or paid API."""
import copy
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_full_pipeline as pipeline


class FullPipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.args = pipeline.parse_args(["--run", str(self.root / "run"), "--n", "1"])
        self.calls = []
        self.pause_gemma = False
        self.different_qwen_chart = False
        self.judge_exit = 0

    def generate_document(self, model):
        path = pipeline.result_path(self.args, model)
        image = path.parent / "images/chart.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"other" if model == "qwen" and self.different_qwen_chart else b"chart")
        image_hash = hashlib.sha256(image.read_bytes()).hexdigest()
        return {"status": "paused" if model == "gemma" and self.pause_gemma else "complete",
                "model": pipeline.MODELS[model][1], "dataset": "princeton-nlp/CharXiv", "split": "validation",
                "dataset_revision": "dataset-pinned", "model_revision": model + "-pinned",
                "sample_size": 1, "seed": self.args.seed, "max_new_tokens": self.args.max_new_tokens,
                "prompt_fingerprint": "shared-prompts", "selected_indices": [3],
                "strategy_prompts": {s: "prompt-" + s for s in pipeline.STRATEGIES},
                "results": [{"example_id": "images/3.jpg", "dataset_index": 3,
                    "question": "Question?", "correct_answer": "42", "prompt_strategy": strategy,
                    "system_prompt": "prompt-" + strategy, "model_answer": "Final answer: 42",
                    "image_path": "images/chart.png", "image_sha256": image_hash,
                    "generation_truncated": False} for strategy in sorted(pipeline.STRATEGIES)]}

    def execute(self, command):
        self.calls.append(command)
        if str(pipeline.JUDGE) in command:
            pipeline.save(self.args.run / "judge/summary.json", {"groups": {"all": {"answer_accuracy": 0.5}}})
            if self.judge_exit:
                raise subprocess.CalledProcessError(self.judge_exit, command)
            return
        model = next(name for name, value in pipeline.MODELS.items() if command[2].endswith(value[0]))
        path = pipeline.result_path(self.args, model)
        if "--prepare-only" in command:
            pipeline.save(path.parent / "cache_manifest.json", {"model_id": pipeline.MODELS[model][1],
                "dataset_revision": "dataset-pinned", "model_revision": model + "-pinned"})
        else:
            pipeline.save(path, self.generate_document(model))

    def workflow(self):
        with patch.object(pipeline, "preflight"), patch.object(pipeline, "execute", self.execute), patch.dict(
                pipeline.os.environ, {"OPENAI_MODEL_ID": "configured-judge"}):
            return pipeline.workflow(self.args)

    def test_complete_pipeline_reuses_runners_and_sequential_resume(self):
        self.assertEqual(self.workflow(), 0)
        self.assertEqual(len(self.calls), 5)
        self.assertTrue(all("--prepare-only" in command for command in self.calls[:2]))
        second_cache = self.calls[1]
        self.assertEqual(second_cache[second_cache.index("--dataset-revision") + 1], "dataset-pinned")
        self.assertTrue(all("--offline" in command for command in self.calls[2:4]))
        self.assertEqual(self.calls[-1][2], str(pipeline.JUDGE))
        summary = pipeline.read(self.args.run / "summary.json")
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(summary["generation"]["gemma"]["responses"], 4)
        self.assertIn("judge_statistics", summary)
        self.assertEqual(self.workflow(), 0)
        self.assertEqual(len(self.calls), 6)  # Only the resumable judge wrapper is revisited.

    def test_paused_generation_blocks_judging_and_resumes_checkpoint(self):
        self.pause_gemma = True
        self.assertEqual(self.workflow(), 3)
        self.assertFalse(any(str(pipeline.JUDGE) in c for c in self.calls))
        self.pause_gemma = False
        before = len(self.calls)
        self.assertEqual(self.workflow(), 0)
        self.assertIn("--resume", self.calls[before])
        self.assertEqual(pipeline.read(self.args.run / "pipeline_state.json")["status"], "complete")

    def test_prepare_only_then_full_run_reuses_pinned_cache(self):
        self.args.prepare_only = True
        self.assertEqual(self.workflow(), 0)
        self.assertEqual(len(self.calls), 2)
        self.args.prepare_only = False
        self.assertEqual(self.workflow(), 0)
        self.assertEqual(len(self.calls), 5)

    def test_generate_only_does_not_call_openai_wrapper(self):
        self.args.generate_only = True
        self.assertEqual(self.workflow(), 0)
        self.assertEqual(len(self.calls), 4)

    def test_changed_configuration_is_rejected_without_overwriting(self):
        self.args.prepare_only = True
        self.assertEqual(self.workflow(), 0)
        before = (self.args.run / "pipeline_config.json").read_bytes()
        self.args.seed += 1
        with self.assertRaisesRegex(ValueError, "settings"):
            self.workflow()
        self.assertEqual((self.args.run / "pipeline_config.json").read_bytes(), before)
        self.assertEqual(len(self.calls), 2)

    def test_unmatched_images_block_judging(self):
        self.different_qwen_chart = True
        with self.assertRaisesRegex(ValueError, "different charts"):
            self.workflow()
        self.assertFalse(any(str(pipeline.JUDGE) in c for c in self.calls))
        self.assertEqual(pipeline.read(self.args.run / "pipeline_state.json")["status"], "failed")

    def test_incomplete_judge_is_reported_without_hiding_failure(self):
        self.judge_exit = 2
        self.assertEqual(self.workflow(), 2)
        self.assertEqual(pipeline.read(self.args.run / "summary.json")["status"], "judge_incomplete")

    def test_judge_monitoring_timeout_resumes_without_regeneration(self):
        self.judge_exit = 3
        self.assertEqual(self.workflow(), 3)
        self.judge_exit = 0
        self.assertEqual(self.workflow(), 0)
        self.assertEqual(len(self.calls), 6)

    def test_dry_run_needs_no_dependencies_and_writes_nothing(self):
        self.args.dry_run = True
        with patch.object(pipeline, "preflight", side_effect=AssertionError("Must not run")), patch.object(
                pipeline, "execute", side_effect=AssertionError("Must not run")):
            self.assertEqual(pipeline.workflow(self.args), 0)
        self.assertFalse(self.args.run.exists())

    def test_generation_validation_rejects_bad_metadata_and_images(self):
        self.workflow()
        resolved = pipeline.read(self.args.run / "pipeline_config.json")["resolved"]
        path = pipeline.result_path(self.args, "gemma")
        document = pipeline.read(path)
        document["results"][0]["question"] = "different"
        changed = copy.deepcopy(document)
        changed["seed"] += 1
        pipeline.save(path, changed)
        with self.assertRaisesRegex(ValueError, "seed differs"):
            pipeline.validate_generation(self.args, "gemma", resolved)
        pipeline.save(path, document)
        (path.parent / "images/chart.png").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "corrupt"):
            pipeline.validate_generation(self.args, "gemma", resolved)

    def test_invalid_full_evaluation_is_rejected_before_download(self):
        self.assertEqual(pipeline.parse_args(["--n", "250"]).n, 250)
        for options in (["--judge-stage", "evaluation"], ["--judge-stage", "validation"]):
            with self.subTest(options=options), self.assertRaises(SystemExit), patch("sys.stderr"):
                pipeline.parse_args(options)

    def test_commands_parse_in_real_existing_runners(self):
        from eden import eden_charxiv_gemma, eden_charxiv_qwen
        from batch_api import run_openai_judge_pipeline as judge
        resolved = {"dataset_revision": "dataset-pinned",
                    "models": {name: {"model_revision": name + "-pinned"} for name in pipeline.MODELS}}
        for name, backend in (("gemma", eden_charxiv_gemma), ("qwen", eden_charxiv_qwen)):
            for prepare in (False, True):
                command = pipeline.generation_command(self.args, name, resolved, prepare=prepare)
                with patch("sys.argv", command[2:]):
                    parsed = backend.parse_args()
                self.assertEqual(parsed.n, 1)
                self.assertEqual(parsed.max_new_tokens, 4096)
                self.assertEqual(parsed.dataset_revision, "dataset-pinned")
                self.assertEqual(parsed.prepare_only, prepare)
        command = pipeline.judge_command(self.args, "configured-judge")
        parsed = judge.parse_args(command[3:])
        self.assertEqual(parsed.model, "configured-judge")
        self.assertEqual(parsed.chart_limit, 1)
        self.assertEqual(parsed.inputs, [pipeline.result_path(self.args, name) for name in self.args.models])


if __name__ == "__main__":
    unittest.main()
