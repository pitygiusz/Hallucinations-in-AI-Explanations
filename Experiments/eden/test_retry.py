"""Repair selection, verification dependencies, and per-call checkpoint tests."""
import copy
import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import eden_charxiv_gemma as gemma
import eden_charxiv_qwen as qwen
import eden_retry_common as retry


def response(answer="Final answer: 42", truncated=False):
    return {"model_answer": answer, "model_reasoning": "thinking",
            "raw_model_output": "thinking</think>" + answer,
            "generation_truncated": truncated, "answer_missing": not bool(answer),
            "parse_method": "think_tags", "generated_tokens": 100,
            "generation_seconds": 1.0}


def record(strategy="direct"):
    result = {"example_id": "images/1.jpg", "prompt_strategy": strategy,
              "question": "Q?", "system_prompt": "original final prompt",
              "request_count": 1, **response()}
    if strategy == "verification":
        result.update({"draft_" + k: v for k, v in response().items()})
        result["draft_system_prompt"] = "original draft prompt"
    return result


class RetryTests(unittest.TestCase):
    def test_gpu_placement_without_device_map_for_both_backends(self):
        for backend in (gemma, qwen):
            with self.subTest(model=backend.MODEL_ID):
                model = types.SimpleNamespace(device="cuda:0",
                    parameters=lambda: iter([types.SimpleNamespace(device="cuda:0")]))
                self.assertEqual(retry.check_gpu_placement(model), {"cuda:0"})

    def test_gpu_placement_maps_and_cpu_or_disk_offload(self):
        def model(devices, device_map=None):
            return types.SimpleNamespace(hf_device_map=device_map,
                parameters=lambda: iter(types.SimpleNamespace(device=d) for d in devices))
        self.assertEqual(retry.check_gpu_placement(model(["cuda:0", "cuda:1"], {"a": 0, "b": 1})),
                         {"0", "1", "cuda:0", "cuda:1"})
        for devices, device_map in [(["cpu"], None), (["meta"], None),
                                   (["cuda:0"], {"layer": "disk"}),
                                   (["cuda:0", "cpu"], {"layer": 0})]:
            with self.subTest(devices=devices, device_map=device_map):
                with self.assertRaisesRegex(RuntimeError, "non-CUDA"):
                    retry.check_gpu_placement(model(devices, device_map))

    def test_selection_uses_failures_not_answer_correctness(self):
        good = record()
        bad = record()
        bad["generation_truncated"] = True
        missing = record()
        missing["model_answer"] = ""
        fallback = record()
        fallback["parse_method"] = "raw_fallback"
        tasks = retry.plan({"results": [good, bad, missing, fallback]}, qwen)
        self.assertEqual([t["index"] for t in tasks], [1, 2, 3])

    def test_gemma_old_draft_missing_end_token_is_retried(self):
        row = record("verification")
        del row["draft_generation_truncated"]
        row["draft_raw_model_output"] = "Final answer: 42<turn|>"
        self.assertFalse(retry.draft_problems(row, gemma))
        row["draft_raw_model_output"] = "Final answer: 42"
        self.assertIn("draft_has_no_end_token", retry.draft_problems(row, gemma))

    def test_bad_draft_selects_otherwise_good_final(self):
        row = record("verification")
        row["draft_generation_truncated"] = True
        task, = retry.plan({"results": [row]}, qwen)
        self.assertTrue(task["redo_draft"])
        self.assertFalse(task["reasons"])

    def run_repair(self, row, responses, stop=lambda: False, state=None):
        task = retry.plan({"results": [row]}, qwen)[0]
        calls, checkpoints = [], []
        state = state if state is not None else {"drafts": {}}

        def generate(*args, **kwargs):
            calls.append((args, kwargs))
            return responses[len(calls) - 1]

        fixed = retry.repair_record(row, task, state, qwen, generate, Path("chart.png"),
                                   4096, lambda: checkpoints.append(copy.deepcopy(state)), stop)
        return fixed, calls, checkpoints, state

    def test_reuses_good_draft_and_original_prompts(self):
        row = record("verification")
        row["generation_truncated"] = True
        fixed, calls, _, _ = self.run_repair(row, [response()])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0][2:], ("original final prompt", 4096))
        self.assertEqual(calls[0][1], {"draft": "Final answer: 42"})
        self.assertEqual(fixed["retry"]["outcome"], "repaired")

    def test_bad_draft_is_checkpointed_before_final_and_replaced(self):
        row = record("verification")
        row["draft_generation_truncated"] = True
        fixed, calls, checkpoints, _ = self.run_repair(row, [response("Final answer: 7"), response()])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0][2], "original draft prompt")
        self.assertEqual(calls[1][1], {"draft": "Final answer: 7"})
        self.assertEqual(checkpoints[0]["drafts"]["0"]["model_answer"], "Final answer: 7")
        self.assertEqual(fixed["effective_draft_max_new_tokens"], 4096)
        self.assertTrue(row["draft_generation_truncated"])  # Input remains untouched.

    def test_stop_after_draft_and_resume_does_not_repeat_draft(self):
        row = record("verification")
        row["draft_generation_truncated"] = True
        fixed, calls, _, state = self.run_repair(row, [response()], lambda: True)
        self.assertIsNone(fixed)
        self.assertEqual(len(calls), 1)
        fixed, calls, _, _ = self.run_repair(row, [response()], state=state)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0][2], "original final prompt")
        self.assertEqual(fixed["retry"]["outcome"], "repaired")

    def test_still_failed_draft_never_passes_empty_draft_to_verification(self):
        row = record("verification")
        row["draft_generation_truncated"] = True
        fixed, calls, _, _ = self.run_repair(row, [response("", True)])
        self.assertEqual(len(calls), 1)
        self.assertEqual(fixed["retry"]["outcome"], "draft_failed")
        self.assertTrue(fixed["answer_missing"])
        self.assertEqual(fixed["model_answer"], "")

    def test_new_checkpoint_preserves_original_and_all_records(self):
        original = {"results": [record()], "generation": {"do_sample": False},
                    "max_new_tokens": 1536, "status": "complete", "completed_at_utc": "old"}
        saved = retry.new_checkpoint(original, Path("batch/results.json"), "hash", [], 4096, qwen)
        self.assertEqual(original["max_new_tokens"], 1536)
        self.assertEqual(saved["max_new_tokens"], 4096)
        self.assertEqual(saved["results"][0]["effective_max_new_tokens"], 1536)
        self.assertEqual(saved["results"][0]["model_answer"], original["results"][0]["model_answer"])

    def test_end_to_end_merge_resume_and_source_change_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "batch" / "results.json"
            source.parent.mkdir()
            image = source.parent / "images" / "chart.png"
            image.parent.mkdir()
            image.write_bytes(b"test image bytes")
            rows = [record(s) for s in ("direct", "structured", "chain_of_thought", "verification")]
            for row in rows:
                row.update(image_path="images/chart.png", image_sha256=hashlib.sha256(image.read_bytes()).hexdigest())
            rows[0]["generation_truncated"] = True
            rows[3]["draft_generation_truncated"] = True
            original = {"model": qwen.MODEL_ID, "model_revision": "pinned", "dataset": qwen.DATASET_ID,
                        "dataset_revision": "dataset-pinned", "split": qwen.SPLIT, "dtype": "torch.bfloat16",
                        "attn_implementation": "sdpa", "sample_size": 1, "results": rows,
                        "strategy_prompts": {r["prompt_strategy"]: r["system_prompt"] for r in rows},
                        "verification_draft_prompt": "original draft prompt",
                        "max_new_tokens": 1536, "generation": {"do_sample": False}, "status": "complete"}
            source.write_text(json.dumps(original))
            source_bytes = source.read_bytes()
            # Single-GPU loaders need not expose hf_device_map.
            model = types.SimpleNamespace(eval=lambda: None, device="cuda:0",
                parameters=lambda: iter([types.SimpleNamespace(device="cuda:0")]))
            torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True,
                get_device_name=lambda _: "test GPU"), bfloat16="bf16", __version__="test")
            transformers = types.SimpleNamespace(AutoProcessor=Mock(), AutoModelForMultimodalLM=Mock(),
                                                  __version__="test")
            transformers.AutoModelForMultimodalLM.from_pretrained.return_value = model
            output_root = root / "retries"
            argv = ["retry", "--sources", str(source), "--output-root", str(output_root), "--resume"]
            generate = Mock(side_effect=lambda *a, **kw: response())
            with patch.object(sys, "argv", argv), patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), patch.object(qwen, "generate_response", generate):
                retry.main(qwen)
                self.assertEqual(generate.call_count, 3)
                retry.main(qwen)
                self.assertEqual(generate.call_count, 3)  # Finished attempts are never repeated.
            merged = json.loads((output_root / "batch" / "results.json").read_text())
            self.assertEqual(merged["status"], "complete")
            self.assertEqual(len(merged["results"]), 4)
            self.assertEqual(merged["results"][1]["model_answer"], rows[1]["model_answer"])
            self.assertEqual(merged["results"][1]["effective_max_new_tokens"], 1536)
            self.assertEqual(source.read_bytes(), source_bytes)
            self.assertEqual((output_root / "batch" / "images" / "chart.png").read_bytes(), image.read_bytes())
            source.write_bytes(source_bytes + b"\n")
            with patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, "source_sha256"):
                retry.main(qwen)


if __name__ == "__main__":
    unittest.main()
