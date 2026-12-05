"""Selection and input-safety tests for deterministic local consolidation."""
import copy
import tempfile
import unittest
from pathlib import Path

import consolidate_results as merge


def batch():
    original = {key: "fixed" for key in merge.INVARIANTS}
    original.update(model="Qwen/Qwen3.5-9B", sample_size=1, seed=42, max_new_tokens=1536)
    original["results"] = [{"example_id": "images/1.jpg", "dataset_index": 3,
        "prompt_strategy": strategy, "question": "Q?", "correct_answer": "42",
        "image_path": "images/test.png", "image_sha256": "hash", "system_prompt": "prompt",
        "model_answer": "Final answer: 42", "generation_truncated": False,
        "parse_method": "think_tags", "sample_number": 1}
        for strategy in merge.STRATEGIES]
    original["results"][0]["generation_truncated"] = True
    original["results"][3].update(draft_model_answer="Final answer: 42",
                                   draft_generation_truncated=True)
    rerun = copy.deepcopy(original)
    rerun.update(max_new_tokens=4096, status="paused")
    rerun["retry_run"] = {"source_sha256": "sourcehash", "target_max_new_tokens": 4096,
        "completed_indices": [0], "tasks": [{"index": 0}, {"index": 3}]}
    rerun["results"][0].update(generation_truncated=False, effective_max_new_tokens=4096,
                               model_answer="Final answer: 7", retry={"outcome": "repaired"})
    return original, rerun


class ConsolidationTests(unittest.TestCase):
    def run_merge(self, original, rerun, digest="sourcehash"):
        return merge.merge_batch(original, rerun, digest, "original/results.json", "rerun/results.json")

    def test_completed_attempt_wins_and_pending_keeps_original(self):
        original, rerun = batch()
        before = copy.deepcopy((original, rerun))
        rerun["results"][3]["model_answer"] = "pending value must not be used"
        result = self.run_merge(original, rerun)
        self.assertEqual(result[0][0]["model_answer"], "Final answer: 7")
        self.assertEqual(result[0][1], "rerun/results.json")
        self.assertEqual(result[0][0]["effective_max_new_tokens"], 4096)
        self.assertEqual(result[3][0]["model_answer"], original["results"][3]["model_answer"])
        self.assertTrue(result[3][0]["consolidation"]["retry_pending"])
        self.assertEqual(result[3][0]["effective_max_new_tokens"], 1536)
        self.assertEqual(original, before[0])
        self.assertNotIn("consolidation", rerun["results"][0])

    def test_failed_attempt_is_retained_and_not_cherry_picked(self):
        original, rerun = batch()
        rerun["results"][0].update(model_answer="", answer_missing=True,
                                    generation_truncated=True, retry={"outcome": "still_invalid"})
        result = self.run_merge(original, rerun)
        self.assertEqual(len(result), 4)
        self.assertEqual(result[0][0]["model_answer"], "")
        self.assertEqual(result[0][0]["consolidation"]["technical_status"], "needs_review")

    def test_source_hash_and_identity_mismatch_fail(self):
        original, rerun = batch()
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.run_merge(original, rerun, "otherhash")
        rerun["results"][0]["question"] = "Different question"
        with self.assertRaisesRegex(ValueError, "Changed identity"):
            self.run_merge(original, rerun)

    def test_duplicate_completed_and_unplanned_attempts_fail(self):
        for indices in ([0, 0], [1], [-1], [4]):
            original, rerun = batch()
            rerun["retry_run"]["completed_indices"] = indices
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                self.run_merge(original, rerun)

    def test_incomplete_original_and_missing_outcome_fail(self):
        original, rerun = batch()
        del rerun["results"][0]["retry"]
        with self.assertRaisesRegex(ValueError, "outcome"):
            self.run_merge(original, rerun)
        original, rerun = batch()
        original["results"].pop()
        rerun["results"].pop()
        rerun["retry_run"]["tasks"] = [{"index": 0}]
        with self.assertRaisesRegex(ValueError, "four strategies"):
            self.run_merge(original, rerun)

    def test_deterministic_serialization(self):
        original, rerun = batch()
        self.assertEqual(merge.encode(self.run_merge(original, rerun)),
                         merge.encode(self.run_merge(original, rerun)))
        self.assertEqual(merge.encode({"b": 1, "a": 2}), merge.encode({"a": 2, "b": 1}))

    def test_output_cannot_be_a_source_directory(self):
        root = Path("outputs").resolve()
        for output in (root, root / "eden_qwen3_5_9b", root / "eden_gemma4_e4b_rerun" / "nested"):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "separate"):
                merge.consolidate(root, output)

    def test_missing_rerun_image_uses_hash_verified_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original" / "results.json"
            image = original.parent / "images" / "test.png"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"image data")
            row = {"image_path": "images/test.png", "image_sha256": merge.sha(b"image data")}
            rerun = root / "rerun" / "results.json"
            self.assertEqual(merge.resolve_image(row, rerun, original, row), image.resolve())
            corrupt = rerun.parent / "images" / "test.png"
            corrupt.parent.mkdir(parents=True)
            corrupt.write_bytes(b"corrupt image")
            self.assertEqual(merge.resolve_image(row, rerun, original, row), image.resolve())
            image.write_bytes(b"also corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                merge.resolve_image(row, rerun, original, row)


if __name__ == "__main__":
    unittest.main()
