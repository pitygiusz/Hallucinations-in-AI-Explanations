"""Offline Responses repair integration tests; no API calls."""
import copy
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import judge_common as shared
import openai_batch_judge as batch
import openai_responses_retry as retry
import test_openai_batch_judge as fixtures
from test_openai_batch_judge import answer, ground


class ResponsesRetryTests(unittest.TestCase):
    setUp = fixtures.JudgeTests.setUp
    prepare = fixtures.JudgeTests.prepare

    def setup_collected(self):
        manifest = self.prepare()
        for i, chunk in enumerate(manifest["chunks"]):
            chunk.update(batch_id=f"batch_{i}", status="completed")
        shared.save(self.run_dir / "manifest.json", manifest)
        tasks = manifest["tasks"]
        outcomes = [{"custom_id": t["custom_id"], "status": "valid", "judgment":
                     answer() if t["kind"] == "answer" else ground()}
                    for t in tasks]
        outcomes[0] = {"custom_id": tasks[0]["custom_id"], "status": "invalid", "error": "old error"}
        shared.jsonl(self.run_dir / "judgments.jsonl", outcomes)
        shared.jsonl(self.run_dir / "usage.jsonl", [])
        return manifest, tasks[0], outcomes

    def response(self, task):
        import json
        return {"id": "resp_test", "status": "completed", "model": "judge-test",
                "usage": {"input_tokens": 12, "output_tokens": 8, "total_tokens": 20},
                "output": [{"type": "message", "content": [{"type": "output_text", "text":
                    json.dumps(answer() if task["kind"] == "answer" else ground())}]}]}

    def test_exact_body_checkpoint_resume_and_collect(self):
        manifest, task, before = self.setup_collected()
        api = Mock()
        api.responses.create.return_value.model_dump.return_value = self.response(task)
        counts = retry.repair(self.run_dir, api=api)
        self.assertEqual(counts, {"valid": len(before)})
        original = next(r for c in manifest["chunks"] for r in shared.lines(self.run_dir / c["path"])
                        if r["custom_id"] == task["custom_id"])
        self.assertEqual(api.responses.create.call_args.kwargs, original["body"])
        after = shared.lines(self.run_dir / "judgments.jsonl")
        self.assertEqual(after[1:], before[1:])
        retry.repair(self.run_dir, api=api)
        self.assertEqual(api.responses.create.call_count, 1)
        # A later Batch collection must replay direct repairs and count usage once.
        fake_batches = SimpleNamespace(retrieve=lambda ident: SimpleNamespace(
            id=ident, status="completed", output_file_id=None, error_file_id=None,
            model_dump=lambda **kw: {}))
        with patch.object(batch, "client", return_value=SimpleNamespace(batches=fake_batches)):
            batch.collect(SimpleNamespace(run=self.run_dir))
            batch.collect(SimpleNamespace(run=self.run_dir))
        saved = {r["custom_id"]: r for r in shared.lines(self.run_dir / "judgments.jsonl")}
        self.assertEqual(saved[task["custom_id"]]["status"], "valid")
        self.assertEqual(len(shared.lines(self.run_dir / "usage.jsonl")), 1)

    def test_dry_run_and_uncertain_call(self):
        self.setup_collected()
        before = (self.run_dir / "judgments.jsonl").read_bytes()
        api = Mock()
        retry.repair(self.run_dir, dry_run=True, api=api)
        api.responses.create.assert_not_called()
        self.assertFalse((self.run_dir / "responses_retry").exists())
        self.assertEqual(before, (self.run_dir / "judgments.jsonl").read_bytes())
        api.responses.create.side_effect = TimeoutError("unknown completion")
        with self.assertRaises(TimeoutError):
            retry.repair(self.run_dir, api=api)
        with self.assertRaisesRegex(RuntimeError, "Uncertain previous"):
            retry.repair(self.run_dir, api=api)
        self.assertEqual(api.responses.create.call_count, 1)

    def test_invalid_response_records_usage_and_can_be_retried(self):
        _, task, _ = self.setup_collected()
        api = Mock()
        bad = copy.deepcopy(self.response(task))
        bad["status"] = "incomplete"
        api.responses.create.return_value.model_dump.return_value = bad
        self.assertEqual(retry.repair(self.run_dir, api=api)["invalid"], 1)
        api.responses.create.return_value.model_dump.return_value = self.response(task)
        self.assertNotIn("invalid", retry.repair(self.run_dir, api=api))
        self.assertEqual(len(shared.lines(self.run_dir / "usage.jsonl")), 2)


if __name__ == "__main__":
    import unittest
    unittest.main()
