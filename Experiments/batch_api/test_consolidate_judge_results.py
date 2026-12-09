"""Offline checks for pooling, provenance, source preservation and refresh."""
import copy
import unittest

import judge_common as shared
import openai_batch_judge as batch
import test_openai_batch_judge as fixtures
from consolidate_judge_results import consolidate


class ConsolidateTests(unittest.TestCase):
    setUp = fixtures.JudgeTests.setUp
    prepare = fixtures.JudgeTests.prepare

    def make_runs(self):
        runs = []
        for index in range(2):
            data = shared.read(self.source)
            for record in data["results"]:
                record["question"] += f" run{index}"
                record["example_id"] += f"-run{index}"
            shared.save(self.source, data)
            self.run_dir = self.root / f"run{index}"
            self.args.run = self.run_dir
            manifest = self.prepare()
            shared.jsonl(self.run_dir / "judgments.jsonl", [
                {"custom_id": t["custom_id"], "status": "valid", "judgment":
                    fixtures.answer() if t["kind"] == "answer" else fixtures.ground()}
                for t in manifest["tasks"]])
            shared.jsonl(self.run_dir / "usage.jsonl", [
                {"custom_id": manifest["tasks"][0]["custom_id"], "usage": {
                    "input_tokens": 10, "output_tokens": 5, "total_tokens": 15}}])
            runs.append(self.run_dir)
        return runs

    def test_pool_noop_readonly_refresh_and_source_preservation(self):
        runs = self.make_runs()
        hashes = {p: shared.digest(p.read_bytes()) for run in runs for p in run.rglob("*") if p.is_file()}
        target = self.root / "pooled"
        result = consolidate(runs, target, bootstrap=100)
        self.assertEqual(result["response_coverage_by_group"]["all"]["responses"], 8)
        self.assertEqual(result["judgment_coverage"], {"valid": 16})
        self.assertEqual(result["usage_including_retries_and_repeats"]["total_tokens"], 30)
        shared.load_manifest(target)
        with self.assertRaisesRegex(ValueError, "read-only"):
            batch.load_manifest(target)
        self.assertTrue(all(shared.digest(p.read_bytes()) == h for p, h in hashes.items()))
        before = (target / "summary.json").read_bytes()
        consolidate(runs, target, bootstrap=100)
        self.assertEqual(before, (target / "summary.json").read_bytes())
        rows = shared.lines(runs[0] / "judgments.jsonl")
        rows[0] = {"custom_id": rows[0]["custom_id"], "status": "missing"}
        shared.jsonl(runs[0] / "judgments.jsonl", rows)
        with self.assertRaises(FileExistsError): consolidate(runs, target, bootstrap=100)
        refreshed = consolidate(runs, target, bootstrap=100, refresh=True)
        self.assertEqual(refreshed["judgment_coverage"], {"valid": 15, "missing": 1})

    def test_reject_overlap_and_incompatible_settings(self):
        runs = self.make_runs()
        duplicate = self.root / "duplicate"
        import shutil
        shutil.copytree(runs[0], duplicate)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            consolidate([runs[0], duplicate], self.root / "bad", bootstrap=100)
        manifest = copy.deepcopy(shared.load_manifest(runs[1]))
        manifest["effort"] = "high"
        manifest["protocol_sha256"] = shared.protocol_hash(manifest)
        shared.save(runs[1] / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            consolidate(runs, self.root / "bad", bootstrap=100)
        self.assertFalse((self.root / "bad").exists())


if __name__ == "__main__":
    unittest.main()
