"""Offline tests for local configuration and model selection."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import judge_common as shared


class ConfigTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / ".env").write_text(
            "OPENAI_API_KEY='literal-${NOT_EXPANDED}'\n"
            "OPENAI_MODEL_ID=openai-from-file\n")
        self.root_patch = patch.object(shared, "ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)

    def test_env_file_is_loaded_literally_without_replacing_shell_values(self):
        with patch.dict(os.environ, {"OPENAI_MODEL_ID": "shell-model"}, clear=True):
            shared.load_environment()
            self.assertEqual(os.environ["OPENAI_API_KEY"], "literal-${NOT_EXPANDED}")
            self.assertEqual(os.environ["OPENAI_MODEL_ID"], "shell-model")

    def test_openai_model_defaults_from_file(self):
        with patch.dict(os.environ, {}, clear=True), patch("sys.argv", [
                "judge", "prepare", "results.json", "--run", "run"]):
            self.assertEqual(shared.parse_args("openai").model, "openai-from-file")

    def test_cli_model_overrides_shell_and_file(self):
        with patch.dict(os.environ, {"OPENAI_MODEL_ID": "shell-model"}, clear=True):
            with patch("sys.argv", ["judge", "prepare", "results.json", "--run", "run"]):
                self.assertEqual(shared.parse_args("openai").model, "shell-model")
            with patch("sys.argv", ["judge", "prepare", "results.json", "--run", "run", "--model", "cli-model"]):
                self.assertEqual(shared.parse_args("openai").model, "cli-model")

    def test_empty_model_uses_openai_default(self):
        (self.root / ".env").write_text("OPENAI_MODEL_ID=\n")
        with patch.dict(os.environ, {}, clear=True), patch("sys.argv", [
                "judge", "prepare", "results.json", "--run", "run"]):
            self.assertEqual(shared.parse_args("openai").model, "gpt-6.2-sol")

    def test_other_judge_providers_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Only the OpenAI"):
            shared.parse_args("unsupported")


if __name__ == "__main__":
    unittest.main()
