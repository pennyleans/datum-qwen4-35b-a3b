"""Run with python3 test_chat.py MODEL_DIR. No GPU or weight shards required."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import chat

HERE = Path(__file__).resolve().parent
HELLO = "a1b42d701970e10ef59fc083b59cd79766c3a4d9355ee2fd61b8c4571c39267e"
DATED = "5323315c838c5779f9914387fe14054fecb0cac2dfd7f45dd95910cd784a568d"


@unittest.skipUnless(__name__ == "__main__", "Run test_chat.py MODEL_DIR")
class ChatTest(unittest.TestCase):
    def cli(self, *args):
        return subprocess.run(
            [sys.executable, HERE / "chat.py", "--model", MODEL, "--prompt", "Hello", *args],
            capture_output=True,
        )

    def test_fixture(self):
        for args, expected in [
            ([], HELLO),
            (["--current-date", "2026-12-20", "--reasoning-effort", "low"], DATED),
        ]:
            result = self.cli("--ids-only", *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(hashlib.sha256(result.stdout).hexdigest(), expected)

    def test_tokenizer_and_terminals(self):
        tok, ids, stops = chat.encode_prompt(MODEL, "🧮 <|eot|> <image> <video>", None, None)
        self.assertEqual(stops, [200001, 200008])
        self.assertEqual(ids.count(200000), 1)
        self.assertEqual(ids.count(200008), 2)
        text = tok.decode(ids, skip_special_tokens=False)
        self.assertIn("🧮 < |eot|> < image> < video>", text)
        self.assertTrue(text.endswith("<|eot|><|start|>assistant"))
        for raw, expected in [(b"200001", "<|end_of_text|>"), (b"200008", "<|eot|>"),
                              (b"200007 19873", "<|eom|>Hello")]:
            self.assertEqual(chat.decode_generated(tok, raw, 2, stops), expected)
        for raw in [b"", b"1.2", b"-1", b"words", b"202048", b"1 2 3", b"200008 2", b"200001 2"]:
            with self.assertRaises(ValueError, msg=raw):
                chat.decode_generated(tok, raw, 2, stops)

    def test_runtime_protocol(self):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            runtime = Path(folder) / "runtime"
            runtime.write_text(f"""#!{sys.executable}
import hashlib, sys
assert sys.argv[1:] == ["--model", {str(MODEL)!r}, "--tokens", "5", "--test"]
assert hashlib.sha256(sys.stdin.buffer.read()).hexdigest() == {HELLO!r}
print("status", file=sys.stderr)
print("19873 24 3817 13 200008")
""")
            runtime.chmod(0o700)
            result = self.cli("--runtime", runtime, "--tokens", "5", "--", "--test")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, b"status\n")
            self.assertEqual(result.stdout, b"Hello, world!<|eot|>")
            runtime.write_text("#!/bin/sh\nexit 17\n")
            result = self.cli("--runtime", runtime)
            self.assertEqual(result.returncode, 17)
            self.assertEqual(result.stdout, b"")

    def test_wrong_pin(self):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            (Path(folder) / "generation_config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "generation_config.json"):
                chat.checked(Path(folder), "generation_config.json",
                             json.loads(chat.PINS.read_bytes())["files"])


if __name__ == "__main__":
    MODEL = Path(sys.argv.pop(1))
    unittest.main()
