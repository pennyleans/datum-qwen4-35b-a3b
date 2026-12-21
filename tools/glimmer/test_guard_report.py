"""Exercise the reporting command separately from the worker and Windows."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

G = 1 << 30
COMMAND = Path(__file__).resolve().with_name("guard_report.py")


class TestReport(unittest.TestCase):
    def test_mixed(self):
        with tempfile.TemporaryDirectory() as folder:
            files = {
                "exact": f"0 {6*G}\nexit 0 min available GiB 6\n",
                "stopped": f"0 {7*G}\n2 {6*G-1}\n1 {8*G}\n",
                "failed": "0 0\nexit -15 min available GiB 0\n",
                "wrong": "1 0\nexit 0 min available GiB 2\n",
                "missing": None,
                "nan": "nan 1\n",
                "extra": "1 0\nexit 0 min available GiB 0\n2 0\n",
            }
            for name, value in files.items():
                if value is not None:
                    (Path(folder)/name).write_text(value)
            for inputs, code in ((list(files)[:3], 0), (list(files), 1), ([], 2)):
                p = subprocess.run([sys.executable, "-IB", str(COMMAND), *inputs],
                                   cwd=folder, capture_output=True, timeout=5)
                self.assertEqual(p.returncode, code, p.stderr)
                rows = json.loads(p.stdout)
                self.assertEqual([r["file"] for r in rows], inputs)
                if rows:
                    self.assertEqual([r["status"] for r in rows[:3]], ["ok", "partial", "failed"])
                    self.assertFalse(rows[0]["below_reserve"])
                    self.assertEqual(rows[1]["peak_delta_gib"], 1)
                    self.assertTrue(rows[1]["below_reserve"])
                    self.assertIsNone(rows[1]["exit_code"])
                    self.assertEqual(rows[2]["exit_code"], -15)
                    for row in rows[3:]:
                        self.assertEqual(row, {"file": row["file"], "status": "invalid"})
            for name, value in files.items():
                if value is not None:
                    self.assertEqual((Path(folder)/name).read_text(), value)


if __name__ == "__main__":
    unittest.main()
