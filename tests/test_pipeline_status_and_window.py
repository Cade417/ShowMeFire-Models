import json
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from pipeline import status
from pipeline.registry import DATA_SOURCES_BY_KEY


def _start_arg(command):
    return command[command.index("--start") + 1] if "--start" in command else None


class RtmaWindowTests(unittest.TestCase):
    def test_days_back_becomes_a_start_bound(self):
        command = DATA_SOURCES_BY_KEY["rtma"].build_command(days_back=21)
        expected = (datetime.now(timezone.utc) - timedelta(days=21)).date()
        self.assertIn(_start_arg(command), {expected.isoformat(), (expected - timedelta(days=1)).isoformat()})
        self.assertNotIn("--days-back", command)

    def test_explicit_start_wins(self):
        command = DATA_SOURCES_BY_KEY["rtma"].build_command(days_back=21, start="2026-01-05")
        self.assertEqual(command.count("--start"), 1)
        self.assertEqual(_start_arg(command), "2026-01-05")

    def test_default_window_is_bounded(self):
        self.assertEqual(DATA_SOURCES_BY_KEY["rtma"].default_days_back, 21)

    def test_other_sources_are_unaffected(self):
        self.assertIsNone(_start_arg(DATA_SOURCES_BY_KEY["hrrr"].build_command(days_back=21)))
        self.assertIn("--days-back", DATA_SOURCES_BY_KEY["hrrr"].build_command(days_back=21))

    def test_fv3hires_is_not_a_data_source(self):
        self.assertNotIn("fv3hires", DATA_SOURCES_BY_KEY)


class ManifestCacheTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        status._JSON_CACHE.clear()
        self.path = Path(self.dir.name) / "manifest.json"

    def test_unchanged_file_is_parsed_once(self):
        self.path.write_text(json.dumps({"a": 1}))
        with patch.object(status.json, "loads", wraps=json.loads) as loads:
            self.assertEqual(status._load_json(self.path), {"a": 1})
            self.assertEqual(status._load_json(self.path), {"a": 1})
            self.assertEqual(loads.call_count, 1)

    def test_changed_file_is_reread(self):
        self.path.write_text(json.dumps({"a": 1}))
        status._load_json(self.path)
        time.sleep(0.02)
        self.path.write_text(json.dumps({"a": 2, "padding": "x" * 10}))
        self.assertEqual(status._load_json(self.path)["a"], 2)

    def test_missing_and_corrupt_files_return_none(self):
        self.assertIsNone(status._load_json(self.path))
        self.path.write_text("{not json")
        self.assertIsNone(status._load_json(self.path))
        self.assertNotIn(self.path, status._JSON_CACHE)


if __name__ == "__main__":
    unittest.main()
