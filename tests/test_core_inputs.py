"""One rule for picking an input file out of a folder (core/inputs.py)."""
import tempfile
import unittest
from pathlib import Path

from core import inputs


class FireLabelsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def touch(self, *names):
        for name in names:
            (self.dir / name).write_text("x")

    def test_the_dated_export_is_picked_not_the_alphabetically_last_csv(self):
        # The real folder: user_reports.csv sorts last, and used to be read as "the newest fire labels".
        self.touch("detections.csv", "feedback.csv", "fire_labels_20260808.csv", "incidents.csv", "user_reports.csv")
        self.assertEqual(inputs.newest_fire_labels_csv(self.dir).name, "fire_labels_20260808.csv")

    def test_the_newest_date_wins_and_a_plain_name_is_the_fallback(self):
        self.touch("fire_labels_20260808.csv", "fire_labels_20261101.csv", "fire_labels.csv")
        self.assertEqual(inputs.newest_fire_labels_csv(self.dir).name, "fire_labels_20261101.csv")
        (self.dir / "fire_labels_20260808.csv").unlink()
        (self.dir / "fire_labels_20261101.csv").unlink()
        self.assertEqual(inputs.newest_fire_labels_csv(self.dir).name, "fire_labels.csv")

    def test_nothing_suitable_is_none(self):
        self.touch("user_reports.csv")
        self.assertIsNone(inputs.newest_fire_labels_csv(self.dir))
        self.assertIsNone(inputs.newest_fire_labels_csv(self.dir / "missing"))


class StaticBundleTests(unittest.TestCase):
    def test_newest_by_version_number_not_by_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("fire_behavior_static_2026.2.nc", "fire_behavior_static_2026.10.nc", "fire_behavior_static_2026.4.nc",
                         "fire_behavior_static_2026.4.json", "ground_cover_static_2026.9.nc"):
                (folder / name).write_text("x")
            self.assertEqual(inputs.newest_static_bundle(folder).name, "fire_behavior_static_2026.10.nc")
            self.assertEqual(inputs.newest_static_bundle(folder, "ground_cover_static").name, "ground_cover_static_2026.9.nc")
            self.assertIsNone(inputs.newest_static_bundle(folder / "missing"))


if __name__ == "__main__":
    unittest.main()
