"""smf keepup: the advice a person reads. Pure functions only; nothing here trains, unpacks or touches the network."""
from datetime import date

from smf import keepup


def test_a_gate_block_wins_over_everything():
    state, text = keepup.advise("fuel_moisture", date(2026, 1, 1), date(2026, 12, 1), ["hrrr: newest day is 2026-10-01"], 30)
    assert state == "blocked" and "hrrr" in text


def test_never_trained_says_how_to_train():
    state, text = keepup.advise("ensemble_fire_danger", None, date(2026, 12, 1), [], 30)
    assert state == "never" and "smf run ensemble_fire_danger" in text


def test_data_far_ahead_of_the_last_training_says_retrain():
    state, text = keepup.advise("fuel_moisture", date(2026, 9, 23), date(2026, 12, 17), [], 30)
    assert state == "retrain" and "85 days newer" in text and "smf run fuel_moisture" in text


def test_a_recent_training_is_up_to_date():
    state, _ = keepup.advise("fuel_moisture", date(2026, 12, 18), date(2026, 12, 17), [], 30)
    assert state == "ok"
    state, _ = keepup.advise("fuel_moisture", date(2026, 12, 1), date(2026, 12, 20), [], 30)   # 19 days: under the 30-day line
    assert state == "ok"


def test_outlook_waits_for_records_then_runs_when_they_are_newer(tmp_path):
    state, text = keepup.advise_outlook(tmp_path / "missing", None)
    assert state == "waiting" and "verification" in text
    (tmp_path / "records").mkdir()
    (tmp_path / "records" / "a.csv").write_text("x\n1\n", encoding="utf-8")
    assert keepup.advise_outlook(tmp_path, None)[0] == "retrain"
    assert keepup.advise_outlook(tmp_path, 9e12)[0] == "ok"       # scorecard newer than every record


def test_archive_folder_prefers_the_argument_then_the_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(keepup, "ARCHIVE_DEST_FILE", tmp_path / "dest.txt")
    (tmp_path / "dest.txt").write_text('"D:\\remembered"\n', encoding="utf-8")
    monkeypatch.delenv("SMF_ARCHIVE_DEST", raising=False)
    assert str(keepup.archive_folder(None)) == "D:\\remembered"
    monkeypatch.setenv("SMF_ARCHIVE_DEST", "E:\\env")
    assert str(keepup.archive_folder(None)) == "E:\\env"
    assert str(keepup.archive_folder("F:\\arg")) == "F:\\arg"


def test_no_remembered_folder_is_not_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(keepup, "ARCHIVE_DEST_FILE", tmp_path / "none.txt")
    monkeypatch.delenv("SMF_ARCHIVE_DEST", raising=False)
    assert keepup.archive_folder(None) is None
    said = []
    assert keepup.unpack(None, False, said.append) is True and "skipped" in said[1]


def test_data_lines_flag_only_what_is_behind():
    scan = {"datasets": [
        {"key": "hrrr", "label": "HRRR", "kind": "daily", "status": "current", "headline": "Up to date - newest 2026-12-17"},
        {"key": "rtma", "label": "RTMA", "kind": "daily", "status": "stale", "headline": "20 days behind - newest 2026-11-28"},
        {"key": "legacy_zips", "label": "Old zips", "kind": "historical", "status": "historical", "headline": "Ends 2026-07-11"},
        {"key": "gefs", "label": "GEFS", "kind": "daily", "status": "not_started", "headline": "Not collected yet"},
        {"key": "bundles", "label": "Bundles", "kind": "daily", "status": "stale", "headline": "32 days behind"},
    ], "waiting": None}
    lines = keepup.data_lines(scan)
    assert len(lines) == 2
    assert lines[0].startswith("  ok ") and lines[1].startswith("  !! ")
