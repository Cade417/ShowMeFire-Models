"""The model ledger: one name and one status per model version, built from the registry, GitHub and live.json."""
import json
import subprocess
from types import SimpleNamespace

import pytest

from models import identity as ident
from pipeline import model_ledger as ml

SHA_A, SHA_B, SHA_C = "a" * 64, "b" * 64, "c" * 64


def entry(version, sha, trained="2026-12-18 10:00:00", mae=2.5, **extra):
    return {"version": version, "sha256": sha, "trained_at": trained, "performance": {"mae": mae}, "metadata": {"training_window": {"end": "2026-12-16T23:54:00"}}, **extra}


@pytest.fixture
def registry(monkeypatch):
    rows = []
    monkeypatch.setattr(ml, "_registry_entries", lambda: list(rows))
    return rows


def fake_gh(releases, live=None, fail=False):
    def run(args, timeout=90):
        if fail:
            return SimpleNamespace(returncode=1, stdout="", stderr="auth required")
        return SimpleNamespace(returncode=0, stdout=json.dumps(releases), stderr="")
    return run


def refresh(ledger, releases, live=None, fail=False):
    return ml.refresh_remote(ledger, repo="me/models", run=fake_gh(releases, fail=fail), live_record=lambda: live)


def test_registry_rows_get_a_checksum_name_even_for_old_entries_without_one(registry):
    registry += [("fuel_moisture", "beta", entry("0.0.1-beta.2", SHA_A, identity="fuel_moisture@2026.12.18-aaaaaaaa")),
                 ("fuel_moisture", "history", entry("0.0.1-beta.1", SHA_B, trained="2026-11-18 09:00:00"))]
    ledger = {"schema": ml.SCHEMA, "rows": []}
    assert ml.sync_registry(ledger) == 2
    names = {r["local_version"]: r["identity"] for r in ledger["rows"]}
    assert names["0.0.1-beta.2"] == "fuel_moisture@2026.12.18-aaaaaaaa"
    assert names["0.0.1-beta.1"] == "fuel_moisture@2026.11.18-bbbbbbbb"            # rebuilt from the checksum and the training date
    assert all(r["status"] == "local" for r in ledger["rows"])


def test_syncing_twice_changes_nothing(registry):
    registry.append(("fuel_moisture", "beta", entry("0.0.1-beta.1", SHA_A)))
    ledger = {"schema": ml.SCHEMA, "rows": []}
    ml.sync_registry(ledger)
    first = json.dumps(ledger, sort_keys=True)
    assert ml.sync_registry(ledger) == 0
    assert json.dumps(ledger, sort_keys=True) == first


def test_a_new_style_release_is_matched_to_its_local_row_by_checksum_and_becomes_published(registry):
    registry.append(("fuel_moisture", "beta", entry("0.0.1-beta.3", SHA_A)))
    ledger = {"schema": ml.SCHEMA, "rows": []}
    ml.sync_registry(ledger)
    ok, _ = refresh(ledger, [{"tagName": "fuel_moisture-2026.12.18-aaaaaaaa", "isPrerelease": True, "publishedAt": "2026-12-18T20:00:00Z"}])
    assert ok and len(ledger["rows"]) == 1
    assert ledger["rows"][0]["status"] == "published" and ledger["rows"][0]["published"]["prerelease"] is True


def test_the_release_github_does_not_mark_as_a_pre_release_is_live_and_the_old_live_one_retires(registry):
    ledger = {"schema": ml.SCHEMA, "rows": []}
    old = [{"tagName": "fuel_moisture-v0.0.1-beta.6", "isPrerelease": False, "publishedAt": "2026-08-16T00:00:00Z"}]
    refresh(ledger, old)
    assert [r["status"] for r in ledger["rows"]] == ["live"]
    new = old + [{"tagName": "fuel_moisture-2026.12.20-cccccccc", "isPrerelease": False, "publishedAt": "2026-12-20T00:00:00Z"},
                 {"tagName": "fuel_moisture-2026.12.18-aaaaaaaa", "isPrerelease": True, "publishedAt": "2026-12-18T00:00:00Z"}]
    refresh(ledger, new)
    status = {r["published"]["tag"]: r["status"] for r in ledger["rows"]}
    assert status == {"fuel_moisture-v0.0.1-beta.6": "retired", "fuel_moisture-2026.12.20-cccccccc": "live", "fuel_moisture-2026.12.18-aaaaaaaa": "published"}


def test_live_json_names_the_live_model_and_gives_an_old_counter_release_its_real_name():
    ledger = {"schema": ml.SCHEMA, "rows": []}
    releases = [{"tagName": "fuel_moisture-v0.0.1-beta.6", "isPrerelease": False, "publishedAt": "2026-08-16T00:00:00Z"}]
    live = {"families": {"fuel_moisture": {"identity": "fuel_moisture@2026.08.16-7dd24676", "source_release_tag": "fuel_moisture-v0.0.1-beta.6",
                                           "sha256": SHA_C, "server_version": "1.0.1"}}}
    refresh(ledger, releases, live=live)
    row = ledger["rows"][0]
    assert len(ledger["rows"]) == 1 and row["status"] == "live"
    assert row["identity"] == "fuel_moisture@2026.08.16-7dd24676" and "server version 1.0.1" in json.dumps(row["events"])


def test_rolling_back_makes_the_older_model_live_again():
    ledger = {"schema": ml.SCHEMA, "rows": []}
    a = [{"tagName": "fuel_moisture-2026.11.01-aaaaaaaa", "isPrerelease": False, "publishedAt": "2026-11-01T00:00:00Z"}]
    b = a + [{"tagName": "fuel_moisture-2026.12.01-bbbbbbbb", "isPrerelease": False, "publishedAt": "2026-12-01T00:00:00Z"}]
    refresh(ledger, a)
    refresh(ledger, b)
    live_record = {"families": {"fuel_moisture": {"identity": "fuel_moisture@2026.11.01-aaaaaaaa", "source_release_tag": "fuel_moisture-2026.11.01-aaaaaaaa"}}}
    refresh(ledger, b, live=live_record)
    status = {r["identity"]: r["status"] for r in ledger["rows"]}
    assert status == {"fuel_moisture@2026.11.01-aaaaaaaa": "live", "fuel_moisture@2026.12.01-bbbbbbbb": "retired"}


def test_a_failed_github_check_changes_nothing_and_says_why(monkeypatch):
    monkeypatch.delenv("SMF_GITHUB_REPO", raising=False)
    ledger = {"schema": ml.SCHEMA, "rows": [ml.new_row("fuel_moisture", "fuel_moisture@2026.12.18-aaaaaaaa")]}
    before = json.dumps(ledger, sort_keys=True)
    ok, message = refresh(ledger, [], fail=True)
    assert not ok and "gh could not list releases" in message
    assert json.dumps(ledger, sort_keys=True) == before
    ok, message = ml.refresh_remote(ledger, repo="", run=fake_gh([]))
    assert not ok and "SMF_GITHUB_REPO" in message


def test_a_head_to_head_report_is_pinned_to_the_version_it_names_by_checksum(registry, tmp_path):
    registry += [("fuel_moisture", "beta", entry("0.0.1-beta.4", SHA_A)), ("fuel_moisture", "history", entry("0.0.1-beta.3", SHA_B))]
    ledger = {"schema": ml.SCHEMA, "rows": []}
    ml.sync_registry(ledger)
    report = tmp_path / "h2h.json"
    report.write_text(json.dumps({"overall_pass": False, "failed_gates": ["enough_different_days"], "candidate": {"sha256": SHA_A},
                                  "plain_summary": "x", "generated_at": "2026-12-19T05:00:00Z"}))
    ml.attach_scorecards(ledger, reports=[("fuel_moisture", report)])
    by_version = {r["local_version"]: r["scorecard"] for r in ledger["rows"]}
    assert by_version["0.0.1-beta.4"]["verdict"] == "FAIL" and by_version["0.0.1-beta.3"] is None


def test_smf_release_records_the_publish(registry, tmp_path, monkeypatch):
    monkeypatch.setattr(ml, "ledger_path", lambda: tmp_path / "ledger.json")
    registry.append(("fuel_moisture", "beta", entry("0.0.1-beta.4", SHA_A)))
    ml.note_published("fuel_moisture", "fuel_moisture@2026.12.18-aaaaaaaa", "fuel_moisture-2026.12.18-aaaaaaaa")
    saved = ml.load()
    assert len(saved["rows"]) == 1 and saved["rows"][0]["status"] == "published"
    assert [e["event"] for e in saved["rows"][0]["events"]] == ["trained", "published"]


def test_the_table_lists_live_first_and_hides_retired_unless_asked():
    ledger = {"schema": ml.SCHEMA, "rows": []}
    for identity, status in (("fuel_moisture@2026.10.01-11111111", "retired"), ("fuel_moisture@2026.12.01-22222222", "local"),
                             ("fuel_moisture@2026.11.01-33333333", "live")):
        row = ml.new_row("fuel_moisture", identity)
        row["status"], row["trained_at"] = status, identity.split("@")[1][:10].replace(".", "-")
        ledger["rows"].append(row)
    text = "\n".join(ml.format_table(ledger))
    assert text.index("LIVE") < text.index("LOCAL") and "RETIRED" not in text and "1 older version" in text
    assert "RETIRED" in "\n".join(ml.format_table(ledger, show_all=True))
    assert "No versions" in ml.format_table(ledger, only="nothing")[0]


def test_it_warns_when_the_api_copy_hashes_bundles_differently(tmp_path):
    (tmp_path / "models").mkdir()
    assert ml.identity_agreement(tmp_path) is None                                    # no api checkout: nothing to compare
    (tmp_path / "models" / "identity.py").write_text("import hashlib\ndef bundle_sha256(d):\n    return hashlib.sha256(b'different').hexdigest()\n")
    assert "differently" in ml.identity_agreement(tmp_path)
    mine = (ml.Path(ident.__file__)).read_text(encoding="utf-8")
    (tmp_path / "models" / "identity.py").write_text(mine, encoding="utf-8")
    assert ml.identity_agreement(tmp_path) is None                                    # a byte-identical copy agrees
