"""The workstation constructs remote commands from its own registry."""
from unittest.mock import Mock

import pytest

from smf.runner import redact, start_assignment


def test_assignment_uses_the_registered_stage_and_no_server_command():
    manager = Mock()
    manager.get.return_value = None
    job_id = "ab" * 12
    assignment = {"id": job_id, "model": "fire_escape", "stage": "evaluate", "command": ["ignored"]}
    start_assignment(manager, assignment, {"fire_escape"})
    command = manager.start.call_args.args[1]
    assert command[-2:] == ["--stage", "evaluate"]
    assert "ignored" not in command
    assert manager.start.call_args.kwargs["job_id"] == job_id

    start_assignment(manager, {**assignment, "stage": "from:evaluate"}, {"fire_escape"})
    assert manager.start.call_args.args[1][-2:] == ["--from-stage", "evaluate"]

    manager.reset_mock()
    with pytest.raises(ValueError, match="disabled"):
        start_assignment(manager, assignment, set())
    with pytest.raises(ValueError, match="Stage"):
        start_assignment(manager, {**assignment, "stage": "--arbitrary"}, {"fire_escape"})
    manager.start.assert_not_called()


def test_runner_redacts_environment_credentials(monkeypatch):
    monkeypatch.setenv("SMF_RUNNER_TOKEN", "test-runner-token")
    log = redact("credential test-runner-token and password=plaintext")
    assert "test-runner-token" not in log
    assert "plaintext" not in log


def test_transfer_assignment_uses_the_validated_selection():
    manager = Mock()
    manager.get.return_value = None
    assignment = {"id": "ab" * 12, "model": "transfer:r2", "stage": "2026-10-01:2026-10-02:hrrr,rtma"}
    with pytest.raises(ValueError, match="disabled"):
        start_assignment(manager, assignment, set())
    with pytest.raises(ValueError, match="components"):
        start_assignment(manager, {**assignment, "stage": "2026-10-01:2026-10-02:--other"}, set(), ["r2"])
    manager.start.assert_not_called()
    start_assignment(manager, assignment, set(), ["r2"])
    assert manager.start.call_args.args[1][1:] == [
        "-m", "smf.transfer", "r2", "2026-10-01", "2026-10-02", "--components", "hrrr,rtma",
    ]
