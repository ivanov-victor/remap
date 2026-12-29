from __future__ import annotations

import json
import subprocess
from pathlib import Path

from remap.adapters import discover_sessions
from remap.models import SELF_SENTINEL

FIXTURES = Path(__file__).parent / "fixtures"


def _init_git_repo(path: Path, remote_url: str = "https://github.com/org/fake-repo.git") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "remote", "add", "origin", remote_url], cwd=path, check=True, capture_output=True)
    return path


def test_antigravity_adapter_tier1_malformed_and_self_filter(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "fake-repo")
    brain_dir = tmp_path / "antigravity" / "brain"

    # Normal conversation matching repo via referenced command Cwd
    conv_log = brain_dir / "conv-1" / ".system_generated" / "logs" / "transcript.jsonl"
    conv_log.parent.mkdir(parents=True)
    raw = (FIXTURES / "antigravity_sample.jsonl").read_text(encoding="utf-8")
    conv_log.write_text(raw.replace("/tmp/fake-repo", str(repo)), encoding="utf-8")

    # SELF analysis conversation — must be excluded
    self_log = brain_dir / "self-1" / ".system_generated" / "logs" / "transcript.jsonl"
    self_log.parent.mkdir(parents=True)
    self_lines = [
        {"type": "USER_INPUT", "source": "USER_EXPLICIT", "content": f"<USER_REQUEST>\n{SELF_SENTINEL}\nanalyze\n</USER_REQUEST>"},
        {"type": "USER_INPUT", "source": "USER_EXPLICIT", "content": "<USER_REQUEST>\nsecond turn\n</USER_REQUEST>"},
        {"type": "PLANNER_RESPONSE", "source": "MODEL", "content": "ok", "tool_calls": [{"name": "read_file", "args": {"Path": json.dumps(str(repo / "README.md"))}}]},
    ]
    self_log.write_text("\n".join(json.dumps(x) for x in self_lines), encoding="utf-8")

    sessions, warnings = discover_sessions(repo, harnesses=("antigravity",), antigravity_dir=brain_dir)
    assert len(sessions) == 1
    assert sessions[0].id == "antigravity:conv-1"
    assert sessions[0].harness == "antigravity"
    assert sessions[0].match_tier == 1
    assert any("malformed" in w for w in warnings)
    assert any("SELF" in w for w in warnings)
    # System wakeup turn ignored; 2 explicit user turns remain
    user_turns = [t.text for t in sessions[0].turns if t.role == "user"]
    assert user_turns == [
        "Run the test suite and check auth config",
        "No, never run pytest directly, always use uv run pytest",
    ]
    # First tool call captured exit_code 127 as failure; second succeeded
    tool_turns = [t for t in sessions[0].turns if t.role == "tool"]
    assert len(tool_turns) == 2
    assert tool_turns[0].tool_name == "run_command"
    assert tool_turns[0].tool_ok is False
    assert tool_turns[1].tool_ok is True


def test_codex_adapter_tier2_remote_and_exec_filter(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "renamed-local-repo", "https://github.com/org/fake-repo.git")
    codex_dir = tmp_path / "codex"
    day_dir = codex_dir / "sessions" / "2026" / "12" / "20"
    day_dir.mkdir(parents=True)

    raw = (FIXTURES / "codex_sample.jsonl").read_text(encoding="utf-8")
    (day_dir / "rollout-2026-12-20-x1.jsonl").write_text(raw, encoding="utf-8")

    # Non-interactive codex_exec session — excluded by default
    exec_lines = [
        {"type": "session_meta", "payload": {"id": "x-exec", "cwd": str(repo), "originator": "codex_exec"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "a"}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "b"}]}},
    ]
    (day_dir / "rollout-2026-12-20-exec.jsonl").write_text(
        "\n".join(json.dumps(x) for x in exec_lines), encoding="utf-8"
    )

    sessions, warnings = discover_sessions(repo, harnesses=("codex",), codex_dir=codex_dir)
    assert len(sessions) == 1
    assert sessions[0].id == "codex:x-sess-1"
    assert sessions[0].match_tier == 2
    assert any("malformed" in w for w in warnings)


def test_agy_alias_works_in_harnesses(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "fake-repo")
    brain_dir = tmp_path / "antigravity" / "brain"
    conv_log = brain_dir / "conv-alias" / ".system_generated" / "logs" / "transcript.jsonl"
    conv_log.parent.mkdir(parents=True)
    raw = (FIXTURES / "antigravity_sample.jsonl").read_text(encoding="utf-8")
    conv_log.write_text(raw.replace("/tmp/fake-repo", str(repo)), encoding="utf-8")

    sessions, _ = discover_sessions(repo, harnesses=("agy",), antigravity_dir=brain_dir)
    assert len(sessions) == 1
    assert sessions[0].id == "antigravity:conv-alias"


def test_codex_adapter_deduplicates_event_msg_before_response_item(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "repo")
    codex_dir = tmp_path / "codex"
    day_dir = codex_dir / "sessions" / "2026" / "12" / "29"
    day_dir.mkdir(parents=True)

    lines = [
        {"type": "session_meta", "payload": {"id": "x-dup", "cwd": str(repo)}},
        {"type": "event_msg", "payload": {"type": "user_message", "message": "Only one question"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Only one question"}]}},
        {"type": "event_msg", "payload": {"type": "agent_message", "message": "One answer"}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "One answer"}]}},
    ]
    (day_dir / "rollout-2026-12-29-dup.jsonl").write_text(
        "\n".join(json.dumps(x) for x in lines), encoding="utf-8"
    )

    # With default min_user_turns=2 this single-question session must be filtered out
    sessions_strict, _ = discover_sessions(repo, harnesses=("codex",), codex_dir=codex_dir)
    assert sessions_strict == []

    # With min_user_turns=1 verify exactly 1 user turn and 1 assistant turn remain
    sessions_one, _ = discover_sessions(repo, harnesses=("codex",), codex_dir=codex_dir, min_user_turns=1)
    assert len(sessions_one) == 1
    assert [(t.role, t.text) for t in sessions_one[0].turns] == [
        ("user", "Only one question"),
        ("assistant", "One answer"),
    ]
