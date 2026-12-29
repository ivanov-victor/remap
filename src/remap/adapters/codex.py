from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from remap.models import SELF_SENTINEL, DiscoveredSession, RawTurn


def _default_codex_sessions_dir(override: Path | None = None) -> Path:
    if override is not None:
        return override.expanduser()
    cfg = os.environ.get("CODEX_HOME")
    base = Path(cfg).expanduser() if cfg else Path("~/.codex").expanduser()
    return base / "sessions"


def _extract_codex_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def _parse_tool_output_ok(output: Any) -> tuple[str, bool]:
    text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
    low = text.lower()
    is_err = (
        "exit code: " in low and "exit code: 0" not in low
    ) or '"exit_code":' in low and '"exit_code": 0' not in low and '"exit_code":0' not in low
    if not is_err and (low.startswith("error:") or "traceback (most recent call last)" in low):
        is_err = True
    return text, not is_err


def _parse_codex_file(path: Path) -> tuple[DiscoveredSession | None, int, bool]:
    malformed = 0
    is_self = False
    is_interactive = True
    cwd = ""
    session_id = path.stem
    recorded_remote: str | None = None
    turns: list[RawTurn] = []
    calls_by_id: dict[str, tuple[str, str]] = {}

    try:
        mtime = path.stat().st_mtime
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None, 0, False

    for line in lines:
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(obj, dict):
            continue

        rec_type = obj.get("type")
        payload = obj.get("payload")
        if not isinstance(payload, dict):
            continue

        if rec_type == "session_meta":
            if isinstance(payload.get("id"), str) and payload["id"].strip():
                session_id = payload["id"].strip()
            if isinstance(payload.get("cwd"), str) and payload["cwd"].strip():
                cwd = payload["cwd"].strip()
            git_info = payload.get("git")
            if isinstance(git_info, dict) and isinstance(git_info.get("repository_url"), str):
                recorded_remote = git_info["repository_url"].strip()
            originator = str(payload.get("originator", "")).lower()
            if originator in ("codex_exec", "exec", "ci"):
                is_interactive = False

        elif rec_type == "response_item":
            ptype = payload.get("type")
            if ptype == "message":
                role = payload.get("role")
                text = _extract_codex_text(payload.get("content")).strip()
                if text and role in ("user", "assistant"):
                    if SELF_SENTINEL in text:
                        is_self = True
                    if not (turns and turns[-1].role == role and turns[-1].text == text):
                        turns.append(RawTurn(role=role, text=text))
            elif ptype in ("function_call", "custom_tool_call"):
                cid = str(payload.get("call_id", ""))
                name = str(payload.get("name", "tool"))
                raw_args = payload.get("arguments") or payload.get("input") or ""
                arg_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                if cid:
                    calls_by_id[cid] = (name, arg_str[:240])
            elif ptype in ("function_call_output", "custom_tool_call_output"):
                cid = str(payload.get("call_id", ""))
                name, arg_str = calls_by_id.get(cid, ("tool", ""))
                out_text, ok = _parse_tool_output_ok(payload.get("output", ""))
                turns.append(
                    RawTurn(
                        role="tool",
                        text=out_text,
                        tool_name=name,
                        tool_input=arg_str or None,
                        tool_ok=ok,
                    )
                )

        elif rec_type == "event_msg":
            etype = payload.get("type")
            if etype == "user_message":
                msg = str(payload.get("message", "")).strip()
                if msg:
                    if SELF_SENTINEL in msg:
                        is_self = True
                    if not (turns and turns[-1].role == "user" and turns[-1].text == msg):
                        turns.append(RawTurn(role="user", text=msg))
            elif etype == "agent_message":
                msg = str(payload.get("message", "")).strip()
                if msg:
                    if SELF_SENTINEL in msg:
                        is_self = True
                    if not (turns and turns[-1].role == "assistant" and turns[-1].text == msg):
                        turns.append(RawTurn(role="assistant", text=msg))

    if is_self:
        return None, malformed, True
    if not cwd and not recorded_remote:
        return None, malformed, False
    if not turns:
        return None, malformed, False

    return (
        DiscoveredSession(
            id=f"codex:{session_id}",
            harness="codex",
            repo_root="",
            cwd=cwd,
            path=str(path),
            mtime=mtime,
            match_tier=0,
            is_interactive=is_interactive,
            turns=turns,
            recorded_remote=recorded_remote,
        ),
        malformed,
        False,
    )


def discover_codex_sessions(
    since_ts: float,
    codex_dir: Path | None = None,
) -> tuple[list[DiscoveredSession], list[str], int]:
    """Scan Codex rollout-*.jsonl files newer than since_ts. Returns (sessions, warnings, self_skipped)."""
    sessions_dir = _default_codex_sessions_dir(codex_dir)
    try:
        if not sessions_dir.is_dir():
            return [], [], 0
        paths = sorted(sessions_dir.rglob("rollout-*.jsonl"))
    except OSError as exc:
        return [], [f"codex: cannot read {sessions_dir}: {exc}"], 0

    sessions: list[DiscoveredSession] = []
    warnings: list[str] = []
    self_skipped = 0
    total_malformed = 0

    for jsonl_path in paths:
        try:
            if jsonl_path.stat().st_mtime < since_ts:
                continue
        except OSError:
            continue
        session, malformed, is_self = _parse_codex_file(jsonl_path)
        total_malformed += malformed
        if is_self:
            self_skipped += 1
            continue
        if session is not None:
            sessions.append(session)

    if total_malformed:
        warnings.append(f"codex: skipped {total_malformed} malformed JSONL line(s)")
    return sessions, warnings, self_skipped
