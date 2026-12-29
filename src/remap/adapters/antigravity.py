from __future__ import annotations

import json
import os
import re
from collections import deque
from pathlib import Path
from typing import Any

from remap.models import SELF_SENTINEL, DiscoveredSession, RawTurn

_META_RE = re.compile(r"<ADDITIONAL_METADATA>[\s\S]*?</ADDITIONAL_METADATA>", re.IGNORECASE)
_SETTINGS_RE = re.compile(r"<USER_SETTINGS_CHANGE>[\s\S]*?</USER_SETTINGS_CHANGE>", re.IGNORECASE)
_REQUEST_RE = re.compile(r"<USER_REQUEST>([\s\S]*?)</USER_REQUEST>", re.IGNORECASE)
_ABS_PATH_RE = re.compile(r"(/Users/[^\s'\"`<>|,;()]+|/home/[^\s'\"`<>|,;()]+|/tmp/[^\s'\"`<>|,;()]+)")


def _default_antigravity_brain_dir(override: Path | None = None) -> Path:
    if override is not None:
        return override.expanduser()
    home = os.environ.get("ANTIGRAVITY_HOME")
    base = Path(home).expanduser() if home else Path("~/.gemini/antigravity-cli").expanduser()
    return base / "brain"


def _clean_user_request(text: str) -> str:
    cleaned = _META_RE.sub("", text)
    cleaned = _SETTINGS_RE.sub("", cleaned)
    match = _REQUEST_RE.search(cleaned)
    if match:
        cleaned = match.group(1)
    return cleaned.strip()


def _unquote_arg(val: Any) -> str:
    if not isinstance(val, str):
        return json.dumps(val, ensure_ascii=False)
    s = val.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            decoded = json.loads(s)
            if isinstance(decoded, str):
                return decoded
        except json.JSONDecodeError:
            pass
    return s


def _summarize_tool_args(args: dict[str, Any]) -> str:
    for key in ("CommandLine", "Path", "ScriptPath", "Cwd", "Directory", "query"):
        if key in args:
            return _unquote_arg(args[key])[:240]
    return json.dumps({k: _unquote_arg(v) for k, v in args.items()}, ensure_ascii=False)[:240]


def _extract_paths_from_args(args: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for key in ("Path", "Cwd", "Directory", "ScriptPath", "CommandLine"):
        if key not in args:
            continue
        raw = _unquote_arg(args[key])
        if key != "CommandLine":
            if raw.startswith("/") and "/.gemini/antigravity" not in raw:
                paths.append(raw)
        else:
            for m in _ABS_PATH_RE.finditer(raw):
                p = m.group(1).rstrip(".,;:")
                if "/.gemini/antigravity" not in p:
                    paths.append(p)
    return paths


def _extract_conv_id(path: Path) -> str:
    # Expected layout: .../brain/<conv-id>/.system_generated/logs/transcript.jsonl
    parts = path.parts
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == ".system_generated" and idx > 0:
            return parts[idx - 1]
    return path.stem


def _parse_antigravity_file(path: Path) -> tuple[DiscoveredSession | None, int, bool]:
    """Return (session_or_none, malformed_lines, is_self_session)."""
    malformed = 0
    is_self = False
    is_interactive = True
    cwd = ""
    conv_id = _extract_conv_id(path)
    turns: list[RawTurn] = []
    pending_calls: deque[tuple[str, str]] = deque()
    ref_paths: list[str] = []
    seen_paths: set[str] = set()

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

        if not cwd:
            for cwd_key in ("cwd", "workspace"):
                val = obj.get(cwd_key)
                if isinstance(val, str) and val.strip():
                    cwd = val.strip()
                    break

        rec_type = obj.get("type")
        source = str(obj.get("source", ""))

        if rec_type == "USER_INPUT":
            if source and source != "USER_EXPLICIT":
                continue
            raw_content = obj.get("content", "")
            if not isinstance(raw_content, str):
                continue
            text = _clean_user_request(raw_content)
            if not text:
                continue
            if SELF_SENTINEL in text:
                is_self = True
            turns.append(RawTurn(role="user", text=text))

        elif rec_type == "PLANNER_RESPONSE":
            content = obj.get("content")
            if isinstance(content, str) and content.strip():
                if SELF_SENTINEL in content:
                    is_self = True
                turns.append(RawTurn(role="assistant", text=content.strip()))

            tool_calls = obj.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    tname = str(tc.get("name", "tool"))
                    args = tc.get("args")
                    if isinstance(args, dict):
                        arg_str = _summarize_tool_args(args)
                        for p in _extract_paths_from_args(args):
                            if p not in seen_paths:
                                seen_paths.add(p)
                                ref_paths.append(p)
                    else:
                        arg_str = _unquote_arg(args)[:240] if args is not None else ""
                    pending_calls.append((tname, arg_str))

        elif rec_type == "GENERIC":
            if pending_calls:
                tname, arg_str = pending_calls.popleft()
            else:
                tname, arg_str = "tool", ""
            status = str(obj.get("status", "DONE")).upper()
            exit_code = obj.get("exit_code")
            err = obj.get("error")
            content = obj.get("content", "")
            out_text = str(err) if err else (content if isinstance(content, str) else json.dumps(content, ensure_ascii=False))
            tool_ok = (status == "DONE") and (exit_code is None or exit_code == 0) and not err
            turns.append(
                RawTurn(
                    role="tool",
                    text=out_text,
                    tool_name=tname,
                    tool_input=arg_str or None,
                    tool_ok=tool_ok,
                )
            )

    if is_self:
        return None, malformed, True
    if not turns:
        return None, malformed, False
    if not cwd and ref_paths:
        cwd = ref_paths[0]
    if not cwd:
        return None, malformed, False

    return (
        DiscoveredSession(
            id=f"antigravity:{conv_id}",
            harness="antigravity",
            repo_root="",
            cwd=cwd,
            path=str(path),
            mtime=mtime,
            match_tier=0,
            is_interactive=is_interactive,
            turns=turns,
            referenced_paths=ref_paths,
        ),
        malformed,
        False,
    )


def discover_antigravity_sessions(
    since_ts: float,
    antigravity_dir: Path | None = None,
) -> tuple[list[DiscoveredSession], list[str], int]:
    """Scan Antigravity CLI transcript.jsonl files newer than since_ts. Returns (sessions, warnings, self_skipped)."""
    brain_dir = _default_antigravity_brain_dir(antigravity_dir)
    try:
        if not brain_dir.is_dir():
            return [], [], 0
        paths = sorted(brain_dir.glob("*/.system_generated/logs/transcript.jsonl"))
    except OSError as exc:
        return [], [f"antigravity: cannot read {brain_dir}: {exc}"], 0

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
        session, malformed, is_self = _parse_antigravity_file(jsonl_path)
        total_malformed += malformed
        if is_self:
            self_skipped += 1
            continue
        if session is not None:
            sessions.append(session)

    if total_malformed:
        warnings.append(f"antigravity: skipped {total_malformed} malformed JSONL line(s)")
    return sessions, warnings, self_skipped
