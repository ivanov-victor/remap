from __future__ import annotations

import math
import re

from remap.models import DiscoveredSession, DistilledSession
from remap.repo import estimate_tokens, normalize_ws, sha256_text

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # PEM private keys
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.DOTALL),
    # Well-known token prefixes
    re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    # JWTs
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    # Bearer headers
    re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{16,}"),
    # Env/config/JSON assignments with secret-looking keys
    re.compile(
        r"""(?i)(['"]?)\b([A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE_KEY)[A-Z0-9_]*)\1(\s*[=:]\s*)(['"]?)([^\s'",;}\]]{8,})\4"""
    ),
)

_HIGH_ENTROPY_KV = re.compile(
    r"""(?i)(['"]?)\b([a-z0-9_]+)\1(\s*[=:]\s*)(['"]?)([A-Za-z0-9+/=_-]{32,})\4"""
)
_UNCLOSED_PEM_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*")


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def redact_secrets(text: str) -> str:
    if not text:
        return text
    out = _SECRET_PATTERNS[0].sub("[REDACTED_PRIVATE_KEY]", text)
    out = _UNCLOSED_PEM_RE.sub("[REDACTED_PRIVATE_KEY]", out)
    for pat in _SECRET_PATTERNS[1:7]:
        out = pat.sub("[REDACTED]", out)
    out = _SECRET_PATTERNS[7].sub(r"\1 [REDACTED]", out)
    out = _SECRET_PATTERNS[8].sub(r"\1\2\1\3\4[REDACTED]\4", out)

    def _entropy_repl(match: re.Match[str]) -> str:
        kq, key, sep, vq, val = (
            match.group(1),
            match.group(2),
            match.group(3),
            match.group(4),
            match.group(5),
        )
        if _shannon_entropy(val) >= 4.2 and not val.startswith(("/", "http")):
            return f"{kq}{key}{kq}{sep}{vq}[REDACTED]{vq}"
        return match.group(0)

    return _HIGH_ENTROPY_KV.sub(_entropy_repl, out)


def _truncate(text: str, limit: int) -> str:
    clean = text.strip()
    if len(clean) <= limit:
        return clean
    return clean[:limit].rstrip() + " ... [truncated]"


def _collapse_tool_line(name: str | None, tool_input: str | None, output: str, ok: bool | None) -> tuple[str, str | None]:
    tname = (name or "tool").strip()
    arg = normalize_ws(tool_input or "")
    if len(arg) > 90:
        arg = arg[:87] + "..."
    call_desc = f'{tname}("{arg}")' if arg else tname
    if ok is False:
        snippet = normalize_ws(output)[:140]
        err_key = f"{tname}: {snippet[:80]}" if snippet else f"{tname}: failed"
        return f"[tool] {call_desc} -> FAIL: {snippet}", err_key
    return f"[tool] {call_desc} -> OK", None


def distill_session(session: DiscoveredSession) -> DistilledSession:
    lines: list[str] = []
    tool_errors: list[str] = []
    turn_count = 0

    for turn in session.turns:
        if turn.role == "user":
            text = _truncate(redact_secrets(turn.text), 1500)
            if text:
                lines.append(f"USER: {text}")
                turn_count += 1
        elif turn.role == "assistant":
            text = _truncate(redact_secrets(turn.text), 1200)
            if text:
                lines.append(f"ASSISTANT: {text}")
                turn_count += 1
        elif turn.role == "tool":
            safe_input = redact_secrets(turn.tool_input) if turn.tool_input is not None else None
            safe_text = redact_secrets(turn.text)
            line, err = _collapse_tool_line(turn.tool_name, safe_input, safe_text, turn.tool_ok)
            lines.append(line)
            if err:
                tool_errors.append(redact_secrets(err))

    raw_trace = "\n".join(lines)
    redacted_trace = redact_secrets(raw_trace)
    return DistilledSession(
        id=session.id,
        harness=session.harness,
        repo_root=session.repo_root,
        cwd=session.cwd,
        mtime=session.mtime,
        content_hash=sha256_text(redacted_trace),
        trace_text=redacted_trace,
        token_est=estimate_tokens(redacted_trace),
        turn_count=turn_count,
        tool_errors=tool_errors,
        is_interactive=session.is_interactive,
    )


def verify_quote(quote: str, trace_text: str, min_len: int = 12) -> bool:
    """Return True iff quote appears verbatim (whitespace-folded, case-insensitive) inside trace_text."""
    q = normalize_ws(quote).strip("\"'`«»")
    if len(q) < min_len:
        return False
    haystack = normalize_ws(trace_text)
    if q in haystack:
        return True
    return q.lower() in haystack.lower()
