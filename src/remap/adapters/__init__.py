from __future__ import annotations

import time
from pathlib import Path

from remap.adapters.antigravity import discover_antigravity_sessions
from remap.adapters.codex import discover_codex_sessions
from remap.models import DiscoveredSession
from remap.repo import get_repo_remotes, get_repo_worktrees, normalize_remote


def _is_inside_any(path_str: str, worktrees: list[Path]) -> bool:
    if not path_str:
        return False
    try:
        candidate = Path(path_str).expanduser().resolve()
    except OSError:
        return False
    for wt in worktrees:
        if candidate == wt or wt in candidate.parents:
            return True
    return False


def _normalize_harnesses(harnesses: tuple[str, ...]) -> set[str]:
    normalized: set[str] = set()
    for h in harnesses:
        name = h.strip().lower()
        if name == "agy":
            normalized.add("antigravity")
        elif name:
            normalized.add(name)
    return normalized


def discover_sessions(
    repo_root: Path,
    harnesses: tuple[str, ...] = ("codex", "antigravity"),
    since_days: int = 30,
    min_user_turns: int = 2,
    include_non_interactive: bool = False,
    antigravity_dir: Path | None = None,
    codex_dir: Path | None = None,
) -> tuple[list[DiscoveredSession], list[str]]:
    """Discover and associate Codex CLI & Antigravity CLI sessions belonging to repo_root."""
    resolved_root = repo_root.resolve()
    worktrees = get_repo_worktrees(resolved_root)
    remotes = get_repo_remotes(resolved_root)
    since_ts = time.time() - since_days * 86400
    selected = _normalize_harnesses(harnesses)

    candidates: list[DiscoveredSession] = []
    warnings: list[str] = []
    self_skipped = 0

    if "codex" in selected:
        x_sessions, x_warn, x_self = discover_codex_sessions(since_ts, codex_dir=codex_dir)
        candidates.extend(x_sessions)
        warnings.extend(x_warn)
        self_skipped += x_self

    if "antigravity" in selected:
        a_sessions, a_warn, a_self = discover_antigravity_sessions(since_ts, antigravity_dir=antigravity_dir)
        candidates.extend(a_sessions)
        warnings.extend(a_warn)
        self_skipped += a_self

    matched: list[DiscoveredSession] = []
    for session in candidates:
        tier = 0
        if _is_inside_any(session.cwd, worktrees) or any(
            _is_inside_any(p, worktrees) for p in session.referenced_paths
        ):
            tier = 1
        elif session.recorded_remote and normalize_remote(session.recorded_remote) in remotes:
            tier = 2
        if tier == 0:
            continue
        if not include_non_interactive and not session.is_interactive:
            continue
        user_turns = sum(1 for t in session.turns if t.role == "user" and t.text.strip())
        if user_turns < min_user_turns:
            continue
        session.repo_root = str(resolved_root)
        session.match_tier = tier
        matched.append(session)

    # Deduplicate by session id, keeping newest mtime
    by_id: dict[str, DiscoveredSession] = {}
    for s in matched:
        prev = by_id.get(s.id)
        if prev is None or s.mtime > prev.mtime:
            by_id[s.id] = s

    result = sorted(by_id.values(), key=lambda s: s.mtime, reverse=True)
    if self_skipped:
        warnings.append(f"excluded {self_skipped} SELF remap analysis session(s)")
    return result, warnings
