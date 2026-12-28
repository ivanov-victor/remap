from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path


def resolve_repo_root(path: Path) -> Path:
    target = path.expanduser().resolve()
    cwd = target if target.is_dir() else target.parent
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            return Path(res.stdout.strip()).resolve()
    except (OSError, subprocess.SubprocessError):
        pass
    return cwd


def get_repo_worktrees(repo_root: Path) -> list[Path]:
    worktrees: list[Path] = [repo_root.resolve()]
    try:
        res = subprocess.run(
            ["git", "worktree", "list", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                if line.startswith("worktree "):
                    wt = Path(line[len("worktree ") :].strip()).resolve()
                    if wt not in worktrees:
                        worktrees.append(wt)
    except (OSError, subprocess.SubprocessError):
        pass
    return worktrees


def normalize_remote(url: str) -> str:
    s = url.strip().lower()
    if not s:
        return ""
    # Strip trailing .git and slashes
    s = re.sub(r"\.git/?$", "", s).rstrip("/")
    # scp-style git@host:org/repo
    m = re.match(r"^(?:[^@]+@)?([^:/]+):(.+)$", s)
    if m and "://" not in s:
        return f"{m.group(1)}/{m.group(2).lstrip('/')}"
    # URL-style ssh://git@host/org/repo or https://host/org/repo
    m = re.match(r"^[a-z+]+://(?:[^@]+@)?([^/]+)/(.+)$", s)
    if m:
        return f"{m.group(1)}/{m.group(2).lstrip('/')}"
    return s


def get_repo_remotes(repo_root: Path) -> set[str]:
    remotes: set[str] = set()
    try:
        res = subprocess.run(
            ["git", "remote", "-v"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    norm = normalize_remote(parts[1])
                    if norm:
                        remotes.add(norm)
    except (OSError, subprocess.SubprocessError):
        pass
    return remotes


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text.encode("utf-8")) // 4)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_slug(repo_root: Path) -> str:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "-", repo_root.name).strip("-") or "repo"
    short_hash = hashlib.sha256(str(repo_root.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"{safe}-{short_hash}"


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
