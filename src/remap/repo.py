from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path


class UnsafeRepoPathError(ValueError):
    """Raised when a repository path or instruction file violates safety checks."""


def check_safe_agents_md(agents_md: Path) -> None:
    if agents_md.is_symlink():
        raise UnsafeRepoPathError(
            f"Refusing to read {agents_md}: AGENTS.md is a symbolic link (symlink). "
            "Replace it with a regular file inside the repository to prevent leaking external files."
        )


def resolve_repo_root(path: Path) -> Path:
    raw = path.expanduser()
    if not raw.exists():
        raise FileNotFoundError(f"Repository path does not exist: {path}")
    target = raw.resolve()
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


SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def is_valid_skill_name(name: str | None) -> bool:
    if not isinstance(name, str):
        return False
    return SKILL_NAME_RE.fullmatch(name.strip()) is not None


def resolve_safe_skill_path(
    repo_root: Path,
    *,
    skill_name: str | None = None,
    target_file: str | None = None,
) -> Path:
    """Resolve .agents/skills/<name>/SKILL.md strictly within repo_root with no symlinks."""
    root = repo_root.resolve()
    if target_file is not None:
        raw = target_file.strip()
        if not raw or "\\" in raw:
            raise ValueError(f"Invalid skill target path: {target_file!r}")
        rel = Path(raw)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Unsafe skill target path: {target_file!r}")
        if len(rel.parts) != 4 or rel.parts[0] != ".agents" or rel.parts[1] != "skills" or rel.parts[3] != "SKILL.md":
            raise ValueError(f"Skill target path must match .agents/skills/<name>/SKILL.md: {target_file!r}")
        name = rel.parts[2]
        if not is_valid_skill_name(name):
            raise ValueError(f"Invalid skill name in path: {name!r}")
    elif skill_name is not None:
        if not is_valid_skill_name(skill_name):
            raise ValueError(f"Invalid skill name: {skill_name!r}")
        name = skill_name.strip()
    else:
        raise ValueError("skill_name or target_file is required")

    for step in (
        root / ".agents",
        root / ".agents" / "skills",
        root / ".agents" / "skills" / name,
        root / ".agents" / "skills" / name / "SKILL.md",
    ):
        if step.is_symlink():
            raise ValueError(f"Symlink not allowed in skill path: {step}")

    skills_root = (root / ".agents" / "skills").resolve()
    candidate = root / ".agents" / "skills" / name / "SKILL.md"
    if not candidate.resolve().is_relative_to(skills_root):
        raise ValueError(f"Skill path escapes skills directory: {candidate}")
    return candidate
