from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from remap.models import DistilledSession, L0Report, RuleItem
from remap.repo import check_safe_agents_md, estimate_tokens
from remap.rules import parse_agents_md, parse_skills

_BACKTICK_RE = re.compile(r"`([^`\n]+)`")
_KNOWN_EXTS = (".py", ".md", ".toml", ".yaml", ".yml", ".json", ".sh", ".ts", ".js", ".sql")
_WORD_RE = re.compile(r"[a-zа-яё0-9_]+", re.IGNORECASE)


def _find_broken_paths(repo_root: Path, agents_md_text: str) -> list[str]:
    broken: list[str] = []
    seen: set[str] = set()
    for match in _BACKTICK_RE.finditer(agents_md_text):
        token = match.group(1).strip()
        if not token or token in seen:
            continue
        # Skip commands, URLs, globs, env vars, placeholders, absolute/home paths, flags
        if (
            " " in token
            or "://" in token
            or token.startswith(("-", "$", "~", "/", "<", "{", "http"))
            or any(ch in token for ch in ("*", "?", "|", ";", "(", ")", "[", "]", ":"))
        ):
            continue
        is_path_like = "/" in token or token.endswith(_KNOWN_EXTS)
        if not is_path_like:
            continue
        # Strip trailing punctuation
        candidate_str = token.rstrip(".,;:").rstrip("/")
        if not candidate_str:
            continue
        candidate = repo_root / candidate_str
        if not candidate.exists():
            seen.add(token)
            broken.append(candidate_str)
    return broken


def _find_duplicate_rules(rules: list[RuleItem], threshold: float = 0.75) -> list[tuple[str, str]]:
    token_sets: list[set[str]] = []
    for r in rules:
        words = {w.lower() for w in _WORD_RE.findall(r.text) if len(w) >= 3}
        token_sets.append(words)

    dups: list[tuple[str, str]] = []
    for i in range(len(rules)):
        a = token_sets[i]
        if len(a) < 4:
            continue
        for j in range(i + 1, len(rules)):
            b = token_sets[j]
            if len(b) < 4:
                continue
            inter = len(a & b)
            union = len(a | b)
            if union and (inter / union) >= threshold:
                dups.append((rules[i].text[:120], rules[j].text[:120]))
    return dups


def run_l0_hygiene(
    repo_root: Path,
    sessions: list[DistilledSession],
    budget_tokens: int = 5000,
) -> L0Report:
    resolved_root = repo_root.resolve()
    agents_md = resolved_root / "AGENTS.md"
    check_safe_agents_md(agents_md)
    agents_exists = agents_md.is_file()
    agents_text = agents_md.read_text(encoding="utf-8", errors="replace") if agents_exists else ""
    rules = parse_agents_md(agents_md)
    skills = parse_skills(resolved_root)

    agents_tokens = estimate_tokens(agents_text)
    skill_desc_tokens = sum(s.desc_tokens for s in skills)
    broken_paths = _find_broken_paths(resolved_root, agents_text) if agents_exists else []
    duplicate_rules = _find_duplicate_rules(rules)

    err_counter: Counter[str] = Counter()
    for s in sessions:
        for err in s.tool_errors:
            err_counter[err] += 1

    return L0Report(
        repo_root=str(resolved_root),
        agents_md_exists=agents_exists,
        agents_md_tokens=agents_tokens,
        skill_desc_tokens=skill_desc_tokens,
        always_loaded_tokens=agents_tokens + skill_desc_tokens,
        budget_tokens=budget_tokens,
        rule_count=len(rules),
        skill_count=len(skills),
        broken_paths=broken_paths,
        duplicate_rules=duplicate_rules,
        top_tool_errors=err_counter.most_common(10),
        total_sessions=len(sessions),
    )
