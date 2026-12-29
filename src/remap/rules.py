from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from remap.models import RuleItem, SkillItem
from remap.repo import check_safe_agents_md, estimate_tokens, normalize_ws

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+(.*)$")


def _make_rule_id(text: str) -> str:
    norm = normalize_ws(text).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:10]


def parse_agents_md(path: Path) -> list[RuleItem]:
    check_safe_agents_md(path)
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    items: list[RuleItem] = []
    section = "root"
    in_code_fence = False
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            i += 1
            continue
        if in_code_fence:
            i += 1
            continue

        if not stripped or stripped.startswith("<!--"):
            i += 1
            continue

        heading = HEADING_RE.match(stripped)
        if heading:
            section = heading.group(2).strip()
            i += 1
            continue

        bullet = BULLET_RE.match(raw)
        if bullet:
            start = i + 1
            buf = [raw]
            j = i + 1
            while j < len(lines):
                nxt = lines[j]
                nxt_strip = nxt.strip()
                if (
                    not nxt_strip
                    or HEADING_RE.match(nxt_strip)
                    or BULLET_RE.match(nxt)
                    or nxt_strip.startswith("```")
                ):
                    break
                if nxt.startswith(("  ", "\t")):
                    buf.append(nxt)
                    j += 1
                else:
                    break
            text = "\n".join(buf).strip()
            items.append(
                RuleItem(
                    rule_id=_make_rule_id(text),
                    text=text,
                    start_line=start,
                    end_line=j,
                    section=section,
                    token_est=estimate_tokens(text),
                )
            )
            i = j
            continue

        # Prose paragraph
        start = i + 1
        buf = [raw]
        j = i + 1
        while j < len(lines):
            nxt = lines[j]
            nxt_strip = nxt.strip()
            if (
                not nxt_strip
                or HEADING_RE.match(nxt_strip)
                or BULLET_RE.match(nxt)
                or nxt_strip.startswith("```")
            ):
                break
            buf.append(nxt)
            j += 1
        text = "\n".join(buf).strip()
        if text:
            items.append(
                RuleItem(
                    rule_id=_make_rule_id(text),
                    text=text,
                    start_line=start,
                    end_line=j,
                    section=section,
                    token_est=estimate_tokens(text),
                )
            )
        i = j

    return items


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse minimal YAML frontmatter (name, description, single/folded/quoted) without PyYAML."""
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, text

    meta: dict[str, str] = {}
    i = 1
    while i < end_idx:
        line = lines[i]
        m = re.match(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$", line)
        if not m:
            i += 1
            continue
        key, val = m.group(1).strip(), m.group(2).strip()
        if val in (">", "|", ">-", "|-"):
            folded: list[str] = []
            j = i + 1
            while j < end_idx and (lines[j].startswith(("  ", "\t")) or not lines[j].strip()):
                folded.append(lines[j].strip())
                j += 1
            joiner = " " if val.startswith(">") else "\n"
            meta[key] = joiner.join(part for part in folded if part).strip()
            i = j
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            if val[0] == '"':
                try:
                    decoded = json.loads(val)
                    val = decoded if isinstance(decoded, str) else val[1:-1]
                except json.JSONDecodeError:
                    val = val[1:-1]
            else:
                val = val[1:-1]
        meta[key] = val
        i += 1

    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    return meta, body


def parse_skills(repo_root: Path) -> list[SkillItem]:
    """Discover repo-level skills in .agents/skills."""
    skills: list[SkillItem] = []
    seen_real: set[Path] = set()
    base = repo_root / ".agents/skills"
    if not base.is_dir():
        return skills
    for skill_md in sorted(base.glob("*/SKILL.md")):
        try:
            real = skill_md.resolve()
            if real in seen_real:
                continue
            seen_real.add(real)
            content = skill_md.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        meta, body = parse_frontmatter(content)
        name = meta.get("name") or skill_md.parent.name
        desc = meta.get("description", "")
        skills.append(
            SkillItem(
                name=name,
                description=desc,
                path=str(skill_md.relative_to(repo_root)),
                desc_tokens=estimate_tokens(desc),
                body_tokens=estimate_tokens(body),
            )
        )
    return skills


def compute_rules_hash(rules: list[RuleItem], skills: list[SkillItem]) -> str:
    parts = [f"r:{r.rule_id}" for r in rules] + [
        f"s:{s.name}:{normalize_ws(s.description)}" for s in skills
    ]
    payload = "|".join(parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
