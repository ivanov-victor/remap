from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path

from remap.models import ApplyResult, Proposal, ProposedEdit, ReviewDecision
from remap.repo import repo_slug, sha256_file
from remap.store import StateStore


class StaleFileError(RuntimeError):
    """Raised when AGENTS.md or a targeted SKILL.md changed after proposal creation."""


def _backup_root(repo_root: Path) -> Path:
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else Path("~/.local/share").expanduser()
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    return base / "remap" / "backups" / repo_slug(repo_root) / stamp


def _append_rule_to_agents_md(text: str, new_rule: str) -> str:
    bullet = new_rule.strip()
    if not bullet.startswith(("-", "*", "•")):
        bullet = f"- {bullet}"
    if not text.strip():
        return f"# AGENTS.md\n\n## Rules\n\n{bullet}\n"

    # Insert under ## Rules section if present
    m = re.search(r"^##\s+Rules\s*$", text, re.MULTILINE)
    if m:
        after_heading = text[m.end() :]
        next_heading = re.search(r"^##\s+", after_heading, re.MULTILINE)
        insert_pos = m.end() + next_heading.start() if next_heading else len(text)
        before = text[:insert_pos].rstrip()
        after = text[insert_pos:].lstrip("\n")
        if after:
            return f"{before}\n{bullet}\n\n{after}"
        return f"{before}\n{bullet}\n"

    return text.rstrip() + f"\n\n## Rules\n\n{bullet}\n"


def _remove_exact_text(text: str, old_text: str) -> str:
    updated = text.replace(old_text, "", 1)
    updated = re.sub(r"\n{3,}", "\n\n", updated)
    return updated.strip() + "\n" if updated.strip() else ""


def _update_skill_description(content: str, new_desc: str) -> str:
    if re.search(r"^description\s*:", content, re.MULTILINE):
        return re.sub(
            r"^description\s*:.*$",
            f"description: {new_desc.strip()}",
            content,
            count=1,
            flags=re.MULTILINE,
        )
    if content.startswith("---\n"):
        return content.replace("---\n", f"---\ndescription: {new_desc.strip()}\n", 1)
    return f"---\ndescription: {new_desc.strip()}\n---\n\n{content}"


def _build_skill_markdown(edit: ProposedEdit) -> str:
    name = (edit.skill_name or "skill").strip()
    desc = (edit.skill_description or "").strip()
    body = (edit.skill_body or "").strip()
    return f"---\nname: {name}\ndescription: {desc}\n---\n\n{body}\n"


def apply_decisions(
    proposal: Proposal,
    decisions: list[ReviewDecision],
    store: StateStore,
    dry_run: bool = False,
) -> ApplyResult:
    repo_root = Path(proposal.repo_root).resolve()
    agents_md = repo_root / "AGENTS.md"
    edits_by_id = {e.id: e for e in proposal.edits}
    decision_map = {d.edit_id: d for d in decisions}

    accepted: list[ProposedEdit] = []
    rejected: list[tuple[ProposedEdit, str | None]] = []
    for edit in proposal.edits:
        dec = decision_map.get(edit.id)
        if dec is None:
            continue
        if dec.decision == "accept":
            accepted.append(edit)
        else:
            rejected.append((edit, dec.reason))

    # Preflight hash verification
    current_agents_hash = sha256_file(agents_md)
    if accepted and current_agents_hash != proposal.base_sha256:
        raise StaleFileError(
            "AGENTS.md changed on disk since this proposal was created. Re-run `remap analyze`."
        )

    for edit in accepted:
        if edit.action == "update_skill_desc":
            rel = edit.target_file
            skill_path = repo_root / rel
            expected_hash = proposal.skill_hashes.get(rel)
            if expected_hash is not None and sha256_file(skill_path) != expected_hash:
                raise StaleFileError(
                    f"{rel} changed on disk since this proposal was created. Re-run `remap analyze`."
                )

    result = ApplyResult(
        applied_ids=[e.id for e in accepted],
        rejected_ids=[e.id for e, _ in rejected],
        dry_run=dry_run,
    )
    if dry_run:
        return result

    # Record planned mutations in memory before touching disk
    agents_original = agents_md.read_text(encoding="utf-8", errors="replace") if agents_md.is_file() else ""
    agents_new = agents_original
    agents_touched = False
    skill_writes: dict[Path, tuple[str, bool]] = {}  # path -> (content, is_new)

    for edit in accepted:
        if edit.action == "add_rule":
            agents_new = _append_rule_to_agents_md(agents_new, edit.new_text or "")
            agents_touched = True
        elif edit.action == "rewrite_rule":
            old = edit.old_text or ""
            if not old or agents_new.count(old) != 1:
                raise StaleFileError(f"Edit {edit.id}: old_text no longer uniquely matches AGENTS.md.")
            agents_new = agents_new.replace(old, edit.new_text or "", 1)
            agents_touched = True
        elif edit.action == "remove_rule":
            old = edit.old_text or ""
            if not old or agents_new.count(old) != 1:
                raise StaleFileError(f"Edit {edit.id}: old_text no longer uniquely matches AGENTS.md.")
            agents_new = _remove_exact_text(agents_new, old)
            agents_touched = True
        elif edit.action == "create_skill":
            skill_path = repo_root / f".agents/skills/{edit.skill_name}/SKILL.md"
            if skill_path.exists():
                raise StaleFileError(f"Edit {edit.id}: skill file already exists: {skill_path}")
            skill_writes[skill_path] = (_build_skill_markdown(edit), True)
            if edit.old_text and agents_new.count(edit.old_text) == 1:
                agents_new = _remove_exact_text(agents_new, edit.old_text)
                agents_touched = True
        elif edit.action == "update_skill_desc":
            skill_path = repo_root / edit.target_file
            if not skill_path.is_file():
                raise StaleFileError(f"Edit {edit.id}: missing skill file: {skill_path}")
            old_skill = skill_path.read_text(encoding="utf-8", errors="replace")
            skill_writes[skill_path] = (_update_skill_description(old_skill, edit.skill_description or ""), False)

    # Create backup of existing files that will be modified
    backup_dir: Path | None = None
    to_backup: list[Path] = []
    if agents_touched and agents_md.is_file():
        to_backup.append(agents_md)
    for sp, (_, is_new) in skill_writes.items():
        if not is_new and sp.is_file():
            to_backup.append(sp)

    if to_backup:
        backup_dir = _backup_root(repo_root)
        backup_dir.mkdir(parents=True, exist_ok=True)
        for src in to_backup:
            rel = src.relative_to(repo_root)
            dst = backup_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        result.backup_dir = str(backup_dir)

    # Write with rollback on failure
    created_paths: list[Path] = []
    modified_originals: list[tuple[Path, str]] = []
    try:
        for sp, (content, is_new) in skill_writes.items():
            if is_new:
                sp.parent.mkdir(parents=True, exist_ok=True)
                sp.write_text(content, encoding="utf-8")
                created_paths.append(sp)
                result.created_files.append(str(sp.relative_to(repo_root)))
            else:
                modified_originals.append((sp, sp.read_text(encoding="utf-8", errors="replace")))
                sp.write_text(content, encoding="utf-8")
                result.modified_files.append(str(sp.relative_to(repo_root)))

        if agents_touched:
            if agents_md.is_file():
                modified_originals.append((agents_md, agents_original))
                result.modified_files.append("AGENTS.md")
            else:
                created_paths.append(agents_md)
                result.created_files.append("AGENTS.md")
            agents_md.write_text(agents_new, encoding="utf-8")
    except Exception:
        for p in created_paths:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        for p, orig in modified_originals:
            try:
                p.write_text(orig, encoding="utf-8")
            except OSError:
                pass
        raise

    # Persist rejections and mark proposal applied
    for edit, reason in rejected:
        ev_count = max(len({ev.session_id for ev in edit.evidence}), 1 if edit.remove_reason == "dead_30" else 0)
        store.save_rejection(proposal.repo_root, edit.fingerprint, ev_count, reason=reason)

    if proposal.id is not None and (accepted or rejected):
        store.mark_proposal_applied(proposal.id)

    _ = edits_by_id
    return result
