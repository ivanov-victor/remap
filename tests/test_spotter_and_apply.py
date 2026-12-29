from __future__ import annotations

import re
from pathlib import Path

import pytest

from remap.applier import StaleFileError, apply_decisions
from remap.models import (
    EvidenceQuote,
    L0Report,
    Proposal,
    ProposedEdit,
    ReviewDecision,
)
from remap.repo import sha256_file
from remap.rules import parse_skills
from remap.spotter_ui import parse_spotter_poll_output, render_review_html
from remap.store import StateStore


def _make_proposal(repo: Path) -> Proposal:
    agents = repo / "AGENTS.md"
    l0 = L0Report(
        repo_root=str(repo),
        agents_md_exists=agents.is_file(),
        agents_md_tokens=0,
        skill_desc_tokens=0,
        always_loaded_tokens=0,
        budget_tokens=5000,
        rule_count=0,
        skill_count=0,
    )
    e1 = ProposedEdit(
        id="e1",
        action="add_rule",
        target_file="AGENTS.md",
        title="Use uv run pytest",
        rationale="Two sessions hit missing pytest",
        new_text="Always run tests via `uv run pytest`.",
        evidence=[
            EvidenceQuote(session_id="antigravity:1", quote="always use uv run pytest"),
            EvidenceQuote(session_id="codex:2", quote="use uv run pytest instead"),
        ],
        token_delta=10,
        fingerprint="fp-e1",
    )
    e2 = ProposedEdit(
        id="e2",
        action="create_skill",
        target_file=".agents/skills/db-migrate/SKILL.md",
        title="DB migrations workflow",
        rationale="Multi-step rare procedure",
        skill_name="db-migrate",
        skill_description="Use when creating or running database migrations.",
        skill_body="1. Run backup\n2. Run alembic upgrade head",
        evidence=[
            EvidenceQuote(session_id="antigravity:1", quote="check alembic upgrade head"),
            EvidenceQuote(session_id="codex:2", quote="backup before migration"),
        ],
        token_delta=12,
        fingerprint="fp-e2",
    )
    e3 = ProposedEdit(
        id="e3",
        action="add_rule",
        target_file="AGENTS.md",
        title="Noisy rule",
        rationale="User will reject",
        new_text="Always write verbose docstrings.",
        evidence=[
            EvidenceQuote(session_id="antigravity:1", quote="add docstring"),
            EvidenceQuote(session_id="codex:2", quote="write docstring"),
        ],
        token_delta=8,
        fingerprint="fp-e3",
    )
    return Proposal(
        repo_root=str(repo),
        created_at=1000.0,
        base_sha256=sha256_file(agents),
        l0=l0,
        edits=[e1, e2, e3],
        stats={"sessions": 4, "l1_gaps": 6, "l2_findings": 0},
    )


def test_render_review_html_is_spotter_safe_zero_js(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    proposal = _make_proposal(repo)
    html_path = render_review_html(proposal, tmp_path / "review.html")
    html = html_path.read_text(encoding="utf-8")

    assert not re.search(r"<script\b", html, re.IGNORECASE)
    assert not re.search(r"<(link|img|iframe)\b[^>]*(src|href)\s*=\s*['\"]?https?://", html, re.IGNORECASE)
    assert html.count("data-spotter-choice") == 6  # 3 edits * (accept + reject)


def test_parse_spotter_poll_output_extracts_decisions(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    proposal = _make_proposal(repo)
    stdout = """status: approved
file: /tmp/review.html

General message:
Apply these carefully

Selected choices (3):
- [Правка e1 (add_rule): Use uv run pytest] Accept (применить) (value: accept)
- [Правка e2 (create_skill): DB migrations workflow] Accept (применить) (value: accept)
- [Правка e3 (add_rule): Noisy rule] Reject (запомнить отказ) (value: reject)

message: User approved the artifact. Review complete.
"""
    status, decisions, msg = parse_spotter_poll_output(stdout, proposal)
    assert status == "approved"
    assert msg == "Apply these carefully"
    assert [(d.edit_id, d.decision) for d in decisions] == [
        ("e1", "accept"),
        ("e2", "accept"),
        ("e3", "reject"),
    ]


def test_apply_decisions_cold_start_creates_files_and_saves_rejection(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    store = StateStore(tmp_path / "state.db")
    proposal = _make_proposal(repo)
    store.save_proposal(proposal)

    decisions = [
        ReviewDecision(edit_id="e1", decision="accept"),
        ReviewDecision(edit_id="e2", decision="accept"),
        ReviewDecision(edit_id="e3", decision="reject"),
    ]
    res = apply_decisions(proposal, decisions, store)
    assert res.applied_ids == ["e1", "e2"]
    assert res.rejected_ids == ["e3"]
    assert (repo / "AGENTS.md").is_file()
    assert "uv run pytest" in (repo / "AGENTS.md").read_text(encoding="utf-8")
    skill_md = repo / ".agents" / "skills" / "db-migrate" / "SKILL.md"
    assert skill_md.is_file()
    assert "name: db-migrate" in skill_md.read_text(encoding="utf-8")
    assert store.get_rejections(str(repo.resolve())) == {"fp-e3": 2}
    assert store.get_latest_proposal(str(repo.resolve())) is None
    store.close()


def test_apply_decisions_preflight_blocks_stale_file(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    agents = repo / "AGENTS.md"
    agents.write_text("# AGENTS.md\n\n## Rules\n- Original.\n", encoding="utf-8")
    store = StateStore(tmp_path / "state.db")
    proposal = _make_proposal(repo)
    store.save_proposal(proposal)

    # Modify AGENTS.md after proposal creation
    agents.write_text("# AGENTS.md\n\n## Rules\n- Modified externally!\n", encoding="utf-8")
    with pytest.raises(StaleFileError):
        apply_decisions(proposal, [ReviewDecision(edit_id="e1", decision="accept")], store)
    assert "Modified externally!" in agents.read_text(encoding="utf-8")
    store.close()


def test_apply_decisions_blocks_traversal_and_symlinks(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    store = StateStore(tmp_path / "state.db")

    for bad_edit in (
        ProposedEdit(
            id="e1",
            action="create_skill",
            target_file=".agents/skills/../../evil/SKILL.md",
            title="Bad name",
            rationale="Attack",
            skill_name="../../evil",
            skill_description="Bad",
            skill_body="Bad",
        ),
        ProposedEdit(
            id="e1",
            action="update_skill_desc",
            target_file="/etc/passwd",
            title="Absolute path",
            rationale="Attack",
            skill_name="valid",
            skill_description="Bad",
        ),
    ):
        proposal = _make_proposal(repo).model_copy(update={"edits": [bad_edit]})
        with pytest.raises(StaleFileError):
            apply_decisions(proposal, [ReviewDecision(edit_id="e1", decision="accept")], store)

    # Symlinked .agents/skills directory
    (repo / ".agents").mkdir()
    (repo / ".agents" / "skills").symlink_to(outside)
    sym_edit = ProposedEdit(
        id="e1",
        action="create_skill",
        target_file=".agents/skills/safe-name/SKILL.md",
        title="Symlink attack",
        rationale="Attack",
        skill_name="safe-name",
        skill_description="Bad",
        skill_body="Bad",
    )
    proposal = _make_proposal(repo).model_copy(update={"edits": [sym_edit]})
    with pytest.raises(StaleFileError):
        apply_decisions(proposal, [ReviewDecision(edit_id="e1", decision="accept")], store)
    assert not (outside / "safe-name").exists()
    store.close()


def test_create_skill_does_not_delete_agents_md_text(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    agents = repo / "AGENTS.md"
    agents.write_text("# AGENTS.md\n\n## Rules\n- Keep this rule.\n", encoding="utf-8")
    store = StateStore(tmp_path / "state.db")

    edit = ProposedEdit(
        id="e1",
        action="create_skill",
        target_file=".agents/skills/db-tools/SKILL.md",
        title="DB tools",
        rationale="Move",
        skill_name="db-tools",
        skill_description="Use for DB work.",
        skill_body="Step 1.",
        old_text="- Keep this rule.",
        fingerprint="fp-cs",
    )
    proposal = _make_proposal(repo).model_copy(update={"edits": [edit]})
    apply_decisions(proposal, [ReviewDecision(edit_id="e1", decision="accept")], store)
    assert "- Keep this rule." in agents.read_text(encoding="utf-8")
    assert (repo / ".agents" / "skills" / "db-tools" / "SKILL.md").is_file()
    store.close()


def test_apply_decisions_rejects_duplicate_edit_ids(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    store = StateStore(tmp_path / "state.db")
    base = _make_proposal(repo)
    dup = base.edits[0].model_copy(update={"new_text": "Second rule."})
    proposal = base.model_copy(update={"edits": [base.edits[0], dup]})
    with pytest.raises(StaleFileError, match="Duplicate edit id"):
        apply_decisions(proposal, [ReviewDecision(edit_id="e1", decision="accept")], store)
    store.close()


def test_update_skill_description_replaces_multiline_and_escapes_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    repo = tmp_path / "repo"
    skill_dir = repo / ".agents" / "skills" / "tests"
    skill_dir.mkdir(parents=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        "---\n"
        "name: tests\n"
        "description: |\n"
        "  Old first line\n"
        "  Old second line\n"
        "---\n\n"
        "Body stays intact.\n",
        encoding="utf-8",
    )
    store = StateStore(tmp_path / "state.db")
    new_desc = 'Tests: use "uv run pytest" # always'
    edit = ProposedEdit(
        id="e1",
        action="update_skill_desc",
        target_file=".agents/skills/tests/SKILL.md",
        title="Update desc",
        rationale="Clearer",
        skill_name="tests",
        skill_description=new_desc,
        fingerprint="fp-u1",
    )
    rel = ".agents/skills/tests/SKILL.md"
    proposal = _make_proposal(repo).model_copy(
        update={"edits": [edit], "skill_hashes": {rel: sha256_file(skill_md)}}
    )
    apply_decisions(proposal, [ReviewDecision(edit_id="e1", decision="accept")], store)
    updated = skill_md.read_text(encoding="utf-8")
    assert "Old first line" not in updated
    assert "Old second line" not in updated
    assert "Body stays intact." in updated
    skills = parse_skills(repo)
    assert len(skills) == 1
    assert skills[0].description == new_desc
    store.close()


def test_skill_writes_compose_and_reject_conflicts(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    store = StateStore(tmp_path / "state.db")

    create_a = ProposedEdit(
        id="e1",
        action="create_skill",
        target_file=".agents/skills/demo/SKILL.md",
        title="Create demo",
        rationale="One",
        skill_name="demo",
        skill_description="Initial desc",
        skill_body="Demo body.",
        fingerprint="fp-c1",
    )
    update_desc = ProposedEdit(
        id="e2",
        action="update_skill_desc",
        target_file=".agents/skills/demo/SKILL.md",
        title="Refine demo desc",
        rationale="Two",
        skill_name="demo",
        skill_description="Refined: desc",
        fingerprint="fp-u2",
    )
    proposal = _make_proposal(repo).model_copy(update={"edits": [create_a, update_desc]})
    res = apply_decisions(
        proposal,
        [ReviewDecision(edit_id="e1", decision="accept"), ReviewDecision(edit_id="e2", decision="accept")],
        store,
    )
    assert res.applied_ids == ["e1", "e2"]
    skills = parse_skills(repo)
    assert len(skills) == 1
    assert skills[0].description == "Refined: desc"

    # Two create_skill targeting same path -> StaleFileError
    create_b = create_a.model_copy(update={"id": "e2", "skill_body": "Other body"})
    p_dup_create = _make_proposal(repo).model_copy(update={"edits": [create_a, create_b]})
    with pytest.raises(StaleFileError):
        apply_decisions(
            p_dup_create,
            [ReviewDecision(edit_id="e1", decision="accept"), ReviewDecision(edit_id="e2", decision="accept")],
            store,
        )

    # Two update_skill_desc targeting same existing file -> StaleFileError
    upd2 = update_desc.model_copy(update={"id": "e3", "skill_description": "Another desc"})
    p_dup_upd = _make_proposal(repo).model_copy(update={"edits": [update_desc, upd2]})
    with pytest.raises(StaleFileError):
        apply_decisions(
            p_dup_upd,
            [ReviewDecision(edit_id="e2", decision="accept"), ReviewDecision(edit_id="e3", decision="accept")],
            store,
        )
    store.close()


def test_dry_run_simulates_conflicts_and_lists_planned_files(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    store = StateStore(tmp_path / "state.db")
    proposal = _make_proposal(repo)
    store.save_proposal(proposal)

    decisions = [
        ReviewDecision(edit_id="e1", decision="accept"),
        ReviewDecision(edit_id="e2", decision="accept"),
        ReviewDecision(edit_id="e3", decision="reject"),
    ]
    res = apply_decisions(proposal, decisions, store, dry_run=True)
    assert res.dry_run is True
    assert "AGENTS.md" in res.created_files
    assert ".agents/skills/db-migrate/SKILL.md" in res.created_files
    assert not (repo / "AGENTS.md").exists()
    assert not (repo / ".agents").exists()
    assert store.get_rejections(str(repo.resolve())) == {}
    assert store.get_latest_proposal(str(repo.resolve())) is not None

    # Create conflicting skill file -> dry_run must catch it!
    existing = repo / ".agents" / "skills" / "db-migrate" / "SKILL.md"
    existing.parent.mkdir(parents=True)
    existing.write_text("existing", encoding="utf-8")
    with pytest.raises(StaleFileError, match="already exists"):
        apply_decisions(proposal, decisions, store, dry_run=True)
    store.close()


def test_apply_decisions_rejects_whitespace_rewrite_rule(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    agents = repo / "AGENTS.md"
    agents.write_text("# AGENTS.md\n\n## Rules\n- Keep rule.\n", encoding="utf-8")
    store = StateStore(tmp_path / "state.db")

    edit = ProposedEdit(
        id="e1",
        action="rewrite_rule",
        target_file="AGENTS.md",
        title="Blank rewrite",
        rationale="Bypass",
        old_text="- Keep rule.",
        new_text="   ",
        fingerprint="fp-rw",
    )
    proposal = _make_proposal(repo).model_copy(update={"edits": [edit]})
    with pytest.raises(StaleFileError, match="empty or whitespace"):
        apply_decisions(proposal, [ReviewDecision(edit_id="e1", decision="accept")], store)
    assert "- Keep rule." in agents.read_text(encoding="utf-8")
    store.close()


def test_rollback_removes_partially_created_skill_file_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    store = StateStore(tmp_path / "state.db")
    target = repo / ".agents" / "skills" / "partial" / "SKILL.md"
    edit = ProposedEdit(
        id="e1",
        action="create_skill",
        target_file=".agents/skills/partial/SKILL.md",
        title="Partial skill",
        rationale="Test rollback",
        skill_name="partial",
        skill_description="Desc",
        skill_body="Body",
        fingerprint="fp-part",
    )
    proposal = _make_proposal(repo).model_copy(update={"edits": [edit]})

    orig_write_text = Path.write_text

    def failing_write_text(self: Path, data: str, *args: object, **kwargs: object) -> int:
        if self == target:
            orig_write_text(self, "partial", encoding="utf-8")
            raise OSError("simulated disk full")
        return orig_write_text(self, data, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "write_text", failing_write_text)
    with pytest.raises(OSError, match="simulated disk full"):
        apply_decisions(proposal, [ReviewDecision(edit_id="e1", decision="accept")], store)
    assert not target.exists()
    store.close()
