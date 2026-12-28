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
