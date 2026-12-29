from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from remap.applier import StaleFileError, apply_decisions
from remap.models import (
    DistilledSession,
    EvidenceQuote,
    GapFinding,
    ProposedEdit,
    ReviewDecision,
    RuleAuditFinding,
)
from remap.pipeline import (
    _trim_trace_to_tokens,
    apply_mechanical_gates,
    pack_batches,
    run_full_analysis,
    run_l2_audit,
)
from remap.repo import estimate_tokens, sha256_file
from remap.rules import parse_agents_md
from remap.store import StateStore

T = TypeVar("T", bound=BaseModel)


class FakeRunner:
    name = "fake"

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[str] = []

    def run_json(self, prompt: str, schema_cls: type[T], timeout: int = 180) -> T:
        self.calls.append(prompt)
        data = self._handler(prompt, schema_cls)
        return schema_cls.model_validate(data)


def _mk_session(sid: str, tok: int, trace: str = "USER: use uv run pytest here please") -> DistilledSession:
    return DistilledSession(
        id=sid,
        harness="antigravity",
        repo_root="/repo",
        cwd="/repo",
        mtime=100.0,
        content_hash=f"hash-{sid}",
        trace_text=trace,
        token_est=tok,
        turn_count=2,
    )


def test_pack_batches_respects_tokens_count_and_trims_oversized() -> None:
    sessions = [_mk_session(f"s{i}", 3000) for i in range(10)]
    batches = pack_batches(sessions, max_tokens=20_000, max_sessions=8)
    assert [len(b) for b in batches] == [6, 4]

    short = [_mk_session(f"m{i}", 500) for i in range(10)]
    batches2 = pack_batches(short, max_tokens=20_000, max_sessions=8)
    assert [len(b) for b in batches2] == [8, 2]

    huge = _mk_session("huge", 35_000, trace="A" * 140_000)
    batches3 = pack_batches([huge], max_tokens=20_000, max_sessions=8)
    assert len(batches3) == 1
    assert batches3[0][0].token_est == 20_000
    assert "middle trimmed" in batches3[0][0].trace_text


def test_l1_cache_survives_agents_md_edit_while_l2_invalidates(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    agents_md = repo / "AGENTS.md"
    agents_md.write_text("# AGENTS.md\n\n## Rules\n- Always run tests with uv run pytest.\n", encoding="utf-8")

    s1 = _mk_session("agy:1", 100, "USER: always run tests with uv run pytest").model_copy(update={"repo_root": str(repo)})
    s2 = _mk_session("agy:2", 100, "USER: please use uv run pytest not system python").model_copy(update={"repo_root": str(repo)})

    def handler(prompt: str, schema_cls: type[T]) -> dict[str, Any]:
        fields = set(schema_cls.model_fields)
        if "gaps" in fields:
            # Return 0 gaps for s2 to verify clean sessions are also cached!
            return {"gaps": [{"session_id": "agy:1", "summary": "use uv", "category": "command", "suggested_kind": "rule", "quote": "always run tests with uv run pytest"}]}
        if "findings" in fields:
            return {"findings": []}
        return {"edits": []}

    store = StateStore(tmp_path / "state.db")
    runner1 = FakeRunner(handler)
    p1 = run_full_analysis(repo, [s1, s2], store, runner1)
    assert p1.stats["l1_batches"] == 1
    assert p1.stats["l2_batches"] == 1

    # Second run with NO changes: 0 L1 batches, 0 L2 batches (clean s2 stays cached!)
    runner2 = FakeRunner(handler)
    p2 = run_full_analysis(repo, [s1, s2], store, runner2)
    assert p2.stats["l1_batches"] == 0
    assert p2.stats["l2_batches"] == 0

    # Edit AGENTS.md: L1 cache MUST remain valid (0 batches), L2 MUST re-run (1 batch)!
    agents_md.write_text(
        "# AGENTS.md\n\n## Rules\n- Always run tests with uv run pytest.\n- Use ruff for linting.\n",
        encoding="utf-8",
    )
    runner3 = FakeRunner(handler)
    p3 = run_full_analysis(repo, [s1, s2], store, runner3)
    assert p3.stats["l1_batches"] == 0
    assert p3.stats["l2_batches"] == 1
    store.close()


def test_dead_rule_detection_fires_at_30_sessions(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    agents_md = repo / "AGENTS.md"
    agents_md.write_text("# AGENTS.md\n\n## Rules\n- Active rule about uv pytest.\n- Forgotten legacy rule.\n", encoding="utf-8")
    rules = parse_agents_md(agents_md)
    active_rule, dead_rule = rules[0], rules[1]

    store = StateStore(tmp_path / "state.db")
    sessions = [_mk_session(f"c:{i}", 50).model_copy(update={"repo_root": str(repo)}) for i in range(30)]
    store.upsert_sessions(sessions)
    for i, s in enumerate(sessions):
        hits = (
            [RuleAuditFinding(session_id=s.id, rule_id=active_rule.rule_id, label="helped", summary="ok", quote="use uv run pytest")]
            if i == 0
            else []
        )
        store.save_l2_findings(str(repo), s.id, f"{s.content_hash}:rk:1", hits)

    dead = store.get_dead_rule_candidates(str(repo), rules, dead_threshold=30)
    assert dead == [dead_rule.rule_id]
    store.close()


def test_mechanical_gates_enforce_evidence_harm_dead_and_rejections(tmp_path: Path) -> None:
    agents_md = tmp_path / "AGENTS.md"
    agents_text = (
        "# AGENTS.md\n\n## Rules\n"
        "- Rule noncompliant only.\n"
        "- Rule harmful everywhere.\n"
        "- Rule dead thirty sessions.\n"
    )
    agents_md.write_text(agents_text, encoding="utf-8")
    rules = parse_agents_md(agents_md)
    r_nc, r_harm, r_dead = rules[0], rules[1], rules[2]

    traces = {
        "c:1": "USER: always run uv run pytest for tests",
        "c:2": "USER: please stick to uv run pytest command",
        "c:3": "USER: uv run pytest is required in this repo",
    }
    l2_stats = {
        r_nc.rule_id: {"non_compliance": {"c:1", "c:2"}},
        r_harm.rule_id: {"harm": {"c:1", "c:2"}},
    }

    raw_edits = [
        # 1. Valid add_rule (2 distinct verified quotes) -> PASS
        ProposedEdit(
            id="e1",
            action="add_rule",
            target_file="AGENTS.md",
            title="Use uv run pytest",
            rationale="Repeated",
            new_text="Always run `uv run pytest`.",
            evidence=[
                EvidenceQuote(session_id="c:1", quote="always run uv run pytest"),
                EvidenceQuote(session_id="c:2", quote="stick to uv run pytest command"),
            ],
        ),
        # 2. Paraphrased quote -> DROP (only 1 verified session left)
        ProposedEdit(
            id="e2",
            action="add_rule",
            target_file="AGENTS.md",
            title="Fake quote",
            rationale="Bad",
            new_text="Never use pip.",
            evidence=[
                EvidenceQuote(session_id="c:1", quote="always run uv run pytest"),
                EvidenceQuote(session_id="c:2", quote="this quote does not exist in trace"),
            ],
        ),
        # 3. Remove for non_compliance only -> BLOCKED
        ProposedEdit(
            id="e3",
            action="remove_rule",
            target_file="AGENTS.md",
            title="Drop noncompliant",
            rationale="Ignored",
            old_text="- Rule noncompliant only.",
            remove_reason="harm",
            evidence=[
                EvidenceQuote(session_id="c:1", quote="always run uv run pytest"),
                EvidenceQuote(session_id="c:2", quote="stick to uv run pytest command"),
            ],
        ),
        # 4. Remove for harm with 2 harm L2 sessions -> PASS
        ProposedEdit(
            id="e4",
            action="remove_rule",
            target_file="AGENTS.md",
            title="Drop harmful",
            rationale="Caused harm",
            old_text="- Rule harmful everywhere.",
            remove_reason="harm",
            evidence=[
                EvidenceQuote(session_id="c:1", quote="always run uv run pytest"),
                EvidenceQuote(session_id="c:2", quote="stick to uv run pytest command"),
            ],
        ),
        # 5. Remove dead_30 rule -> PASS
        ProposedEdit(
            id="e5",
            action="remove_rule",
            target_file="AGENTS.md",
            title="Drop dead rule",
            rationale="Unused 30+",
            old_text="- Rule dead thirty sessions.",
            remove_reason="dead_30",
        ),
    ]

    passed = apply_mechanical_gates(
        raw_edits,
        agents_text,
        rules,
        traces,
        l2_stats,
        dead_rule_ids=[r_dead.rule_id],
        rejections={},
        min_evidence=2,
        max_edits=5,
    )
    assert [e.id for e in passed] == ["e1", "e2", "e3"]
    assert [e.title for e in passed] == ["Use uv run pytest", "Drop harmful", "Drop dead rule"]

    # Reject e1 with evidence_count=2: must be filtered out with 2 sessions, allowed with 3!
    rej_map = {passed[0].fingerprint: 2}
    blocked = apply_mechanical_gates(
        [raw_edits[0]], agents_text, rules, traces, l2_stats, [], rejections=rej_map, min_evidence=2
    )
    assert blocked == []

    with_more = raw_edits[0].model_copy(
        update={
            "evidence": raw_edits[0].evidence + [EvidenceQuote(session_id="c:3", quote="uv run pytest is required")]
        }
    )
    resurfaced = apply_mechanical_gates(
        [with_more], agents_text, rules, traces, l2_stats, [], rejections=rej_map, min_evidence=2
    )
    assert len(resurfaced) == 1
    _ = GapFinding


def test_gates_block_path_traversal_and_symlinks(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    agents_dir = repo / ".agents"
    agents_dir.mkdir()
    (agents_dir / "skills").symlink_to(outside)

    traces = {
        "c:1": "USER: always run uv run pytest for tests",
        "c:2": "USER: please stick to uv run pytest command",
    }
    ev = [
        EvidenceQuote(session_id="c:1", quote="always run uv run pytest"),
        EvidenceQuote(session_id="c:2", quote="stick to uv run pytest command"),
    ]
    raw_edits = [
        ProposedEdit(
            id="x1",
            action="create_skill",
            target_file=".agents/skills/evil/SKILL.md",
            title="Traversal name",
            rationale="Attack",
            skill_name="../../evil",
            skill_description="Bad",
            skill_body="Bad body",
            evidence=ev,
        ),
        ProposedEdit(
            id="x2",
            action="update_skill_desc",
            target_file="/etc/passwd",
            title="Absolute path",
            rationale="Attack",
            skill_name="valid-name",
            skill_description="Bad",
            evidence=ev,
        ),
        ProposedEdit(
            id="x3",
            action="create_skill",
            target_file=".agents/skills/valid-name/SKILL.md",
            title="Symlinked skills dir",
            rationale="Attack",
            skill_name="valid-name",
            skill_description="Bad",
            skill_body="Body",
            evidence=ev,
        ),
    ]
    passed = apply_mechanical_gates(
        raw_edits, "", [], traces, {}, [], {}, min_evidence=2, max_edits=5, repo_root=repo
    )
    assert passed == []


def test_gates_block_compound_remove_and_strip_create_skill_old_text() -> None:
    agents_text = (
        "# AGENTS.md\n\n## Rules\n"
        "- Dead rule from long ago.\n"
        "- Live important rule.\n"
    )
    rules = [
        parse_agents_md_text_item(agents_text, 0),
        parse_agents_md_text_item(agents_text, 1),
    ]
    traces = {
        "c:1": "USER: always run uv run pytest for tests",
        "c:2": "USER: please stick to uv run pytest command",
    }
    ev = [
        EvidenceQuote(session_id="c:1", quote="always run uv run pytest"),
        EvidenceQuote(session_id="c:2", quote="stick to uv run pytest command"),
    ]
    raw_edits = [
        # Combined dead + live rule must be rejected
        ProposedEdit(
            id="r1",
            action="remove_rule",
            target_file="AGENTS.md",
            title="Compound remove",
            rationale="Sneaky",
            old_text="- Dead rule from long ago.\n- Live important rule.",
            remove_reason="dead_30",
        ),
        # create_skill must have old_text cleared
        ProposedEdit(
            id="s1",
            action="create_skill",
            target_file=".agents/skills/test-skill/SKILL.md",
            title="New skill",
            rationale="Workflow",
            skill_name="test-skill",
            skill_description="Use for testing.",
            skill_body="Run uv run pytest.",
            old_text="- Live important rule.",
            evidence=ev,
        ),
    ]
    passed = apply_mechanical_gates(
        raw_edits,
        agents_text,
        rules,
        traces,
        {},
        dead_rule_ids=[rules[0].rule_id],
        rejections={},
        min_evidence=2,
        max_edits=5,
    )
    assert len(passed) == 1
    assert passed[0].action == "create_skill"
    assert passed[0].old_text is None
    assert passed[0].id == "e1"


def parse_agents_md_text_item(text: str, idx: int) -> Any:
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".md", encoding="utf-8", delete=False) as tf:
        tf.write(text)
        tmp = Path(tf.name)
    try:
        return parse_agents_md(tmp)[idx]
    finally:
        tmp.unlink(missing_ok=True)


def test_gates_reassign_duplicate_llm_ids() -> None:
    traces = {
        "c:1": "USER: always run uv run pytest for tests",
        "c:2": "USER: please stick to uv run pytest command",
    }
    ev = [
        EvidenceQuote(session_id="c:1", quote="always run uv run pytest"),
        EvidenceQuote(session_id="c:2", quote="stick to uv run pytest command"),
    ]
    raw_edits = [
        ProposedEdit(
            id="e1",
            action="add_rule",
            target_file="AGENTS.md",
            title="First",
            rationale="One",
            new_text="Rule one.",
            evidence=ev,
        ),
        ProposedEdit(
            id="e1",
            action="add_rule",
            target_file="AGENTS.md",
            title="Second",
            rationale="Two",
            new_text="Rule two.",
            evidence=ev,
        ),
    ]
    passed = apply_mechanical_gates(raw_edits, "", [], traces, {}, [], {}, min_evidence=2)
    assert [e.id for e in passed] == ["e1", "e2"]


def test_run_full_analysis_hashes_files_before_llm_calls(tmp_path: Path) -> None:
    import pytest

    repo = tmp_path / "repo"
    repo.mkdir()
    agents_md = repo / "AGENTS.md"
    agents_md.write_text("# AGENTS.md\n\n## Rules\n- Original rule.\n", encoding="utf-8")
    initial_hash = sha256_file(agents_md)

    s1 = _mk_session("agy:1", 100, "USER: always run tests with uv run pytest").model_copy(update={"repo_root": str(repo)})
    s2 = _mk_session("agy:2", 100, "USER: please use uv run pytest not system python").model_copy(update={"repo_root": str(repo)})

    def handler(prompt: str, schema_cls: type[T]) -> dict[str, Any]:
        fields = set(schema_cls.model_fields)
        if "gaps" in fields:
            # Simulate user editing AGENTS.md while LLM analysis is running
            agents_md.write_text("# AGENTS.md\n\n## Rules\n- Original rule.\n- Edited mid-run!\n", encoding="utf-8")
            return {
                "gaps": [
                    {
                        "session_id": "agy:1",
                        "summary": "use uv",
                        "category": "command",
                        "suggested_kind": "rule",
                        "quote": "always run tests with uv run pytest",
                    }
                ]
            }
        if "findings" in fields:
            return {"findings": []}
        return {
            "edits": [
                {
                    "id": "e1",
                    "action": "add_rule",
                    "target_file": "AGENTS.md",
                    "title": "Use uv",
                    "rationale": "Repeated",
                    "new_text": "Use uv run pytest.",
                    "evidence": [
                        {"session_id": "agy:1", "quote": "always run tests with uv run pytest"},
                        {"session_id": "agy:2", "quote": "please use uv run pytest"},
                    ],
                }
            ]
        }

    store = StateStore(tmp_path / "state.db")
    proposal = run_full_analysis(repo, [s1, s2], store, FakeRunner(handler))
    assert proposal.base_sha256 == initial_hash
    with pytest.raises(StaleFileError):
        apply_decisions(proposal, [ReviewDecision(edit_id="e1", decision="accept")], store)
    store.close()


def test_l2_respects_small_max_batch_tokens_and_utf8_trim_cyrillic(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    agents_md = repo / "AGENTS.md"
    agents_md.write_text("# AGENTS.md\n\n## Rules\n- Rule one.\n", encoding="utf-8")
    rules = parse_agents_md(agents_md)

    # 3 sessions * 900 tokens = 2700 tokens; with max_batch_tokens=2000 (eff <= 1400), MUST NOT lump into 1 batch
    sessions = [_mk_session(f"ru:{i}", 900, trace="Привет мир " * 200).model_copy(update={"repo_root": str(repo)}) for i in range(3)]
    store = StateStore(tmp_path / "state.db")
    store.upsert_sessions(sessions)
    runner = FakeRunner(lambda p, sc: {"findings": []})
    batches_n = run_l2_audit(str(repo), sessions, rules, [], store, runner, max_batch_tokens=2000, max_batch_sessions=8)
    assert batches_n == 3
    store.close()

    # Cyrillic UTF-8 trimming must satisfy estimate_tokens(trimmed) <= max_tokens
    cyrillic = "Тестовая строка на русском языке для проверки обрезки байтов. " * 200
    trimmed = _trim_trace_to_tokens(cyrillic, max_tokens=500)
    assert "middle trimmed" in trimmed
    assert estimate_tokens(trimmed) <= 500


def test_gates_block_whitespace_or_compound_rewrite_rule() -> None:
    agents_text = "# AGENTS.md\n\n## Rules\n- First live rule.\n- Second live rule.\n"
    rules = [
        parse_agents_md_text_item(agents_text, 0),
        parse_agents_md_text_item(agents_text, 1),
    ]
    traces = {
        "c:1": "USER: always run uv run pytest for tests",
        "c:2": "USER: please stick to uv run pytest command",
    }
    ev = [
        EvidenceQuote(session_id="c:1", quote="always run uv run pytest"),
        EvidenceQuote(session_id="c:2", quote="stick to uv run pytest command"),
    ]
    raw_edits = [
        ProposedEdit(
            id="e1",
            action="rewrite_rule",
            target_file="AGENTS.md",
            title="Blank rewrite",
            rationale="Bypass delete",
            old_text="- First live rule.",
            new_text="   ",
            evidence=ev,
        ),
        ProposedEdit(
            id="e2",
            action="rewrite_rule",
            target_file="AGENTS.md",
            title="Compound rewrite",
            rationale="Bypass multi delete",
            old_text="- First live rule.\n- Second live rule.",
            new_text="- Replaced.",
            evidence=ev,
        ),
        ProposedEdit(
            id="e3",
            action="rewrite_rule",
            target_file="AGENTS.md",
            title="Valid single rewrite",
            rationale="Clarify",
            old_text="- First live rule.",
            new_text="- First live rule (clarified).",
            evidence=ev,
        ),
    ]
    passed = apply_mechanical_gates(raw_edits, agents_text, rules, traces, {}, [], {}, min_evidence=2)
    assert [e.title for e in passed] == ["Valid single rewrite"]


def test_run_full_analysis_blocks_symlinked_agents_md(tmp_path: Path) -> None:
    import pytest

    from remap.repo import UnsafeRepoPathError

    repo = tmp_path / "repo"
    repo.mkdir()
    secret_file = tmp_path / "external_secret.txt"
    secret_file.write_text("TOP SECRET CONTENT", encoding="utf-8")
    (repo / "AGENTS.md").symlink_to(secret_file)

    s1 = _mk_session("agy:1", 50).model_copy(update={"repo_root": str(repo)})
    store = StateStore(tmp_path / "state.db")
    runner = FakeRunner(lambda p, sc: {"gaps": []})
    with pytest.raises(UnsafeRepoPathError, match="symbolic link"):
        run_full_analysis(repo, [s1], store, runner)
    assert runner.calls == []
    store.close()


def test_harm_remove_requires_intersection_with_evidence_sessions() -> None:
    agents_text = "# AGENTS.md\n\n## Rules\n- Harmful rule here.\n"
    rules = [parse_agents_md_text_item(agents_text, 0)]
    traces = {
        "c:1": "USER: rule caused failure one here",
        "c:2": "USER: rule caused failure two here",
        "c:3": "USER: unrelated session three text",
        "c:4": "USER: unrelated session four text",
    }
    l2_stats = {rules[0].rule_id: {"harm": {"c:1", "c:2"}}}

    unrelated_edit = ProposedEdit(
        id="e1",
        action="remove_rule",
        target_file="AGENTS.md",
        title="Drop with unrelated quotes",
        rationale="Harm",
        old_text="- Harmful rule here.",
        remove_reason="harm",
        evidence=[
            EvidenceQuote(session_id="c:3", quote="unrelated session three text"),
            EvidenceQuote(session_id="c:4", quote="unrelated session four text"),
        ],
    )
    assert apply_mechanical_gates([unrelated_edit], agents_text, rules, traces, l2_stats, [], {}, min_evidence=2) == []

    matching_edit = unrelated_edit.model_copy(
        update={
            "evidence": [
                EvidenceQuote(session_id="c:1", quote="rule caused failure one here"),
                EvidenceQuote(session_id="c:2", quote="rule caused failure two here"),
            ]
        }
    )
    passed = apply_mechanical_gates([matching_edit], agents_text, rules, traces, l2_stats, [], {}, min_evidence=2)
    assert len(passed) == 1
