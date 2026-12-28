from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from remap.models import (
    DistilledSession,
    EvidenceQuote,
    GapFinding,
    ProposedEdit,
    RuleAuditFinding,
)
from remap.pipeline import (
    apply_mechanical_gates,
    pack_batches,
    run_full_analysis,
)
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
    assert [e.id for e in passed] == ["e1", "e4", "e5"]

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
