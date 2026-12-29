from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SELF_SENTINEL = "<!-- REMAP_SELF_ANALYSIS_V1 -->"
PROMPT_VERSION = 1

EditAction = Literal[
    "add_rule",
    "rewrite_rule",
    "remove_rule",
    "create_skill",
    "update_skill_desc",
]


class RawTurn(BaseModel):
    role: Literal["user", "assistant", "tool"]
    text: str = ""
    tool_name: str | None = None
    tool_input: str | None = None
    tool_ok: bool | None = None


class DiscoveredSession(BaseModel):
    id: str
    harness: Literal["codex", "antigravity"]
    repo_root: str
    cwd: str
    path: str
    mtime: float
    match_tier: int
    is_interactive: bool = True
    turns: list[RawTurn] = Field(default_factory=list)
    recorded_remote: str | None = None
    referenced_paths: list[str] = Field(default_factory=list)


class DistilledSession(BaseModel):
    id: str
    harness: str
    repo_root: str
    cwd: str
    mtime: float
    content_hash: str
    trace_text: str
    token_est: int
    turn_count: int
    tool_errors: list[str] = Field(default_factory=list)
    is_interactive: bool = True


class RuleItem(BaseModel):
    rule_id: str
    text: str
    start_line: int
    end_line: int
    section: str
    token_est: int


class SkillItem(BaseModel):
    name: str
    description: str
    path: str
    desc_tokens: int
    body_tokens: int


class L0Report(BaseModel):
    repo_root: str
    agents_md_exists: bool
    agents_md_tokens: int
    skill_desc_tokens: int
    always_loaded_tokens: int
    budget_tokens: int
    rule_count: int
    skill_count: int
    broken_paths: list[str] = Field(default_factory=list)
    duplicate_rules: list[tuple[str, str]] = Field(default_factory=list)
    top_tool_errors: list[tuple[str, int]] = Field(default_factory=list)
    total_sessions: int = 0


class GapFinding(BaseModel):
    session_id: str
    summary: str
    category: Literal["command", "convention", "architecture", "pitfall", "workflow"] = "workflow"
    suggested_kind: Literal["rule", "skill"] = "rule"
    quote: str


class RuleAuditFinding(BaseModel):
    session_id: str
    rule_id: str
    label: Literal["helped", "non_compliance", "harm", "skill_missed"]
    summary: str
    quote: str
    skill_name: str | None = None


class EvidenceQuote(BaseModel):
    session_id: str
    quote: str


class ProposedEdit(BaseModel):
    id: str
    action: EditAction
    target_file: str
    title: str
    rationale: str
    old_text: str | None = None
    new_text: str | None = None
    skill_name: str | None = None
    skill_description: str | None = None
    skill_body: str | None = None
    remove_reason: Literal["harm", "dead_30"] | None = None
    evidence: list[EvidenceQuote] = Field(default_factory=list)
    token_delta: int = 0
    fingerprint: str = ""


class Proposal(BaseModel):
    id: int | None = None
    repo_root: str
    created_at: float
    base_sha256: str
    skill_hashes: dict[str, str] = Field(default_factory=dict)
    l0: L0Report
    edits: list[ProposedEdit] = Field(default_factory=list)
    dead_rule_ids: list[str] = Field(default_factory=list)
    stats: dict[str, int] = Field(default_factory=dict)
    uncorroborated_gaps: list[GapFinding] = Field(default_factory=list)


class ReviewDecision(BaseModel):
    edit_id: str
    decision: Literal["accept", "reject"]
    reason: str | None = None


class ApplyResult(BaseModel):
    applied_ids: list[str] = Field(default_factory=list)
    rejected_ids: list[str] = Field(default_factory=list)
    modified_files: list[str] = Field(default_factory=list)
    created_files: list[str] = Field(default_factory=list)
    backup_dir: str | None = None
    dry_run: bool = False
