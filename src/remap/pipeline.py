from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from pydantic import BaseModel, Field

from remap.distill import verify_quote
from remap.hygiene import run_l0_hygiene
from remap.llm import LLMRunner
from remap.models import (
    PROMPT_VERSION,
    SELF_SENTINEL,
    DistilledSession,
    EvidenceQuote,
    GapFinding,
    Proposal,
    ProposedEdit,
    RuleAuditFinding,
    RuleItem,
    SkillItem,
)
from remap.repo import (
    check_safe_agents_md,
    estimate_tokens,
    is_valid_skill_name,
    normalize_ws,
    resolve_safe_skill_path,
    sha256_file,
)
from remap.rules import compute_rules_hash, parse_agents_md, parse_skills
from remap.store import StateStore


class _L1BatchOutput(BaseModel):
    gaps: list[GapFinding] = Field(default_factory=list)


class _L2BatchOutput(BaseModel):
    findings: list[RuleAuditFinding] = Field(default_factory=list)


class _ReduceOutput(BaseModel):
    edits: list[ProposedEdit] = Field(default_factory=list)


def _trim_trace_to_tokens(trace: str, max_tokens: int) -> str:
    marker = "\n... [middle trimmed for batch limit] ...\n"
    max_bytes = max(200, max_tokens * 4)
    raw = trace.encode("utf-8")
    if len(raw) <= max_bytes:
        return trace
    marker_bytes = len(marker.encode("utf-8"))
    avail = max(80, max_bytes - marker_bytes)
    head_bytes = avail * 2 // 3
    tail_bytes = avail - head_bytes
    head = raw[:head_bytes].decode("utf-8", errors="ignore").rstrip()
    tail = raw[-tail_bytes:].decode("utf-8", errors="ignore").lstrip()
    return f"{head}{marker}{tail}"


def pack_batches(
    sessions: list[DistilledSession],
    max_tokens: int = 20_000,
    max_sessions: int = 8,
) -> list[list[DistilledSession]]:
    """Greedy newest-first dynamic batch packer bounded by token budget and session count."""
    if not sessions:
        return []
    batches: list[list[DistilledSession]] = []
    current: list[DistilledSession] = []
    current_tokens = 0

    for s in sessions:
        if s.token_est > max_tokens:
            if current:
                batches.append(current)
                current = []
                current_tokens = 0
            trimmed_trace = _trim_trace_to_tokens(s.trace_text, max_tokens)
            trimmed = s.model_copy(
                update={
                    "trace_text": trimmed_trace,
                    "token_est": min(max_tokens, estimate_tokens(trimmed_trace)),
                }
            )
            batches.append([trimmed])
            continue

        if current and (current_tokens + s.token_est > max_tokens or len(current) >= max_sessions):
            batches.append(current)
            current = []
            current_tokens = 0

        current.append(s)
        current_tokens += s.token_est

    if current:
        batches.append(current)
    return batches


def _build_l1_prompt(batch: list[DistilledSession]) -> str:
    blocks = []
    for s in batch:
        blocks.append(f"=== SESSION {s.id} ===\n{s.trace_text}\n=== END {s.id} ===")
    joined = "\n\n".join(blocks)
    return f"""{SELF_SENTINEL}
You are analyzing compressed coding-agent session transcripts for ONE repository.
Identify ONLY concrete, reusable gaps where the agent stumbled, needed user correction, used the wrong command/convention, or hit repeated tool failures.

Rules:
- Ignore one-off typos or purely task-specific chatter.
- Every finding MUST include an exact VERBATIM `quote` copied straight from the corresponding `USER:`, `ASSISTANT:`, or `[tool]` line of that session (min 12 chars). Do NOT paraphrase quotes.
- Return ONLY valid JSON matching:
  {{"gaps": [{{"session_id": "...", "summary": "...", "category": "command|convention|architecture|pitfall|workflow", "suggested_kind": "rule|skill", "quote": "..."}}]}}
- If a session has no reusable gaps, omit it. Empty list `{{"gaps": []}}` is valid.

Sessions:
{joined}
"""


def _build_l2_prompt(
    batch: list[DistilledSession],
    rules: list[RuleItem],
    skills: list[SkillItem],
) -> str:
    rules_block = "\n".join(f"- [{r.rule_id}] {normalize_ws(r.text)}" for r in rules) or "(none)"
    skills_block = "\n".join(f"- {s.name}: {normalize_ws(s.description)}" for s in skills) or "(none)"
    blocks = [f"=== SESSION {s.id} ===\n{s.trace_text}\n=== END {s.id} ===" for s in batch]
    joined = "\n\n".join(blocks)
    return f"""{SELF_SENTINEL}
You are auditing existing repository instructions (`AGENTS.md` rules and skills) against real session transcripts.

Current AGENTS.md rules:
{rules_block}

Current repo skills:
{skills_block}

Labels:
- `helped`: rule was clearly followed and useful.
- `non_compliance`: agent ignored/violated the rule (argue for reinforcing, NOT deleting).
- `harm`: following the rule clearly caused an error or wasted work (supports rewriting/removing).
- `skill_missed`: session needed knowledge covered by an existing skill (put its name in `skill_name`, leave `rule_id` as empty string or skill name).

Rules:
- Every finding MUST copy an exact VERBATIM `quote` from the session trace (min 12 chars).
- Only cite `rule_id` values listed above (or skill name for `skill_missed`).
- Return ONLY valid JSON matching:
  {{"findings": [{{"session_id": "...", "rule_id": "...", "label": "helped|non_compliance|harm|skill_missed", "summary": "...", "quote": "...", "skill_name": null}}]}}
- If no rule/skill clearly mattered in a session, emit nothing for it.

Sessions:
{joined}
"""


def _build_reduce_prompt(
    repo_root: str,
    agents_md_text: str,
    rules: list[RuleItem],
    skills: list[SkillItem],
    l1_gaps: list[GapFinding],
    l2_stats: dict[str, dict[str, set[str]]],
    l2_findings: list[RuleAuditFinding],
    dead_rule_ids: list[str],
    rejections: dict[str, int],
    budget_tokens: int,
    max_edits: int,
    min_evidence: int,
) -> str:
    mem_block = agents_md_text.strip() if agents_md_text.strip() else "<EMPTY — COLD START: propose starter rules only from corroborated gaps>"
    skills_block = "\n".join(f"- {s.name} ({s.path}): {s.description}" for s in skills) or "(none)"

    gaps_payload = [g.model_dump() for g in l1_gaps]
    stats_lines = []
    for r in rules:
        rs = l2_stats.get(r.rule_id, {})
        h = len(rs.get("helped", set()))
        nc = len(rs.get("non_compliance", set()))
        hm = len(rs.get("harm", set()))
        dead_flag = " [DEAD_30+]" if r.rule_id in dead_rule_ids else ""
        stats_lines.append(f"- [{r.rule_id}] helped={h} non_compliance={nc} harm={hm}{dead_flag}: {normalize_ws(r.text)[:160]}")
    stats_block = "\n".join(stats_lines) or "(none)"

    l2_quotes = [f.model_dump() for f in l2_findings if f.label in ("harm", "non_compliance", "skill_missed")]
    rej_block = ", ".join(f"{fp}(n={cnt})" for fp, cnt in rejections.items()) or "(none)"

    return f"""{SELF_SENTINEL}
Synthesize minimal, high-signal edits to `{repo_root}/AGENTS.md` and `{repo_root}/.agents/skills/<name>/SKILL.md`.

Constraints:
- Max {max_edits} edits total. Always-loaded token budget: {budget_tokens}.
- Write concise, actionable Russian or English rules matching the repo's language.
- Every `add_rule`, `rewrite_rule`, `create_skill`, `update_skill_desc` MUST include verbatim `evidence` quotes from at least {min_evidence} DISTINCT `session_id`s from the provided L1 gaps or L2 findings.
- `remove_rule`: ONLY allowed when `remove_reason="harm"` (>= {min_evidence} distinct harm sessions in L2) OR `remove_reason="dead_30"` (rule is marked `[DEAD_30+]`). NEVER remove a rule for `non_compliance` alone.
- For `rewrite_rule` and `remove_rule`, `old_text` MUST match the exact substring in current AGENTS.md.
- Narrow multi-step procedures should use `create_skill` (short always-loaded `skill_description`, detailed `skill_body`).
- Do NOT repeat previously rejected fingerprints unless strictly more distinct sessions exist: {rej_block}

Current AGENTS.md:
```markdown
{mem_block}
```

Current skills:
{skills_block}

L2 rule audit summary:
{stats_block}

Verified L1 gaps (from real sessions):
{json.dumps(gaps_payload, ensure_ascii=False, indent=1)}

Verified L2 negative/missed-skill evidence:
{json.dumps(l2_quotes, ensure_ascii=False, indent=1)}

Return ONLY valid JSON matching:
{{
  "edits": [
    {{
      "id": "e1",
      "action": "add_rule|rewrite_rule|remove_rule|create_skill|update_skill_desc",
      "target_file": "AGENTS.md or .agents/skills/<name>/SKILL.md",
      "title": "Short title",
      "rationale": "Why this edit helps",
      "old_text": null,
      "new_text": null,
      "skill_name": null,
      "skill_description": null,
      "skill_body": null,
      "remove_reason": null,
      "evidence": [{{"session_id": "...", "quote": "..."}}]
    }}
  ]
}}
"""


def make_edit_fingerprint(edit: ProposedEdit) -> str:
    anchor = normalize_ws(edit.old_text or edit.new_text or edit.skill_name or edit.title).lower()
    raw = f"{edit.action}:{edit.target_file}:{anchor}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _compute_token_delta(edit: ProposedEdit) -> int:
    if edit.action == "add_rule":
        return estimate_tokens(edit.new_text or "")
    if edit.action == "rewrite_rule":
        return estimate_tokens(edit.new_text or "") - estimate_tokens(edit.old_text or "")
    if edit.action == "remove_rule":
        return -estimate_tokens(edit.old_text or "")
    if edit.action == "create_skill":
        desc_tok = estimate_tokens(edit.skill_description or "")
        removed_tok = estimate_tokens(edit.old_text or "")
        return desc_tok - removed_tok
    if edit.action == "update_skill_desc":
        return estimate_tokens(edit.skill_description or "") - estimate_tokens(edit.old_text or "")
    return 0


def apply_mechanical_gates(
    raw_edits: list[ProposedEdit],
    agents_md_text: str,
    rules: list[RuleItem],
    session_traces: dict[str, str],
    l2_stats: dict[str, dict[str, set[str]]],
    dead_rule_ids: list[str],
    rejections: dict[str, int],
    min_evidence: int = 2,
    max_edits: int = 5,
    repo_root: Path | None = None,
) -> list[ProposedEdit]:
    """Enforce non-negotiable evidence, uniqueness, harm/dead removal, and rejection gates."""
    accepted: list[ProposedEdit] = []
    dead_set = set(dead_rule_ids)
    # Precompute harm counts by matching rule text fragment
    harm_sessions_by_rule = {
        rid: data.get("harm", set()) for rid, data in l2_stats.items()
    }

    for edit in raw_edits:
        if len(accepted) >= max_edits:
            break

        # 1. Verify every evidence quote against the actual distilled trace
        verified_ev: list[EvidenceQuote] = []
        seen_ev: set[tuple[str, str]] = set()
        for ev in edit.evidence:
            trace = session_traces.get(ev.session_id)
            if not trace:
                continue
            if not verify_quote(ev.quote, trace):
                continue
            key = (ev.session_id, normalize_ws(ev.quote).lower())
            if key not in seen_ev:
                seen_ev.add(key)
                verified_ev.append(ev)

        distinct_sessions = {ev.session_id for ev in verified_ev}

        # 2. Action-specific safety gates
        if edit.action == "remove_rule":
            if not edit.old_text or agents_md_text.count(edit.old_text) != 1:
                continue
            norm_old = normalize_ws(edit.old_text)
            matched_rules = [r for r in rules if normalize_ws(r.text) == norm_old]
            if len(matched_rules) != 1:
                continue
            matched_rule = matched_rules[0]
            if edit.remove_reason == "dead_30":
                if matched_rule.rule_id not in dead_set:
                    continue
            elif edit.remove_reason == "harm":
                harm_sids = harm_sessions_by_rule.get(matched_rule.rule_id, set())
                if len(distinct_sessions & harm_sids) < min_evidence:
                    continue
            else:
                # Non-compliance or missing reason never justifies deletion
                continue
            edit.target_file = "AGENTS.md"

        elif edit.action == "rewrite_rule":
            if not edit.old_text or not edit.new_text or not edit.new_text.strip():
                continue
            if agents_md_text.count(edit.old_text) != 1:
                continue
            norm_old = normalize_ws(edit.old_text)
            matched_rules = [r for r in rules if normalize_ws(r.text) == norm_old]
            if len(matched_rules) != 1:
                continue
            if len(distinct_sessions) < min_evidence:
                continue
            edit.target_file = "AGENTS.md"

        elif edit.action == "add_rule":
            if not edit.new_text or not edit.new_text.strip():
                continue
            if len(distinct_sessions) < min_evidence:
                continue
            edit.target_file = "AGENTS.md"

        elif edit.action == "create_skill":
            if not edit.skill_name or not edit.skill_description or not edit.skill_body:
                continue
            if not is_valid_skill_name(edit.skill_name):
                continue
            if len(distinct_sessions) < min_evidence:
                continue
            clean_name = edit.skill_name.strip()
            if repo_root is not None:
                try:
                    resolve_safe_skill_path(repo_root, skill_name=clean_name)
                except ValueError:
                    continue
            edit.skill_name = clean_name
            edit.target_file = f".agents/skills/{clean_name}/SKILL.md"
            edit.old_text = None

        elif edit.action == "update_skill_desc":
            if not edit.skill_description:
                continue
            if len(distinct_sessions) < min_evidence:
                continue
            raw_target = (edit.target_file or "").strip()
            name: str | None = None
            if raw_target:
                if "\\" in raw_target:
                    continue
                rel = Path(raw_target)
                if (
                    rel.is_absolute()
                    or ".." in rel.parts
                    or len(rel.parts) != 4
                    or rel.parts[0] != ".agents"
                    or rel.parts[1] != "skills"
                    or rel.parts[3] != "SKILL.md"
                    or not is_valid_skill_name(rel.parts[2])
                ):
                    continue
                name = rel.parts[2]
                if edit.skill_name and edit.skill_name.strip() != name:
                    continue
            elif is_valid_skill_name(edit.skill_name):
                name = edit.skill_name.strip()
            else:
                continue

            normalized_target = f".agents/skills/{name}/SKILL.md"
            if repo_root is not None:
                try:
                    resolve_safe_skill_path(repo_root, target_file=normalized_target)
                except ValueError:
                    continue
            edit.skill_name = name
            edit.target_file = normalized_target

        # 3. Remembered rejections gate
        fp = make_edit_fingerprint(edit)
        prev_cnt = rejections.get(fp)
        ev_count = max(len(distinct_sessions), 1 if edit.remove_reason == "dead_30" else 0)
        if prev_cnt is not None and ev_count <= prev_cnt:
            continue

        edit.id = f"e{len(accepted) + 1}"
        edit.evidence = verified_ev
        edit.fingerprint = fp
        edit.token_delta = _compute_token_delta(edit)
        accepted.append(edit)

    return accepted


def run_l1_map(
    repo_root: str,
    sessions: list[DistilledSession],
    store: StateStore,
    runner: LLMRunner,
    max_batch_tokens: int = 20_000,
    max_batch_sessions: int = 8,
) -> int:
    """Run L1 Gap Mining only on sessions not yet analyzed (cache independent of AGENTS.md)."""
    cached = store.get_cached_l1_hashes(repo_root, PROMPT_VERSION)
    pending = [s for s in sessions if cached.get(s.id) != s.content_hash]
    if not pending:
        return 0

    batches = pack_batches(pending, max_tokens=max_batch_tokens, max_sessions=max_batch_sessions)
    for batch in batches:
        prompt = _build_l1_prompt(batch)
        out = runner.run_json(prompt, _L1BatchOutput)
        by_session: dict[str, list[GapFinding]] = {s.id: [] for s in batch}
        traces = {s.id: s.trace_text for s in batch}
        for gap in out.gaps:
            trace = traces.get(gap.session_id)
            if trace is None:
                continue
            if not verify_quote(gap.quote, trace):
                continue
            by_session[gap.session_id].append(gap)
        for s in batch:
            store.save_l1_findings(repo_root, s.id, s.content_hash, PROMPT_VERSION, by_session[s.id])
    return len(batches)


def run_l2_audit(
    repo_root: str,
    sessions: list[DistilledSession],
    rules: list[RuleItem],
    skills: list[SkillItem],
    store: StateStore,
    runner: LLMRunner,
    max_batch_tokens: int = 20_000,
    max_batch_sessions: int = 8,
) -> int:
    """Run L2 Rule Audit only when AGENTS.md rules or skills exist."""
    if not rules and not skills:
        return 0
    rules_hash = compute_rules_hash(rules, skills)
    cached = store.get_cached_l2_keys(repo_root)
    pending = [
        s for s in sessions if cached.get(s.id) != f"{s.content_hash}:{rules_hash}:{PROMPT_VERSION}"
    ]
    if not pending:
        return 0

    rules_overhead = sum(r.token_est for r in rules) + sum(s.desc_tokens for s in skills) + 600
    min_floor = min(max_batch_tokens, 1000)
    eff_max_tokens = min(max_batch_tokens, max(min_floor, max_batch_tokens - rules_overhead))
    valid_rule_ids = {r.rule_id for r in rules}
    valid_skill_names = {s.name for s in skills}

    batches = pack_batches(pending, max_tokens=eff_max_tokens, max_sessions=max_batch_sessions)
    for batch in batches:
        prompt = _build_l2_prompt(batch, rules, skills)
        out = runner.run_json(prompt, _L2BatchOutput)
        by_session: dict[str, list[RuleAuditFinding]] = {s.id: [] for s in batch}
        traces = {s.id: s.trace_text for s in batch}
        for item in out.findings:
            trace = traces.get(item.session_id)
            if trace is None:
                continue
            if item.label == "skill_missed":
                sname = item.skill_name or item.rule_id
                if sname not in valid_skill_names:
                    continue
                item.skill_name = sname
            elif item.rule_id not in valid_rule_ids:
                continue
            if not verify_quote(item.quote, trace):
                continue
            by_session[item.session_id].append(item)
        for s in batch:
            l2_key = f"{s.content_hash}:{rules_hash}:{PROMPT_VERSION}"
            store.save_l2_findings(repo_root, s.id, l2_key, by_session[s.id])
    return len(batches)


def run_full_analysis(
    repo_root: Path,
    sessions: list[DistilledSession],
    store: StateStore,
    runner: LLMRunner,
    budget_tokens: int = 5000,
    max_batch_tokens: int = 20_000,
    max_batch_sessions: int = 8,
    max_edits: int = 5,
    min_evidence: int = 2,
    dead_threshold: int = 30,
) -> Proposal:
    resolved_root = repo_root.resolve()
    repo_str = str(resolved_root)
    store.upsert_sessions(sessions)

    agents_md_path = resolved_root / "AGENTS.md"
    check_safe_agents_md(agents_md_path)
    if agents_md_path.is_file():
        agents_raw = agents_md_path.read_bytes()
        base_sha256 = hashlib.sha256(agents_raw).hexdigest()
        agents_md_text = agents_raw.decode("utf-8", errors="replace")
    else:
        base_sha256 = ""
        agents_md_text = ""
    rules = parse_agents_md(agents_md_path)
    skills = parse_skills(resolved_root)
    skill_hashes = {s.path: sha256_file(resolved_root / s.path) for s in skills}
    l0 = run_l0_hygiene(resolved_root, sessions, budget_tokens=budget_tokens)

    # Pass 1A: L1 Gap Mining (independent cache)
    l1_batches = run_l1_map(
        repo_str,
        sessions,
        store,
        runner,
        max_batch_tokens=max_batch_tokens,
        max_batch_sessions=max_batch_sessions,
    )

    # Pass 1B: L2 Rule Audit (skipped on empty AGENTS.md/skills)
    l2_batches = run_l2_audit(
        repo_str,
        sessions,
        rules,
        skills,
        store,
        runner,
        max_batch_tokens=max_batch_tokens,
        max_batch_sessions=max_batch_sessions,
    )

    l1_gaps = store.get_l1_findings(repo_str)
    l2_findings = store.get_l2_findings(repo_str)
    l2_stats = store.get_l2_rule_stats(repo_str)
    dead_rule_ids = store.get_dead_rule_candidates(repo_str, rules, dead_threshold=dead_threshold)
    rejections = store.get_rejections(repo_str)
    session_traces = store.get_session_traces(repo_str)

    # Skip Pass 2 if there is literally nothing to synthesize
    raw_edits: list[ProposedEdit] = []
    if l1_gaps or l2_findings or dead_rule_ids:
        reduce_prompt = _build_reduce_prompt(
            repo_root=repo_str,
            agents_md_text=agents_md_text,
            rules=rules,
            skills=skills,
            l1_gaps=l1_gaps,
            l2_stats=l2_stats,
            l2_findings=l2_findings,
            dead_rule_ids=dead_rule_ids,
            rejections=rejections,
            budget_tokens=budget_tokens,
            max_edits=max_edits,
            min_evidence=min_evidence,
        )
        reduce_out = runner.run_json(reduce_prompt, _ReduceOutput)
        raw_edits = reduce_out.edits

    gated_edits = apply_mechanical_gates(
        raw_edits=raw_edits,
        agents_md_text=agents_md_text,
        rules=rules,
        session_traces=session_traces,
        l2_stats=l2_stats,
        dead_rule_ids=dead_rule_ids,
        rejections=rejections,
        min_evidence=min_evidence,
        max_edits=max_edits,
        repo_root=resolved_root,
    )

    proposal = Proposal(
        repo_root=repo_str,
        created_at=time.time(),
        base_sha256=base_sha256,
        skill_hashes=skill_hashes,
        l0=l0,
        edits=gated_edits,
        dead_rule_ids=dead_rule_ids,
        stats={
            "sessions": len(sessions),
            "l1_batches": l1_batches,
            "l2_batches": l2_batches,
            "l1_gaps": len(l1_gaps),
            "l2_findings": len(l2_findings),
            "raw_edits": len(raw_edits),
            "gated_edits": len(gated_edits),
            "dead_rules": len(dead_rule_ids),
        },
        uncorroborated_gaps=l1_gaps[:20] if not gated_edits else [],
    )
    store.save_proposal(proposal)
    store.record_run(
        repo_str,
        sessions_n=len(sessions),
        l1_batches=l1_batches,
        l2_batches=l2_batches,
        proposals_n=len(gated_edits),
    )
    return proposal
