from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Self

from remap.models import (
    DistilledSession,
    GapFinding,
    Proposal,
    RuleAuditFinding,
    RuleItem,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    repo_root TEXT NOT NULL,
    harness TEXT NOT NULL,
    cwd TEXT NOT NULL,
    mtime REAL NOT NULL,
    content_hash TEXT NOT NULL,
    trace_text TEXT NOT NULL,
    token_est INTEGER NOT NULL,
    tool_errors_json TEXT NOT NULL DEFAULT '[]',
    is_interactive INTEGER NOT NULL DEFAULT 1,
    l1_analyzed_hash TEXT,
    l1_prompt_ver INTEGER,
    l2_analyzed_key TEXT
);
CREATE INDEX IF NOT EXISTS idx_sessions_repo ON sessions(repo_root);

CREATE TABLE IF NOT EXISTS findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_root TEXT NOT NULL,
    session_id TEXT NOT NULL,
    phase TEXT NOT NULL,       -- 'L1' | 'L2'
    kind TEXT NOT NULL,        -- L1: 'gap'; L2: 'helped'|'non_compliance'|'harm'|'skill_missed'
    category TEXT,
    suggested_kind TEXT,
    rule_id TEXT,
    skill_name TEXT,
    summary TEXT NOT NULL,
    quote TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_findings_repo_phase ON findings(repo_root, phase);
CREATE INDEX IF NOT EXISTS idx_findings_session ON findings(session_id, phase);

CREATE TABLE IF NOT EXISTS proposals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_root TEXT NOT NULL,
    created_at REAL NOT NULL,
    payload_json TEXT NOT NULL,
    applied_at REAL
);
CREATE INDEX IF NOT EXISTS idx_proposals_repo ON proposals(repo_root, id DESC);

CREATE TABLE IF NOT EXISTS rejections (
    repo_root TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    evidence_count INTEGER NOT NULL,
    reason TEXT,
    created_at REAL NOT NULL,
    PRIMARY KEY (repo_root, fingerprint)
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_root TEXT NOT NULL,
    ts REAL NOT NULL,
    sessions_n INTEGER NOT NULL,
    l1_batches INTEGER NOT NULL DEFAULT 0,
    l2_batches INTEGER NOT NULL DEFAULT 0,
    proposals_n INTEGER NOT NULL DEFAULT 0
);
"""


def default_db_path() -> Path:
    env_db = os.environ.get("REMAP_DB")
    if env_db:
        return Path(env_db).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else Path("~/.local/share").expanduser()
    return base / "remap" / "state.db"


class StateStore:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = (db_path or default_db_path()).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.db_path.parent, 0o700)
        except OSError:
            pass
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def upsert_sessions(self, sessions: list[DistilledSession]) -> None:
        rows = [
            (
                s.id,
                s.repo_root,
                s.harness,
                s.cwd,
                s.mtime,
                s.content_hash,
                s.trace_text,
                s.token_est,
                json.dumps(s.tool_errors, ensure_ascii=False),
                1 if s.is_interactive else 0,
            )
            for s in sessions
        ]
        self._conn.executemany(
            """
            INSERT INTO sessions (
                id, repo_root, harness, cwd, mtime, content_hash,
                trace_text, token_est, tool_errors_json, is_interactive
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                repo_root = excluded.repo_root,
                harness = excluded.harness,
                cwd = excluded.cwd,
                mtime = excluded.mtime,
                content_hash = excluded.content_hash,
                trace_text = excluded.trace_text,
                token_est = excluded.token_est,
                tool_errors_json = excluded.tool_errors_json,
                is_interactive = excluded.is_interactive
            """,
            rows,
        )
        self._conn.commit()

    def get_session_traces(self, repo_root: str) -> dict[str, str]:
        cur = self._conn.execute(
            "SELECT id, trace_text FROM sessions WHERE repo_root = ?",
            (repo_root,),
        )
        return {row["id"]: row["trace_text"] for row in cur.fetchall()}

    def get_cached_l1_hashes(self, repo_root: str, prompt_version: int) -> dict[str, str]:
        cur = self._conn.execute(
            """
            SELECT id, l1_analyzed_hash
            FROM sessions
            WHERE repo_root = ? AND l1_analyzed_hash IS NOT NULL AND l1_prompt_ver = ?
            """,
            (repo_root, prompt_version),
        )
        return {row["id"]: row["l1_analyzed_hash"] for row in cur.fetchall()}

    def save_l1_findings(
        self,
        repo_root: str,
        session_id: str,
        content_hash: str,
        prompt_version: int,
        findings: list[GapFinding],
    ) -> None:
        now = time.time()
        with self._conn:
            self._conn.execute(
                "DELETE FROM findings WHERE repo_root = ? AND session_id = ? AND phase = 'L1'",
                (repo_root, session_id),
            )
            if findings:
                self._conn.executemany(
                    """
                    INSERT INTO findings (
                        repo_root, session_id, phase, kind, category, suggested_kind,
                        rule_id, skill_name, summary, quote, created_at
                    ) VALUES (?, ?, 'L1', 'gap', ?, ?, NULL, NULL, ?, ?, ?)
                    """,
                    [
                        (
                            repo_root,
                            session_id,
                            f.category,
                            f.suggested_kind,
                            f.summary,
                            f.quote,
                            now,
                        )
                        for f in findings
                    ],
                )
            self._conn.execute(
                """
                UPDATE sessions
                SET l1_analyzed_hash = ?, l1_prompt_ver = ?
                WHERE id = ?
                """,
                (content_hash, prompt_version, session_id),
            )

    def get_l1_findings(self, repo_root: str) -> list[GapFinding]:
        cur = self._conn.execute(
            """
            SELECT session_id, summary, category, suggested_kind, quote
            FROM findings
            WHERE repo_root = ? AND phase = 'L1'
            ORDER BY id ASC
            """,
            (repo_root,),
        )
        return [
            GapFinding(
                session_id=row["session_id"],
                summary=row["summary"],
                category=row["category"] or "workflow",
                suggested_kind=row["suggested_kind"] or "rule",
                quote=row["quote"],
            )
            for row in cur.fetchall()
        ]

    def get_cached_l2_keys(self, repo_root: str) -> dict[str, str]:
        cur = self._conn.execute(
            """
            SELECT id, l2_analyzed_key
            FROM sessions
            WHERE repo_root = ? AND l2_analyzed_key IS NOT NULL
            """,
            (repo_root,),
        )
        return {row["id"]: row["l2_analyzed_key"] for row in cur.fetchall()}

    def save_l2_findings(
        self,
        repo_root: str,
        session_id: str,
        l2_key: str,
        findings: list[RuleAuditFinding],
    ) -> None:
        now = time.time()
        with self._conn:
            self._conn.execute(
                "DELETE FROM findings WHERE repo_root = ? AND session_id = ? AND phase = 'L2'",
                (repo_root, session_id),
            )
            if findings:
                self._conn.executemany(
                    """
                    INSERT INTO findings (
                        repo_root, session_id, phase, kind, category, suggested_kind,
                        rule_id, skill_name, summary, quote, created_at
                    ) VALUES (?, ?, 'L2', ?, NULL, NULL, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            repo_root,
                            session_id,
                            f.label,
                            f.rule_id,
                            f.skill_name,
                            f.summary,
                            f.quote,
                            now,
                        )
                        for f in findings
                    ],
                )
            self._conn.execute(
                "UPDATE sessions SET l2_analyzed_key = ? WHERE id = ?",
                (l2_key, session_id),
            )

    def get_l2_findings(self, repo_root: str) -> list[RuleAuditFinding]:
        cur = self._conn.execute(
            """
            SELECT session_id, rule_id, kind, skill_name, summary, quote
            FROM findings
            WHERE repo_root = ? AND phase = 'L2'
            ORDER BY id ASC
            """,
            (repo_root,),
        )
        return [
            RuleAuditFinding(
                session_id=row["session_id"],
                rule_id=row["rule_id"] or "",
                label=row["kind"],
                summary=row["summary"],
                quote=row["quote"],
                skill_name=row["skill_name"],
            )
            for row in cur.fetchall()
        ]

    def get_l2_rule_stats(self, repo_root: str) -> dict[str, dict[str, set[str]]]:
        """Return rule_id -> {label: set(session_id)} for distinct-session counts."""
        stats: dict[str, dict[str, set[str]]] = {}
        cur = self._conn.execute(
            """
            SELECT rule_id, kind, session_id
            FROM findings
            WHERE repo_root = ? AND phase = 'L2' AND rule_id IS NOT NULL AND rule_id != ''
            """,
            (repo_root,),
        )
        for row in cur.fetchall():
            rid = row["rule_id"]
            label = row["kind"]
            sid = row["session_id"]
            stats.setdefault(rid, {}).setdefault(label, set()).add(sid)
        return stats

    def count_l2_analyzed_sessions(self, repo_root: str) -> int:
        cur = self._conn.execute(
            "SELECT COUNT(*) AS n FROM sessions WHERE repo_root = ? AND l2_analyzed_key IS NOT NULL",
            (repo_root,),
        )
        return int(cur.fetchone()["n"])

    def get_dead_rule_candidates(
        self,
        repo_root: str,
        current_rules: list[RuleItem],
        dead_threshold: int = 30,
    ) -> list[str]:
        if not current_rules:
            return []
        audited_count = self.count_l2_analyzed_sessions(repo_root)
        if audited_count < dead_threshold:
            return []
        cur = self._conn.execute(
            """
            SELECT DISTINCT rule_id
            FROM findings
            WHERE repo_root = ? AND phase = 'L2' AND rule_id IS NOT NULL AND rule_id != ''
            """,
            (repo_root,),
        )
        active_ids = {row["rule_id"] for row in cur.fetchall()}
        return [r.rule_id for r in current_rules if r.rule_id not in active_ids]

    def save_proposal(self, proposal: Proposal) -> int:
        cur = self._conn.execute(
            "INSERT INTO proposals (repo_root, created_at, payload_json) VALUES (?, ?, ?)",
            (proposal.repo_root, proposal.created_at, proposal.model_dump_json()),
        )
        self._conn.commit()
        pid = int(cur.lastrowid)
        proposal.id = pid
        return pid

    def get_latest_proposal(self, repo_root: str, include_applied: bool = False) -> Proposal | None:
        if include_applied:
            cur = self._conn.execute(
                "SELECT id, payload_json FROM proposals WHERE repo_root = ? ORDER BY id DESC LIMIT 1",
                (repo_root,),
            )
        else:
            cur = self._conn.execute(
                """
                SELECT id, payload_json FROM proposals
                WHERE repo_root = ? AND applied_at IS NULL
                ORDER BY id DESC LIMIT 1
                """,
                (repo_root,),
            )
        row = cur.fetchone()
        if row is None:
            return None
        prop = Proposal.model_validate_json(row["payload_json"])
        prop.id = int(row["id"])
        return prop

    def mark_proposal_applied(self, proposal_id: int) -> None:
        self._conn.execute(
            "UPDATE proposals SET applied_at = ? WHERE id = ?",
            (time.time(), proposal_id),
        )
        self._conn.commit()

    def save_rejection(
        self,
        repo_root: str,
        fingerprint: str,
        evidence_count: int,
        reason: str | None = None,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO rejections (repo_root, fingerprint, evidence_count, reason, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(repo_root, fingerprint) DO UPDATE SET
                evidence_count = excluded.evidence_count,
                reason = excluded.reason,
                created_at = excluded.created_at
            """,
            (repo_root, fingerprint, evidence_count, reason, time.time()),
        )
        self._conn.commit()

    def get_rejections(self, repo_root: str) -> dict[str, int]:
        """Return fingerprint -> evidence_count at rejection time."""
        cur = self._conn.execute(
            "SELECT fingerprint, evidence_count FROM rejections WHERE repo_root = ?",
            (repo_root,),
        )
        return {row["fingerprint"]: int(row["evidence_count"]) for row in cur.fetchall()}

    def record_run(
        self,
        repo_root: str,
        sessions_n: int,
        l1_batches: int = 0,
        l2_batches: int = 0,
        proposals_n: int = 0,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO runs (repo_root, ts, sessions_n, l1_batches, l2_batches, proposals_n)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (repo_root, time.time(), sessions_n, l1_batches, l2_batches, proposals_n),
        )
        self._conn.commit()

    def get_repo_status(self, repo_root: str) -> dict[str, Any]:
        sess = self._conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN l1_analyzed_hash IS NOT NULL THEN 1 ELSE 0 END) AS l1_done,
                SUM(CASE WHEN l2_analyzed_key IS NOT NULL THEN 1 ELSE 0 END) AS l2_done
            FROM sessions WHERE repo_root = ?
            """,
            (repo_root,),
        ).fetchone()
        finds = self._conn.execute(
            """
            SELECT
                SUM(CASE WHEN phase = 'L1' THEN 1 ELSE 0 END) AS l1_gaps,
                SUM(CASE WHEN phase = 'L2' THEN 1 ELSE 0 END) AS l2_hits
            FROM findings WHERE repo_root = ?
            """,
            (repo_root,),
        ).fetchone()
        rejs = self._conn.execute(
            "SELECT COUNT(*) AS n FROM rejections WHERE repo_root = ?",
            (repo_root,),
        ).fetchone()
        runs = self._conn.execute(
            "SELECT COUNT(*) AS n, MAX(ts) AS last_ts FROM runs WHERE repo_root = ?",
            (repo_root,),
        ).fetchone()
        return {
            "total_sessions": int(sess["total"] or 0),
            "l1_done": int(sess["l1_done"] or 0),
            "l2_done": int(sess["l2_done"] or 0),
            "l1_gaps": int(finds["l1_gaps"] or 0),
            "l2_hits": int(finds["l2_hits"] or 0),
            "rejections": int(rejs["n"] or 0),
            "runs": int(runs["n"] or 0),
            "last_run_ts": runs["last_ts"],
        }
