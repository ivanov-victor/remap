from __future__ import annotations

from pathlib import Path

from remap.hygiene import run_l0_hygiene
from remap.models import DistilledSession
from remap.rules import compute_rules_hash, parse_agents_md, parse_skills


def test_rules_and_skills_parsing(tmp_path: Path) -> None:
    agents = tmp_path / "AGENTS.md"
    agents.write_text(
        "# Project\n\n## Rules\n"
        "- Always run tests via `uv run pytest` in `src/app.py`.\n"
        "- Never edit `missing/file.py` directly.\n"
        "- Always run tests via `uv run pytest` in `src/app.py`.\n",
        encoding="utf-8",
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print(1)\n", encoding="utf-8")

    skill_dir = tmp_path / ".agents" / "skills" / "deploy"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: deploy\ndescription: >\n  Use when deploying\n  to staging or prod.\n---\n\nStep 1: build\n",
        encoding="utf-8",
    )

    rules = parse_agents_md(agents)
    skills = parse_skills(tmp_path)
    assert len(rules) == 3
    assert len(skills) == 1
    assert skills[0].name == "deploy"
    assert "deploying to staging or prod." in skills[0].description
    h1 = compute_rules_hash(rules, skills)
    assert len(h1) == 16

    sessions = [
        DistilledSession(
            id="agy:1",
            harness="antigravity",
            repo_root=str(tmp_path),
            cwd=str(tmp_path),
            mtime=1.0,
            content_hash="h",
            trace_text="t",
            token_est=10,
            turn_count=2,
            tool_errors=["Bash: pytest not found", "Bash: pytest not found"],
        )
    ]
    report = run_l0_hygiene(tmp_path, sessions, budget_tokens=5000)
    assert report.agents_md_exists is True
    assert report.rule_count == 3
    assert report.skill_count == 1
    assert "missing/file.py" in report.broken_paths
    assert "src/app.py" not in report.broken_paths
    assert len(report.duplicate_rules) == 1
    assert report.top_tool_errors == [("Bash: pytest not found", 2)]


def test_symlinked_agents_md_and_missing_repo_path_raise_errors(tmp_path: Path) -> None:
    import pytest

    from remap.repo import UnsafeRepoPathError, resolve_repo_root

    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    agents = repo / "AGENTS.md"
    agents.symlink_to(outside)

    with pytest.raises(UnsafeRepoPathError, match="symbolic link"):
        parse_agents_md(agents)
    with pytest.raises(UnsafeRepoPathError, match="symbolic link"):
        run_l0_hygiene(repo, [])

    with pytest.raises(FileNotFoundError, match="does not exist"):
        resolve_repo_root(repo / "nonexistent-typo")
