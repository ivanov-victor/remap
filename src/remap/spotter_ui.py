from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from remap.models import Proposal, ReviewDecision
from remap.repo import repo_slug

_TEMPLATES_DIR = Path(__file__).parent / "templates"
_CHOICE_RE = re.compile(r"^-\s+\[(?P<question>.+?)\]\s+(?P<label>.+?)\s+\(value:\s*(?P<value>[^)]+)\)\s*$")
_EDIT_ID_RE = re.compile(r"Правка\s+([^\s(:]+)")


def default_review_path(repo_root: Path) -> Path:
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else Path("~/.local/share").expanduser()
    reviews_dir = base / "remap" / "reviews"
    reviews_dir.mkdir(parents=True, exist_ok=True)
    return reviews_dir / f"{repo_slug(repo_root)}-latest.html"


def render_review_html(proposal: Proposal, out_path: Path | None = None) -> Path:
    target = (out_path or default_review_path(Path(proposal.repo_root))).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)

    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "j2"]),
    )
    template = env.get_template("review.html.j2")
    budget = max(1, proposal.l0.budget_tokens)
    budget_pct = round(proposal.l0.always_loaded_tokens * 100 / budget)
    html = template.render(
        proposal=proposal,
        repo_name=Path(proposal.repo_root).name,
        budget_pct=budget_pct,
    )
    target.write_text(html, encoding="utf-8")
    return target


def parse_spotter_poll_output(stdout: str, proposal: Proposal) -> tuple[str, list[ReviewDecision], str]:
    """Parse stdout from `spotter poll` into (status, decisions, general_message)."""
    status = "unknown"
    general_lines: list[str] = []
    decisions: list[ReviewDecision] = []
    section = ""
    valid_ids = {e.id for e in proposal.edits}

    for raw_line in stdout.splitlines():
        line = raw_line.rstrip()
        if line.startswith("status:"):
            status = line.split(":", 1)[1].strip()
            section = ""
            continue
        if line.startswith("General message:"):
            section = "message"
            inline = line.split(":", 1)[1].strip()
            if inline:
                general_lines.append(inline)
            continue
        if line.startswith("Selected choices"):
            section = "choices"
            continue
        if line.startswith(("Annotations", "file:", "message:")):
            section = ""
            continue

        if section == "message" and line.strip():
            general_lines.append(line.strip())
        elif section == "choices":
            m = _CHOICE_RE.match(line.strip())
            if not m:
                continue
            question = m.group("question")
            value = m.group("value").strip().lower()
            if value not in ("accept", "reject"):
                continue
            id_match = _EDIT_ID_RE.search(question)
            if not id_match:
                continue
            edit_id = id_match.group(1)
            if edit_id in valid_ids:
                decisions.append(ReviewDecision(edit_id=edit_id, decision=value))  # type: ignore[arg-type]

    return status, decisions, "\n".join(general_lines).strip()


def run_spotter_review(html_path: Path, proposal: Proposal) -> tuple[str, list[ReviewDecision], str]:
    """Open review HTML in Spotter and wait for user approval/feedback."""
    spotter_bin = shutil.which("spotter")
    if not spotter_bin:
        raise RuntimeError(
            f"`spotter` CLI not found on PATH. Open the generated review file manually: {html_path}"
        )

    open_res = subprocess.run(
        [spotter_bin, "open", str(html_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if open_res.returncode != 0:
        raise RuntimeError(f"spotter open failed: {(open_res.stderr or open_res.stdout).strip()}")

    poll_res = subprocess.run(
        [spotter_bin, "poll", str(html_path), "--timeout", "0"],
        capture_output=True,
        text=True,
        check=False,
    )
    if poll_res.returncode != 0:
        raise RuntimeError(f"spotter poll failed: {(poll_res.stderr or poll_res.stdout).strip()}")

    return parse_spotter_poll_output(poll_res.stdout, proposal)
