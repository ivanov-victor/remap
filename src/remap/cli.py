from __future__ import annotations

import time
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from remap.adapters import discover_sessions
from remap.applier import StaleFileError, apply_decisions
from remap.distill import distill_session
from remap.hygiene import run_l0_hygiene
from remap.llm import LLMError, resolve_runner
from remap.models import L0Report
from remap.pipeline import run_full_analysis
from remap.repo import UnsafeRepoPathError, resolve_repo_root
from remap.spotter_ui import render_review_html, run_spotter_review
from remap.store import StateStore

app = typer.Typer(
    name="remap",
    help="Lightweight evidence-backed optimizer for repo AGENTS.md and skills (Codex CLI + Antigravity CLI).",
    no_args_is_help=True,
)
console = Console()
_REPO_ARG = typer.Argument(Path("."), help="Path to target git repository.")


def _parse_harnesses(harnesses: str) -> tuple[str, ...]:
    items = tuple(h.strip().lower() for h in harnesses.split(",") if h.strip())
    return items or ("codex", "antigravity")


def _resolve_repo_or_exit(repo: Path) -> Path:
    try:
        return resolve_repo_root(repo)
    except (FileNotFoundError, UnsafeRepoPathError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


def _print_l0(report: L0Report) -> None:
    pct = round(report.always_loaded_tokens * 100 / max(1, report.budget_tokens))
    filled = min(28, round(28 * pct / 100))
    bar = "#" * filled + "." * (28 - filled)
    color = "red" if pct > 95 else "yellow" if pct > 75 else "green"
    agents_note = "exists" if report.agents_md_exists else "missing (cold start)"

    console.print(
        Panel.fit(
            f"[bold]{Path(report.repo_root).name}[/bold]  [dim]{report.repo_root}[/dim]\n"
            f"AGENTS.md: {agents_note} ({report.agents_md_tokens} tok, {report.rule_count} rules)\n"
            f"Skills: {report.skill_count} ({report.skill_desc_tokens} tok descriptions)\n"
            f"Budget: [{color}][{bar}][/{color}] {report.always_loaded_tokens} / {report.budget_tokens} tok ({pct}%)\n"
            f"Sessions scanned: {report.total_sessions}",
            title="L0 Hygiene",
        )
    )

    if report.broken_paths:
        console.print("[yellow]Broken paths in AGENTS.md:[/yellow]")
        for p in report.broken_paths:
            console.print(f"  - {p}")
    if report.duplicate_rules:
        console.print("[yellow]Possible duplicate rules:[/yellow]")
        for a, b in report.duplicate_rules:
            console.print(f"  - {a}  <->  {b}")
    if report.top_tool_errors:
        table = Table(title="Top Tool Errors")
        table.add_column("Count", justify="right", style="bold")
        table.add_column("Error")
        for err, cnt in report.top_tool_errors:
            table.add_row(str(cnt), err)
        console.print(table)


@app.command()
def scan(
    repo: Path = _REPO_ARG,
    since_days: int = typer.Option(30, "--since-days", min=1, help="Lookback window in days."),
    harnesses: str = typer.Option("codex,antigravity", "--harnesses", help="Comma-separated harnesses."),
    include_non_interactive: bool = typer.Option(False, "--include-non-interactive"),
) -> None:
    """List discovered Codex CLI and Antigravity CLI sessions for a repository."""
    repo_root = _resolve_repo_or_exit(repo)
    sessions, warnings = discover_sessions(
        repo_root,
        harnesses=_parse_harnesses(harnesses),
        since_days=since_days,
        include_non_interactive=include_non_interactive,
    )
    for w in warnings:
        console.print(f"[yellow]warn:[/yellow] {w}")

    if not sessions:
        console.print(f"No matching sessions found for [bold]{repo_root}[/bold] in the last {since_days}d.")
        return

    table = Table(title=f"Sessions for {repo_root.name} ({len(sessions)})")
    table.add_column("ID", style="cyan")
    table.add_column("Harness")
    table.add_column("Tier", justify="center")
    table.add_column("Turns", justify="right")
    table.add_column("Est Tok", justify="right")
    table.add_column("Errors", justify="right")
    for s in sessions:
        d = distill_session(s)
        table.add_row(d.id, d.harness, str(s.match_tier), str(d.turn_count), str(d.token_est), str(len(d.tool_errors)))
    console.print(table)


@app.command()
def stats(
    repo: Path = _REPO_ARG,
    since_days: int = typer.Option(30, "--since-days", min=1),
    budget: int = typer.Option(5000, "--budget", min=200),
    harnesses: str = typer.Option("codex,antigravity", "--harnesses"),
) -> None:
    """Run L0 static hygiene report (0 LLM tokens)."""
    repo_root = _resolve_repo_or_exit(repo)
    sessions, warnings = discover_sessions(repo_root, harnesses=_parse_harnesses(harnesses), since_days=since_days)
    for w in warnings:
        console.print(f"[yellow]warn:[/yellow] {w}")
    distilled = [distill_session(s) for s in sessions]
    try:
        report = run_l0_hygiene(repo_root, distilled, budget_tokens=budget)
    except UnsafeRepoPathError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    _print_l0(report)


@app.command()
def analyze(
    repo: Path = _REPO_ARG,
    backend: str = typer.Option("auto", "--backend", help="auto|agy|codex"),
    model: str | None = typer.Option(None, "--model", help="Optional model override for CLI runner."),
    since_days: int = typer.Option(30, "--since-days", min=1),
    max_sessions: int = typer.Option(100, "--max-sessions", min=1),
    max_batch_tokens: int = typer.Option(20_000, "--max-batch-tokens", min=2000),
    max_batch_sessions: int = typer.Option(8, "--max-batch-sessions", min=1),
    max_edits: int = typer.Option(5, "--max-edits", min=1),
    min_evidence: int = typer.Option(2, "--min-evidence", min=1),
    dead_threshold: int = typer.Option(30, "--dead-threshold", min=1),
    budget: int = typer.Option(5000, "--budget", min=200),
    harnesses: str = typer.Option("codex,antigravity", "--harnesses"),
) -> None:
    """Run L0 + L1 + L2 analysis and generate a Spotter review HTML."""
    repo_root = _resolve_repo_or_exit(repo)
    sessions, warnings = discover_sessions(repo_root, harnesses=_parse_harnesses(harnesses), since_days=since_days)
    for w in warnings:
        console.print(f"[yellow]warn:[/yellow] {w}")
    distilled = [distill_session(s) for s in sessions[:max_sessions]]

    try:
        runner = resolve_runner(backend=backend, model=model)
    except LLMError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"Analyzing [bold]{len(distilled)}[/bold] session(s) for [bold]{repo_root.name}[/bold] "
        f"via [cyan]{runner.name}[/cyan] (batch <= {max_batch_tokens} tok, max {max_batch_sessions})..."
    )
    with StateStore() as store:
        try:
            proposal = run_full_analysis(
                repo_root=repo_root,
                sessions=distilled,
                store=store,
                runner=runner,
                budget_tokens=budget,
                max_batch_tokens=max_batch_tokens,
                max_batch_sessions=max_batch_sessions,
                max_edits=max_edits,
                min_evidence=min_evidence,
                dead_threshold=dead_threshold,
            )
        except (LLMError, UnsafeRepoPathError) as exc:
            console.print(f"[red]error:[/red] {exc}")
            raise typer.Exit(code=1) from exc

    html_path = render_review_html(proposal)
    _print_l0(proposal.l0)
    console.print(
        f"[green]Done.[/green] L1 batches={proposal.stats['l1_batches']}, "
        f"L2 batches={proposal.stats['l2_batches']}, "
        f"proposals={len(proposal.edits)}, dead_rules={len(proposal.dead_rule_ids)}"
    )
    console.print(f"Review HTML: [bold]{html_path}[/bold]")


@app.command()
def review(
    repo: Path = _REPO_ARG,
    dry_run: bool = typer.Option(False, "--dry-run", help="Do not write files; print planned actions."),
    no_open: bool = typer.Option(False, "--no-open", help="Only render the HTML path without launching Spotter."),
) -> None:
    """Open the latest unapplied proposal in Spotter and apply approved edits."""
    repo_root = _resolve_repo_or_exit(repo)
    with StateStore() as store:
        proposal = store.get_latest_proposal(str(repo_root))
        if proposal is None:
            console.print(f"No pending proposal for [bold]{repo_root}[/bold]. Run `remap analyze` first.")
            raise typer.Exit(code=1)

        html_path = render_review_html(proposal)
        if no_open:
            console.print(f"Review HTML rendered: [bold]{html_path}[/bold]")
            return

        console.print(f"Opening review in Spotter: [bold]{html_path}[/bold]")
        try:
            status, decisions, message = run_spotter_review(html_path, proposal)
        except RuntimeError as exc:
            console.print(f"[red]error:[/red] {exc}")
            raise typer.Exit(code=1) from exc

        console.print(f"Spotter status: [bold]{status}[/bold]")
        if message:
            console.print(f"Message: {message}")
        if status != "approved":
            console.print("Proposal was not approved; no files were modified.")
            return

        try:
            result = apply_decisions(proposal, decisions, store, dry_run=dry_run)
        except StaleFileError as exc:
            console.print(f"[red]preflight failed:[/red] {exc}")
            raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Applied:[/green] {result.applied_ids}  "
        f"[yellow]Rejected:[/yellow] {result.rejected_ids}"
    )
    if result.modified_files:
        console.print(f"Modified: {', '.join(result.modified_files)}")
    if result.created_files:
        console.print(f"Created: {', '.join(result.created_files)}")
    if result.backup_dir:
        console.print(f"Backup: {result.backup_dir}")


@app.command()
def run(
    repo: Path = _REPO_ARG,
    backend: str = typer.Option("auto", "--backend", help="auto|agy|codex"),
    model: str | None = typer.Option(None, "--model"),
    since_days: int = typer.Option(30, "--since-days", min=1),
    max_sessions: int = typer.Option(100, "--max-sessions", min=1),
    max_batch_tokens: int = typer.Option(20_000, "--max-batch-tokens", min=2000),
    max_batch_sessions: int = typer.Option(8, "--max-batch-sessions", min=1),
    max_edits: int = typer.Option(5, "--max-edits", min=1),
    min_evidence: int = typer.Option(2, "--min-evidence", min=1),
    dead_threshold: int = typer.Option(30, "--dead-threshold", min=1),
    budget: int = typer.Option(5000, "--budget", min=200),
    harnesses: str = typer.Option("codex,antigravity", "--harnesses"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    no_open: bool = typer.Option(False, "--no-open"),
) -> None:
    """Analyze a repo (L0+L1+L2) and open the review in Spotter."""
    analyze(
        repo=repo,
        backend=backend,
        model=model,
        since_days=since_days,
        max_sessions=max_sessions,
        max_batch_tokens=max_batch_tokens,
        max_batch_sessions=max_batch_sessions,
        max_edits=max_edits,
        min_evidence=min_evidence,
        dead_threshold=dead_threshold,
        budget=budget,
        harnesses=harnesses,
    )
    review(repo=repo, dry_run=dry_run, no_open=no_open)


@app.command()
def status(
    repo: Path = _REPO_ARG,
) -> None:
    """Show SQLite cache and run status for a repository."""
    repo_root = _resolve_repo_or_exit(repo)
    with StateStore() as store:
        info = store.get_repo_status(str(repo_root))
        console.print(f"[bold]DB:[/bold] {store.db_path}")
    last = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(info["last_run_ts"])) if info["last_run_ts"] else "never"
    table = Table(title=f"remap status — {repo_root.name}")
    table.add_column("Metric")
    table.add_column("Value", justify="right", style="bold")
    table.add_row("Cached sessions", str(info["total_sessions"]))
    table.add_row("L1 analyzed (independent cache)", str(info["l1_done"]))
    table.add_row("L2 analyzed", str(info["l2_done"]))
    table.add_row("Stored L1 gaps", str(info["l1_gaps"]))
    table.add_row("Stored L2 findings", str(info["l2_hits"]))
    table.add_row("Remembered rejections", str(info["rejections"]))
    table.add_row("Total runs", str(info["runs"]))
    table.add_row("Last run", last)
    console.print(table)
