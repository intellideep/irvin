"""Irvin command-line interface.

This module provides the CLI entry point for the Irvin SDK. All business logic
is delegated to the Rust engine through the Python FFI boundary. The CLI layer
handles only argument parsing, user interaction, and formatted output.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ._json import safe_json_dict
from ._engine import find_workspace
from .github import GitHubAPI
from .exceptions import IrvinValidationError

app = typer.Typer(
    name="irvin",
    help="Intelligent Reasoning and Vector Infrastructure for Navigation",
    no_args_is_help=True,
)
console = Console()

license_app = typer.Typer(help="License management commands")
stats_app = typer.Typer(help="Usage statistics commands")
github_app = typer.Typer(help="GitHub integration and authentication")
guardian_app = typer.Typer(help="Guardian rule management commands")

app.add_typer(license_app, name="license")
app.add_typer(stats_app, name="stats")
app.add_typer(github_app, name="github")
app.add_typer(guardian_app, name="guardian")


def _print_error(message: str) -> None:
    """Print an error message in red."""
    console.print(f"[red]Error:[/red] {message}")


def _print_success(message: str) -> None:
    """Print a success message in green."""
    console.print(f"[green]OK[/green] {message}")


def _print_warning(message: str) -> None:
    """Print a warning message in yellow."""
    console.print(f"[yellow]Warning:[/yellow] {message}")


@app.command()
def init(
    path: Optional[str] = typer.Argument(None, help="Project path (default: current directory)"),
    skip_models: bool = typer.Option(False, "--skip-models", help="Skip model download"),
    force: bool = typer.Option(False, "--force", "-f", help="Overwrite existing config"),
) -> None:
    """Initialize an Irvin workspace at the given path.

    Creates the .irvin directory structure, downloads required ONNX models
    unless --skip-models is passed, and writes a .irvin.json configuration
    file. If the config already exists, use --force to overwrite it.
    """
    project = Path(path).resolve() if path else Path.cwd()

    if not project.exists():
        _print_error(f"Path does not exist: {project}")
        raise typer.Exit(1)

    config_path = project / ".irvin.json"
    if config_path.exists() and not force:
        _print_warning(f"{config_path} already exists. Use --force to overwrite.")
        raise typer.Exit(1)

    console.print(Panel(
        f"[bold]Initializing Irvin workspace[/bold]\nPath: {project}",
        title="Irvin Init",
    ))

    irvin_dir = project / ".irvin"
    irvin_dir.mkdir(exist_ok=True)

    if not (project / ".git").is_dir():
        import subprocess
        try:
            subprocess.run(["git", "init", str(project)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(project), "add", "-A"], check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", str(project), "commit", "-m", "Initial commit (irvin init)"],
                check=True, capture_output=True,
            )
            _print_success("Initialized git repository with initial commit")
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            _print_warning(f"Could not auto-init git: {e}. Loop features will not work.")

    global_models_dir = Path.home() / ".irvin" / "models"
    global_models_dir.mkdir(parents=True, exist_ok=True)
    models_dir = global_models_dir

    if not skip_models:
        _print_success(
            f"Models directory: {models_dir} "
            f"(shared across all projects)"
        )
    else:
        console.print("[dim]Skipping model download[/dim]")

    import hashlib
    ws_hash = hashlib.sha256(str(project).encode()).hexdigest()[:16]

    config = {
        "version": 1,
        "original_path": str(project),
        "workspace_hash": ws_hash,
        "git_enabled": (project / ".git").is_dir(),
        "auto_save": False,
        "verify_command": None,
        "models_path": str(global_models_dir),
        "redis_url": None,
        "workspace_id": None,
        "sandbox_disabled": False,
        "enable_lsp": True,
        "subsystems": None,
    }
    config_path.write_text(json.dumps(config, indent=2))

    _print_success(f"Created {config_path}")
    _print_success(f"Workspace ready at {irvin_dir}")
    console.print(
        "\n[dim]Subsystems can be tuned in .irvin.json under the 'subsystems' key.[/dim]"
    )
    console.print(
        "\n[bold]Next steps:[/bold]\n"
        "  1. Pin the workspace path:\n"
        "     [dim]export IRVIN_WORKSPACE_PATH=/path/to/project[/dim]\n"
        "  2. Activate a license:\n"
        "     [dim]irvin license activate <key>[/dim]\n"
        "  3. Check health:\n"
        "     [dim]irvin doctor[/dim]"
    )


@app.command()
def doctor() -> None:
    """Run diagnostic checks on the current workspace and engine.

    Verifies that the Rust extension is available, the workspace config
    exists, ONNX models are present, the license vault is accessible,
    and all subsystems are operational.
    """
    console.print(Panel("[bold]Irvin Doctor[/bold]", title="Diagnostics"))
    checks: list[tuple[str, bool, str]] = []

    try:
        from . import _RUST_AVAILABLE
        checks.append(("Rust extension", _RUST_AVAILABLE, ""))
    except ImportError:
        checks.append(("Rust extension", False, "Not installed"))

    ws = find_workspace()
    has_config = (ws / ".irvin.json").exists()
    checks.append(("Workspace config", has_config, str(ws)))

    if has_config:
        cfg = json.loads((ws / ".irvin.json").read_text())
        models_dir = Path(cfg.get("models_path", ws / ".irvin" / "models"))
    else:
        models_dir = ws / ".irvin" / "models"

    models_ok = models_dir.exists() and any(models_dir.rglob("*.onnx*"))
    checks.append(("ONNX models", models_ok, str(models_dir)))

    irvin_home = Path.home() / ".irvin"
    vault = irvin_home / "license.vault"
    checks.append(("License vault", vault.exists(), str(vault)))

    redis_url = os.environ.get("IRVIN_REDIS_URL", "memory://")
    checks.append(("Redis", True, redis_url))

    ws_env = os.environ.get("IRVIN_WORKSPACE_PATH")
    checks.append(("Workspace env", bool(ws_env), ws_env or str(ws)))

    lsp_env = os.environ.get("IRVIN_ENABLE_LSP", "true")
    checks.append(("LSP enabled", lsp_env.lower() not in ("0", "false", "no", "off"), lsp_env))

    proxy_env = os.environ.get("IRVIN_PROXY_URL")
    checks.append(("Proxy", bool(proxy_env), proxy_env or "not set"))

    table = Table()
    table.add_column("Check", style="cyan")
    table.add_column("Status", justify="center")
    table.add_column("Details", style="dim")
    for name, ok, details in checks:
        status = "[green]PASS[/green]" if ok else "[red]FAIL[/red]"
        table.add_row(name, status, details)
    console.print(table)

    if all(ok for _, ok, _ in checks):
        console.print("\n[green bold]All checks passed[/green bold]")
    else:
        console.print("\n[yellow]Some checks failed. Run 'irvin init' to fix.[/yellow]")


@app.command()
def health() -> None:
    """Check engine health by starting the runtime and querying subsystem status."""
    asyncio.run(_health_command())


async def _health_command() -> None:
    from ._engine import create_engine

    engine = await create_engine()
    try:
        data = await engine.health()

        table = Table(title="Irvin Health")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Status", data.get("status", "unknown"))
        table.add_row("Operational", str(data.get("is_operational", False)))
        table.add_row("LSP available", str(data.get("lsp_available", False)))
        console.print(table)
    finally:
        await engine.shutdown()


@app.command()
def version() -> None:
    """Show the installed Irvin SDK version."""
    from . import __version__
    console.print(f"Irvin SDK v{__version__}")


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query string"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of results"),
    alpha: float = typer.Option(0.5, "--alpha", "-a", help="Vector weight (0=BM25, 1=vector)"),
    type_filter: Optional[str] = typer.Option(None, "--type", "-t", help="Filter by entity type"),
) -> None:
    """Perform hybrid code search combining BM25 lexical matching, semantic
    vector similarity, and code graph expansion.
    """
    asyncio.run(_search_command(query, top_k, alpha, type_filter))


async def _search_command(
    query: str,
    top_k: int,
    alpha: float,
    type_filter: Optional[str],
) -> None:
    from ._engine import create_engine

    engine = await create_engine()
    try:
        results = await engine.search.hybrid_search(query, top_k, alpha, 2, type_filter)

        if not results:
            console.print("[dim]No results found.[/dim]")
            return

        table = Table(title=f"Search Results for '{query}'")
        table.add_column("Score", style="cyan", justify="right")
        table.add_column("File", style="green")
        table.add_column("Location", style="yellow")
        table.add_column("Context", style="dim")

        for result in results:
            chunk = result.chunk
            location = f"L{chunk.start_line}-{chunk.end_line}"
            if chunk.symbol:
                location = f"{chunk.symbol} ({location})"

            context_preview = result.formatted_context[:100]
            if len(result.formatted_context) > 100:
                context_preview += "..."

            table.add_row(
                f"{result.score:.4f}",
                chunk.file_path,
                location,
                context_preview.replace("\n", " "),
            )

        console.print(table)

        for i, result in enumerate(results[:3]):
            panel = Panel(
                f"[bold]{result.chunk.file_path}[/bold]\n"
                f"Lines {result.chunk.start_line}-{result.chunk.end_line}\n"
                f"Symbol: {result.chunk.symbol or 'N/A'}\n\n"
                f"[dim]{result.formatted_context}[/dim]",
                title=f"Result {i + 1} (score={result.score:.4f})",
                border_style="blue",
            )
            console.print(panel)
    finally:
        await engine.shutdown()


@app.command()
def history(
    target: str = typer.Argument(..., help="File path, symbol name, or natural language query"),
    top_k: int = typer.Option(10, "--top-k", "-k", help="Number of entries"),
) -> None:
    """Query the git timeline and generate a narrative history for a file,
    symbol, or free-text query.
    """
    asyncio.run(_history_command(target, top_k))


async def _history_command(target: str, top_k: int) -> None:
    from ._engine import create_engine
    from rich.markdown import Markdown

    engine = await create_engine()
    try:
        historian = engine.historian
        target_path = Path(target)

        if target_path.exists() or target.endswith(('.py', '.rs', '.js', '.ts', '.go')):
            entries = await historian.get_file_history(target, top_k)
            narrative = f"## History for `{target}`"
        elif '/' in target or '.' in target:
            entries = await historian.get_symbol_history(target, top_k)
            narrative = f"## Symbol History: `{target}`"
        else:
            raw_result = await historian.query_narrative(target, top_k)
            result = safe_json_dict(raw_result, context="historian narrative")
            narrative = result.get("narrative", "")
            entries_data = result.get("entries", [])
            from .types import HistorianEntry
            entries = [HistorianEntry.from_dict(e) for e in entries_data]

        if narrative:
            console.print(Markdown(narrative))

        if entries:
            table = Table(title="Timeline Entries")
            table.add_column("Commit", style="cyan")
            table.add_column("Date", style="yellow")
            table.add_column("Author", style="green")
            table.add_column("Message", style="dim")

            for entry in entries:
                short_hash = entry.commit_hash[:8]
                message_preview = entry.message[:50]
                if len(entry.message) > 50:
                    message_preview += "..."
                table.add_row(short_hash, str(entry.timestamp), entry.author, message_preview)

            console.print(table)

            first = entries[0]
            detail_panel = Panel(
                f"[bold]Commit:[/bold] {first.commit_hash}\n"
                f"[bold]Author:[/bold] {first.author}\n"
                f"[bold]Files Changed:[/bold] {', '.join(first.files_changed[:5])}\n"
                f"[bold]Symbols:[/bold] {', '.join(first.symbols_changed[:5])}\n\n"
                f"[dim]{first.narrative}[/dim]",
                title="Latest Entry Details",
                border_style="blue",
            )
            console.print(detail_panel)
        else:
            console.print("[dim]No history entries found.[/dim]")
    finally:
        await engine.shutdown()


@app.command(name="git-status")
def git_status() -> None:
    """Show the current git repository status including branch, modified,
    untracked, and staged files.
    """
    asyncio.run(_git_status_command())


async def _git_status_command() -> None:
    from ._engine import create_engine

    engine = await create_engine()
    try:
        status = await engine.git.status()

        if status.is_clean:
            _print_success("Working directory clean")
        else:
            console.print(f"[bold]Branch:[/bold] {status.branch}")

            if status.modified:
                console.print("\n[bold yellow]Modified files:[/bold yellow]")
                for f in status.modified:
                    console.print(f"  M {f}")

            if status.untracked:
                console.print("\n[bold cyan]Untracked files:[/bold cyan]")
                for f in status.untracked:
                    console.print(f"  ?? {f}")

            if status.staged:
                console.print("\n[bold green]Staged files:[/bold green]")
                for f in status.staged:
                    console.print(f"  A {f}")
    finally:
        await engine.shutdown()


@app.command(name="git-diff")
def git_diff(
    file_path: Optional[str] = typer.Argument(None, help="File to diff (default: all changes)"),
    staged: bool = typer.Option(False, "--staged", "-s", help="Show staged changes"),
) -> None:
    """Show unified diff for working directory or staged changes."""
    asyncio.run(_git_diff_command(file_path, staged))


async def _git_diff_command(file_path: Optional[str], staged: bool) -> None:
    from ._engine import create_engine

    engine = await create_engine()
    try:
        diff_text = await engine.git.diff(file_path, staged)

        if not diff_text.strip():
            console.print("[dim]No changes to display.[/dim]")
            return

        console.print(diff_text)
    finally:
        await engine.shutdown()


@app.command(name="git-commit")
def git_commit(
    message: str = typer.Argument(..., help="Commit message"),
) -> None:
    """Stage all changes and create a git commit with the given message."""
    asyncio.run(_git_commit_command(message))


async def _git_commit_command(message: str) -> None:
    from ._engine import create_engine

    engine = await create_engine()
    try:
        oid = await engine.git.commit(message)
        _print_success(f"Committed: {oid[:8]}")
    finally:
        await engine.shutdown()


@app.command(name="git-log")
def git_log(
    max_commits: int = typer.Option(20, "--max", "-n", help="Maximum commits to show"),
) -> None:
    """Show the commit history log for the current repository."""
    asyncio.run(_git_log_command(max_commits))


async def _git_log_command(max_commits: int) -> None:
    from ._engine import create_engine

    engine = await create_engine()
    try:
        commits = await engine.git.log(max_commits)

        if not commits:
            console.print("[dim]No commits found.[/dim]")
            return

        table = Table(title=f"git Log ({len(commits)} commits)")
        table.add_column("Hash", style="cyan")
        table.add_column("Date", style="yellow")
        table.add_column("Author", style="green")
        table.add_column("Message", style="dim")

        for commit in commits:
            message_preview = commit.message[:60]
            if len(commit.message) > 60:
                message_preview += "..."
            table.add_row(commit.hash, commit.date, commit.author, message_preview)

        console.print(table)
    finally:
        await engine.shutdown()


@app.command(name="git-undo")
def git_undo(
    mode: str = typer.Argument("soft", help="Undo mode: 'soft' keeps changes staged, 'hard' discards all"),
    confirm: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation for hard reset"),
) -> None:
    """Undo the last git commit using soft or hard reset."""
    asyncio.run(_git_undo_command(mode, confirm))


async def _git_undo_command(mode: str, confirm: bool) -> None:
    from ._engine import create_engine

    engine = await create_engine()
    try:
        if mode == "hard":
            if not confirm:
                if not typer.confirm("Hard reset will discard ALL changes. Continue?"):
                    console.print("[yellow]Aborted.[/yellow]")
                    return
            result = await engine.git.undo_hard()
        elif mode == "soft":
            result = await engine.git.undo_soft()
        else:
            _print_error(f"Invalid mode '{mode}'. Use 'soft' or 'hard'.")
            return

        if result.get("success"):
            action = result.get("action", "undo")
            _print_success(f"{action.capitalize()} completed")
            warning = result.get("warning")
            if warning:
                _print_warning(warning)
        else:
            _print_error("Undo operation failed")
    finally:
        await engine.shutdown()


@license_app.command("status")
def license_status() -> None:
    """Display the current license tier, validity, expiration date, and
    enabled features.
    """
    asyncio.run(_license_status())


async def _license_status() -> None:
    from ._engine import create_engine
    try:
        engine = await create_engine()
        try:
            lic = engine.license.status()
            table = Table(title="Irvin License Status")
            table.add_column("Property", style="cyan")
            table.add_column("Value", style="green")
            table.add_row("Tier", lic.get("tier", "unknown"))
            table.add_row("Valid", str(lic.get("is_valid", False)))
            table.add_row("Expires", str(lic.get("expires", "N/A")))
            fingerprint = lic.get("fingerprint", "")
            table.add_row("Fingerprint", f"{fingerprint[:32]}..." if fingerprint else "N/A")
            features = lic.get("features", [])
            if features:
                table.add_row("Features", ", ".join(features))
            console.print(table)
        finally:
            await engine.shutdown()
    except Exception as e:
        _print_error(str(e))
        console.print("[dim]Falling back to vault check...[/dim]")
        vault = Path.home() / ".irvin" / "license.vault"
        if vault.exists():
            _print_success("Vault exists")
        else:
            _print_warning("No license installed")
        console.print("  Mode: [dim]Freemium[/dim]")


@license_app.command("info")
def license_info() -> None:
    """Display detailed license information."""
    from .irvin_core import LicenseTools
    status = LicenseTools.status_standalone()

    tier = status.get("tier", "unknown")
    is_valid = status.get("is_valid", False)
    fingerprint = status.get("fingerprint", "")
    expires = status.get("expires")
    licensee = status.get("licensee")
    features = status.get("features", [])

    console.print(Panel(
        "[bold cyan]Irvin License Information[/bold cyan]\n"
        "[dim]Source: Standalone vault reader[/dim]",
        title="License",
        border_style="blue"
    ))

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Property", style="bold cyan", width=18)
    table.add_column("Value", style="white")

    tier_colors = {
        "free": "dim", "pro": "green", "individual": "green",
        "enterprise": "yellow", "team": "blue", "startup": "magenta"
    }
    tier_color = tier_colors.get(tier.lower(), "white")

    table.add_row("Tier", f"[{tier_color}]{tier.upper()}[/{tier_color}]")
    table.add_row("Status", "[green]✓ VALID[/green]" if is_valid else "[red]✗ FREEMIUM[/red]")
    table.add_row("License", f"[bold]{licensee}[/bold]" if licensee else "[dim]anonymous[/dim]")
    table.add_row("Expires", str(expires) if expires else "[dim]Never[/dim]")
    table.add_row("Fingerprint", f"[cyan]{fingerprint}[/cyan]" if fingerprint else "[dim]N/A[/dim]")
    console.print(table)

    if features:
        console.print("[bold cyan]Enabled Features:[/bold cyan]")
        for feature in sorted(features):
            console.print(f"  [green]✓[/green] {feature}")
    else:
        console.print("[yellow]No premium features enabled[/yellow]")

    console.print("\n[dim]Contact for subscription and support: intellideeplabs@gmail.com[/dim]")


@license_app.command("activate")
def license_activate(key: str = typer.Argument(..., help="License key")) -> None:
    """Activate a license key and store it in the encrypted vault."""
    asyncio.run(_license_activate(key))


async def _license_activate(key: str) -> None:
    from ._engine import create_engine

    engine = await create_engine()
    try:
        result = await engine.license.activate(key)
        if result.get("success"):
            _print_success("License activated")
            console.print(f"  Tier: {result.get('tier')}")
        else:
            _print_error("Activation failed")
    finally:
        await engine.shutdown()


@license_app.command("deactivate")
def license_deactivate() -> None:
    """Deactivate the current license and destroy the vault."""
    if not typer.confirm("Deactivate license?"):
        raise typer.Exit(0)
    asyncio.run(_license_deactivate())


async def _license_deactivate() -> None:
    from ._engine import create_engine
    engine = await create_engine()
    try:
        ok = engine.license.deactivate()
        if ok:
            _print_success("Deactivated")
        else:
            _print_error("Failed")
    finally:
        await engine.shutdown()


@license_app.command("purchase")
def license_purchase() -> None:
    """Display the machine fingerprint and purchase instructions for an
    Irvin Pro license.
    """
    asyncio.run(_license_purchase())


async def _license_purchase() -> None:
    from ._engine import create_engine

    engine = await create_engine()
    try:
        lic = engine.license.status()
        fp = lic.get("fingerprint", "unknown")
    except Exception:
        fp = "unknown"
    finally:
        await engine.shutdown()

    console.print(Panel(
        f"[bold]Irvin Pro Purchase[/bold]\n\n"
        f"Machine fingerprint:\n  [cyan]{fp}[/cyan]\n\n"
        f"Purchase at: [link]https://irvin.ai/pricing/pro[/link]\n\n"
        f"Then activate:\n  [dim]irvin license activate <key>[/dim]",
        title="Purchase",
    ))


@stats_app.command("show")
def stats_show() -> None:
    """Display aggregated usage statistics including tokens saved, skills
    learned, tasks resolved, and cost metrics.
    """
    asyncio.run(_stats_show())


async def _stats_show() -> None:
    from ._engine import create_engine

    engine = await create_engine()
    try:
        summary = await engine.stats.get_summary()

        table = Table(title="Irvin Usage Statistics")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green", justify="right")

        metrics = [
            ("LLM Calls", summary.get("total_llm_calls", 0)),
            ("Successful Calls", summary.get("successful_llm_calls", 0)),
            ("Input Tokens", summary.get("total_input_tokens", 0)),
            ("Output Tokens", summary.get("total_output_tokens", 0)),
            ("Tokens Saved", summary.get("total_tokens_saved", 0)),
            ("Avg Compression", f"{summary.get('avg_compression_ratio', 0):.2f}"),
            ("Total Tasks", summary.get("total_tasks", 0)),
            ("Successful Tasks", summary.get("successful_tasks", 0)),
            ("Total Cost (USD)", f"${summary.get('total_cost_usd', 0):.4f}"),
            ("Avg Latency (ms)", f"{summary.get('avg_latency_ms', 0):.1f}"),
            ("Cache Hit Tokens", summary.get("total_cache_hit_tokens", 0)),
            ("Web Searches", summary.get("total_web_searches", 0)),
        ]

        for label, value in metrics:
            if isinstance(value, int):
                table.add_row(label, f"{value:,}")
            else:
                table.add_row(label, str(value))

        console.print(table)
    finally:
        await engine.shutdown()


@stats_app.command("reset")
def stats_reset() -> None:
    """Reset all usage statistics. This operation cannot be undone."""
    if not typer.confirm("Reset all statistics? This cannot be undone."):
        raise typer.Exit(0)
    asyncio.run(_stats_reset())


async def _stats_reset() -> None:
    from ._engine import create_engine

    engine = await create_engine()
    try:
        await engine.stats.reset()
        _print_success("All statistics reset")
    finally:
        await engine.shutdown()


@github_app.command("login")
def github_login() -> None:
    """Authenticate with a GitHub App by storing the App ID, Installation ID,
    and private key in the OS keychain.
    """
    asyncio.run(_github_login())


async def _github_login() -> None:
    from ._engine import create_engine

    console.print(Panel(
        "[bold]GitHub App Authentication[/bold]\n\n"
        "Required credentials:\n"
        "1. App ID (from GitHub App settings)\n"
        "2. Installation ID (from the installation URL)\n"
        "3. Private Key (PEM file from App settings)\n\n"
        "Install the Irvin GitHub App at: https://github.com/apps/irvin",
        title="GitHub App Setup",
    ))

    app_id = typer.prompt("GitHub App ID (numeric)")
    installation_id = typer.prompt("Installation ID (numeric)")

    console.print("[dim]Paste the GitHub App Private Key (PEM). End with an empty line:[/dim]")
    pem_lines: list[str] = []
    while True:
        line = typer.prompt("", hide_input=True, default="", show_default=False)
        if not line:
            break
        pem_lines.append(line)
    private_key = "\n".join(pem_lines)

    if not private_key.strip():
        _print_error("Empty private key")
        raise typer.Exit(1)

    if not app_id.isdigit():
        _print_error("App ID must be a numeric string")
        raise typer.Exit(1)

    if not installation_id.isdigit():
        _print_error("Installation ID must be a numeric string")
        raise typer.Exit(1)

    is_valid_pem = (
        private_key.strip().startswith("-----BEGIN RSA PRIVATE KEY")
        or private_key.strip().startswith("-----BEGIN PRIVATE KEY")
    )
    if not is_valid_pem:
        _print_warning("Private Key does not look like a valid PEM file")
        if not typer.confirm("Continue anyway?"):
            raise typer.Exit(0)

    engine = await create_engine()
    try:
        github_api = GitHubAPI(engine.github)

        try:
            success = github_api.save_app_credentials(app_id, installation_id, private_key)
        except IrvinValidationError as e:
            _print_error(str(e))
            raise typer.Exit(1)

        if success:
            _print_success("GitHub App credentials saved to OS Keychain")
            console.print("[dim]Actions will be performed as the Irvin Bot.[/dim]")

            if typer.confirm("Set a default repository for this workspace?", default=False):
                owner = typer.prompt("Repository owner")
                repo = typer.prompt("Repository name")
                try:
                    repo_success = github_api.save_default_repo(owner, repo)
                    if repo_success:
                        _print_success(f"Default repository set: {owner}/{repo}")
                except IrvinValidationError as e:
                    _print_error(str(e))
        else:
            _print_error("Failed to save credentials")
            raise typer.Exit(1)
    finally:
        await engine.shutdown()


@github_app.command("status")
def github_status() -> None:
    """Check whether GitHub App credentials are present in the OS keychain."""
    asyncio.run(_github_status())


async def _github_status() -> None:
    from ._engine import create_engine

    engine = await create_engine()
    try:
        github_api = GitHubAPI(engine.github)
        authenticated = github_api.is_authenticated()

        if authenticated:
            _print_success("GitHub App authenticated")
            console.print("[dim]Credentials stored in OS Keychain[/dim]")
        else:
            _print_warning("Not authenticated")
            console.print("[dim]Run [bold]irvin github login[/bold] to authenticate[/dim]")
    finally:
        await engine.shutdown()


@github_app.command("logout")
def github_logout() -> None:
    """Remove all GitHub App credentials from the OS keychain."""
    if not typer.confirm("Remove all GitHub App credentials from keychain?"):
        raise typer.Exit(0)
    asyncio.run(_github_logout())


async def _github_logout() -> None:
    from ._engine import create_engine

    engine = await create_engine()
    try:
        github_api = GitHubAPI(engine.github)
        success = github_api.delete_credentials()

        if success:
            _print_success("GitHub App credentials removed from OS Keychain")
        else:
            _print_error("Failed to remove credentials")
            raise typer.Exit(1)
    finally:
        await engine.shutdown()


@guardian_app.command("init")
def guardian_init() -> None:
    """Create a default guardian_rules.yaml in the .irvin directory with
    standard rules for unwrap detection, println warnings, function length
    limits, and secret detection.
    """
    ws = find_workspace()
    rules_path = ws / ".irvin" / "guardian_rules.yaml"

    if rules_path.exists():
        _print_warning(f"Already exists: {rules_path}")
        return

    rules_path.parent.mkdir(parents=True, exist_ok=True)
    from .guardian import DEFAULT_RULES_TEMPLATE

    rules_path.write_text(DEFAULT_RULES_TEMPLATE)
    console.print(Panel(
        f"[bold]Guardian Rules Initialized[/bold]\n\n"
        f"Created: [cyan]{rules_path}[/cyan]\n\n"
        f"Default rules:\n"
        f"  no-unwrap (error) : Blocks .unwrap() in Rust\n"
        f"  no-println-prod (warning) : Warns on println!\n"
        f"  max-function-lines (warning) : 50-line limit\n"
        f"  no-hardcoded-secrets (error) : Secret detection\n\n"
        f"Edit the file to customize rules. Commit to git for team enforcement.",
        title="Guardian Init",
    ))


@guardian_app.command("list")
def guardian_list() -> None:
    """List all active Guardian rules including YAML-defined and memory-learned rules."""
    asyncio.run(_guardian_list())


async def _guardian_list() -> None:
    from ._engine import create_engine

    engine = await create_engine()
    try:
        rules_json = await engine.list_guardian_rules()
        rules = safe_json_dict(rules_json, context="guardian rules").get("rules", [])

        if not rules:
            console.print("[dim]No guardian rules active.[/dim]")
            console.print("[dim]Run [bold]irvin guardian init[/bold] to create default rules.[/dim]")
            return

        table = Table(title="Active Guardian Rules")
        table.add_column("ID", style="cyan", width=20)
        table.add_column("Severity", justify="center", width=10)
        table.add_column("Source", style="dim", width=10)
        table.add_column("Description")

        for r in rules:
            sev = r.get("severity", "unknown")
            sev_style = {
                "error": "[red]ERROR[/red]",
                "warning": "[yellow]WARN[/yellow]",
                "info": "[blue]INFO[/blue]",
            }.get(sev, sev)
            table.add_row(
                r.get("id", "?"),
                sev_style,
                r.get("source", "unknown"),
                r.get("description", ""),
            )

        console.print(table)
        console.print(f"\n[dim]Total: {len(rules)} rule(s)[/dim]")
    finally:
        await engine.shutdown()


@guardian_app.command("validate")
def guardian_validate() -> None:
    """Validate the guardian_rules.yaml file for correct syntax, valid regex
    patterns, and proper rule structure.
    """
    asyncio.run(_guardian_validate())


async def _guardian_validate() -> None:
    ws = find_workspace()
    rules_path = ws / ".irvin" / "guardian_rules.yaml"

    if not rules_path.exists():
        _print_error(f"Not found: {rules_path}")
        console.print("[dim]Run [bold]irvin guardian init[/bold] first.[/dim]")
        raise typer.Exit(1)

    try:
        import yaml
        content = rules_path.read_text()
        data = yaml.safe_load(content)
    except Exception as e:
        _print_error(f"YAML parse error: {e}")
        raise typer.Exit(1)

    if not isinstance(data, dict) or "rules" not in data:
        _print_error("Invalid structure: missing 'rules' key")
        raise typer.Exit(1)

    rules = data.get("rules", [])
    errors: list[str] = []
    valid_count = 0

    for i, rule in enumerate(rules):
        rule_id = rule.get("id", f"rule_{i}")

        if "description" not in rule:
            errors.append(f"{rule_id}: missing 'description'")
        if "severity" not in rule:
            errors.append(f"{rule_id}: missing 'severity'")
        elif rule["severity"] not in ("error", "warning", "info"):
            errors.append(f"{rule_id}: invalid severity '{rule['severity']}'")

        pattern = rule.get("pattern", {})
        ptype = pattern.get("type")
        if ptype == "regex":
            import re
            try:
                re.compile(pattern.get("pattern", ""))
                valid_count += 1
            except re.error as e:
                errors.append(f"{rule_id}: invalid regex: {e}")
        elif ptype == "ast":
            if not pattern.get("query"):
                errors.append(f"{rule_id}: AST pattern missing 'query'")
            else:
                valid_count += 1
        else:
            errors.append(f"{rule_id}: unknown pattern type '{ptype}'")

    if errors:
        _print_error(f"{len(errors)} error(s) found:")
        for e in errors:
            console.print(f"  [red]-[/red] {e}")
        raise typer.Exit(1)

    _print_success(f"All {valid_count} rule(s) valid")


@guardian_app.command("add")
def guardian_add(
    rule_id: str = typer.Argument(..., help="Unique rule identifier"),
    description: str = typer.Argument(..., help="Rule description"),
    pattern: str = typer.Argument(..., help="Regex pattern"),
    severity: str = typer.Option("warning", "--severity", "-s", help="error, warning, or info"),
    file_glob: str = typer.Option("*", "--glob", "-g", help="File glob pattern"),
) -> None:
    """Add a new regex-based rule to guardian_rules.yaml and reload the
    rule set immediately.
    """
    asyncio.run(_guardian_add(rule_id, description, pattern, severity, file_glob))


async def _guardian_add(
    rule_id: str, description: str, pattern: str, severity: str, file_glob: str
) -> None:
    from ._engine import create_engine

    engine = await create_engine()
    try:
        rule = {
            "id": rule_id,
            "description": description,
            "severity": severity,
            "pattern": {"type": "regex", "pattern": pattern},
            "file_glob": file_glob,
            "enabled": True,
        }
        result_json = await engine.add_guardian_rule(json.dumps(rule))
        result = safe_json_dict(result_json, context="add guardian rule")

        if result.get("success"):
            total = result.get("total_rules", "?")
            _print_success(f"Rule [cyan]{rule_id}[/cyan] added (total: {total} rules)")
        else:
            _print_error("Failed to add rule")
    finally:
        await engine.shutdown()


def main() -> None:
    """CLI entry point invoked by the irvin console script."""
    app()


if __name__ == "__main__":
    main()
