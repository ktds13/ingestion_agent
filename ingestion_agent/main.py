"""
Ingestion Agent — CLI entry point.

Commands:
    ingest <path>     Ingest a file or directory
    status            Show DB stats (document count, chunk count)
    migrate           Apply DB schema migrations

Usage examples:
    python -m ingestion_agent.main ingest docs/report.pdf
    python -m ingestion_agent.main ingest ./docs --recursive
    python -m ingestion_agent.main ingest report.pdf --dry-run
    python -m ingestion_agent.main ingest report.pdf --force
    python -m ingestion_agent.main ingest report.pdf --until-stage chunk
    python -m ingestion_agent.main status
    python -m ingestion_agent.main migrate
"""

from __future__ import annotations

import asyncio
import platform
import sys

# psycopg async requires SelectorEventLoop on Windows (not ProactorEventLoop)
if platform.system() == "Windows":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from ingestion_agent.observability import configure_logging
from ingestion_agent.pipeline.runner import PipelineRunner, Stage

app = typer.Typer(
    name="ingest",
    help="LlamaIndex-based hierarchical ingestion pipeline (Azure OpenAI + pgvector)",
    add_completion=False,
)
console = Console()

# Supported extensions (from registry)
SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".doc",
    ".md",
    ".markdown",
    ".html",
    ".htm",
    ".txt",
    ".rst",
    ".csv",
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".java",
    ".go",
    ".rs",
    ".cpp",
    ".c",
    ".cs",
    ".rb",
    ".php",
    ".swift",
    ".kt",
    ".scala",
    ".sh",
    ".yaml",
    ".yml",
    ".json",
    ".xml",
    ".toml",
}


@app.command()
def ingest(
    path: Path = typer.Argument(..., help="File or directory to ingest"),
    recursive: bool = typer.Option(False, "--recursive", "-r", help="Recurse into subdirectories"),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Run all stages but skip Embed and Store"
    ),
    force: bool = typer.Option(
        False, "--force", help="Re-ingest even if content hash is unchanged"
    ),
    until_stage: Optional[str] = typer.Option(
        None,
        "--until-stage",
        help="Stop pipeline after this stage: inject|clean|normalize|chunk|enrich|embed|store",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable DEBUG logging"),
) -> None:
    """Ingest a file or directory through the full pipeline."""
    configure_logging(verbose=verbose)

    valid_stages = {"inject", "clean", "normalize", "chunk", "enrich", "embed", "store"}
    if until_stage and until_stage not in valid_stages:
        console.print(
            f"[red]Invalid --until-stage: {until_stage!r}. Must be one of: {valid_stages}[/red]"
        )
        raise typer.Exit(1)

    # Collect files
    if path.is_file():
        files = [path]
    elif path.is_dir():
        pattern = "**/*" if recursive else "*"
        files = [
            f
            for f in path.glob(pattern)
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if not files:
            console.print(f"[yellow]No supported files found in {path}[/yellow]")
            raise typer.Exit(0)
    else:
        console.print(f"[red]Path does not exist: {path}[/red]")
        raise typer.Exit(1)

    console.print(f"\n[bold cyan]Ingestion Agent[/bold cyan] — {len(files)} file(s) to process")
    if dry_run:
        console.print("[yellow]DRY-RUN mode: no embeddings or DB writes[/yellow]")

    runner = PipelineRunner()
    results = []

    for i, file_path in enumerate(files, start=1):
        console.print(f"[dim][{i}/{len(files)}][/dim] {file_path.name}", end=" ")
        try:
            receipt = runner.run(
                file_path,
                dry_run=dry_run,
                force=force,
                until_stage=until_stage,  # type: ignore[arg-type]
            )
            status_color = {
                "ingested": "green",
                "updated": "blue",
                "skipped": "yellow",
                "dry-run": "cyan",
                "partial": "magenta",
                "error": "red",
            }.get(receipt.status, "white")
            console.print(
                f"[{status_color}]{receipt.status}[/{status_color}] "
                f"| chunks={receipt.chunks_written} "
                f"| {receipt.duration_ms:.0f}ms"
            )
            results.append(receipt)
        except Exception as exc:
            console.print(f"[red]ERROR: {exc}[/red]")

    # Summary table
    _print_summary(results)


@app.command()
def status() -> None:
    """Show ingestion statistics from the database."""
    import asyncio

    configure_logging()

    async def _fetch():
        from ingestion_agent.adapters.storage.pgvector import get_connection

        conn = await get_connection()
        try:
            async with conn.cursor() as cur:
                await cur.execute("SELECT COUNT(*) AS n FROM documents")
                docs = (await cur.fetchone())["n"]
                await cur.execute("SELECT COUNT(*) AS n FROM chunks")
                chunks = (await cur.fetchone())["n"]
                await cur.execute(
                    "SELECT level, COUNT(*) AS n FROM chunks GROUP BY level ORDER BY level"
                )
                by_level = await cur.fetchall()
            return docs, chunks, by_level
        finally:
            await conn.close()

    try:
        docs, chunks, by_level = asyncio.run(_fetch())
        table = Table(title="Ingestion Status")
        table.add_column("Metric", style="cyan")
        table.add_column("Count", style="green", justify="right")
        table.add_row("Documents", str(docs))
        table.add_row("Total Chunks", str(chunks))
        for row in by_level:
            level_name = {1: "L1 (Section)", 2: "L2 (Paragraph)", 3: "L3 (Sentence)"}.get(
                row["level"], f"L{row['level']}"
            )
            table.add_row(f"  {level_name}", str(row["n"]))
        console.print(table)
    except Exception as exc:
        console.print(f"[red]Could not connect to database: {exc}[/red]")
        raise typer.Exit(1)


@app.command()
def migrate() -> None:
    """Apply all database schema migrations in order (creates tables and indexes)."""
    import asyncio

    configure_logging()

    migrations_dir = Path(__file__).parent / "migrations"
    migration_files = sorted(migrations_dir.glob("*.sql"))
    if not migration_files:
        console.print(f"[red]No migration files found in {migrations_dir}[/red]")
        raise typer.Exit(1)

    async def _apply():
        import psycopg
        from ingestion_agent.config import settings

        conn = await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True)
        try:
            async with conn.cursor() as cur:
                for mf in migration_files:
                    console.print(f"  Applying [cyan]{mf.name}[/cyan]…", end=" ")
                    sql = mf.read_text(encoding="utf-8")
                    await cur.execute(sql)
                    console.print("[green]done[/green]")
        finally:
            await conn.close()

    asyncio.run(_apply())
    console.print(f"[green]{len(migration_files)} migration(s) applied successfully.[/green]")


def _print_summary(results) -> None:
    if not results:
        return
    table = Table(title="Ingestion Summary", show_lines=True)
    table.add_column("File", style="cyan", no_wrap=True)
    table.add_column("Status", justify="center")
    table.add_column("Chunks", justify="right")
    table.add_column("Time (ms)", justify="right")

    for r in results:
        status_color = {
            "ingested": "green",
            "updated": "blue",
            "skipped": "yellow",
            "dry-run": "cyan",
            "error": "red",
        }.get(r.status, "white")
        table.add_row(
            r.source_path.name,
            f"[{status_color}]{r.status}[/{status_color}]",
            str(r.chunks_written),
            f"{r.duration_ms:.0f}",
        )

    console.print(table)


if __name__ == "__main__":
    app()
