"""Typer CLI entry point for RAG Eval Toolkit."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

from rag_eval.config import settings, Settings
from rag_eval.core import load_dataset, Dataset
from rag_eval.core.runner import run_evaluation, run_comparison, EvaluationResult
from rag_eval.reporters import get_reporter
from rag_eval.utils.logging import setup_logging, get_logger

logger = get_logger(__name__)
console = Console()

app = typer.Typer(
    name="rag-eval",
    help="Production-grade RAG pipeline evaluation & benchmarking toolkit",
    add_completion=False,
    rich_markup_mode="rich",
)

eval_app = typer.Typer(name="eval", help="Evaluation commands")
config_app = typer.Typer(name="config", help="Configuration commands")
app.add_typer(eval_app, name="eval")
app.add_typer(config_app, name="config")


def _setup_logging():
    setup_logging(
        level=settings.observability.log_level,
        format=settings.observability.log_format,
    )


def _load_dataset(
    dataset: str,
    format: str = "jsonl",
    split: str = "test",
) -> Dataset:
    """Load dataset with support for built-in benchmarks."""
    if dataset.lower() == "hotpotqa":
        from rag_eval.core.dataset import load_hotpotqa
        return load_hotpotqa(split=split)
    elif dataset.lower() == "squad":
        from rag_eval.core.dataset import load_squad
        return load_squad(split=split)
    elif dataset.lower() == "msmarco":
        from rag_eval.core.dataset import load_msmarco
        return load_msmarco(split=split)
    else:
        return load_dataset(dataset, format=format, split=split)


@eval_app.command("run")
def eval_run(
    dataset: Annotated[str, typer.Argument(help="Dataset path or name (hotpotqa, squad, msmarco)")],
    retriever: Annotated[str, typer.Option("--retriever", "-r", help="Retriever: dense, sparse, hybrid, reranked")] = "hybrid",
    top_k: Annotated[int, typer.Option("--top-k", "-k", help="Number of documents to retrieve")] = 10,
    format: Annotated[str, typer.Option("--format", "-f", help="Dataset format: jsonl, csv, huggingface")] = "jsonl",
    split: Annotated[str, typer.Option("--split", "-s", help="Dataset split")] = "test",
    batch_size: Annotated[int, typer.Option("--batch-size", "-b", help="Batch size for parallel retrieval")] = 1,
    output_dir: Annotated[str, typer.Option("--output-dir", "-o", help="Output directory for reports")] = "./reports",
    report_formats: Annotated[str, typer.Option("--formats", help="Comma-separated report formats: json,html,md,ci")] = "json,html,md",
    retriever_config: Annotated[Optional[str], typer.Option("--retriever-config", help="JSON config for retriever")] = None,
):
    """Run a single evaluation."""
    _setup_logging()

    console.print(f"[cyan]Loading dataset:[/cyan] {dataset}")
    ds = _load_dataset(dataset, format=format, split=split)
    console.print(f"[green]Loaded {len(ds)} samples[/green]")

    config = json.loads(retriever_config) if retriever_config else {}

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        result = asyncio.run(run_evaluation(
            dataset=ds,
            retriever_name=retriever,
            retriever_config=config,
            top_k=top_k,
            batch_size=batch_size,
            progress=progress,
        ))

    _print_results(result)

    # Generate reports
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for fmt in report_formats.split(","):
        fmt = fmt.strip()
        if fmt:
            reporter = get_reporter(fmt)
            report_path = reporter.generate(result, output_path)
            console.print(f"[green]Report generated:[/green] {report_path}")


@eval_app.command("compare")
def eval_compare(
    dataset: Annotated[str, typer.Argument(help="Dataset path or name")],
    retrievers: Annotated[str, typer.Option("--retrievers", "-r", help="Comma-separated retrievers to compare")] = "dense,sparse,hybrid,reranked",
    top_k: Annotated[int, typer.Option("--top-k", "-k", help="Number of documents to retrieve")] = 10,
    format: Annotated[str, typer.Option("--format", "-f", help="Dataset format")] = "jsonl",
    split: Annotated[str, typer.Option("--split", "-s", help="Dataset split")] = "test",
    batch_size: Annotated[int, typer.Option("--batch-size", "-b", help="Batch size")] = 1,
    output_dir: Annotated[str, typer.Option("--output-dir", "-o", help="Output directory")] = "./reports",
    report_formats: Annotated[str, typer.Option("--formats", help="Report formats")] = "json,html,md",
):
    """Compare multiple retrievers side-by-side."""
    _setup_logging()

    console.print(f"[cyan]Loading dataset:[/cyan] {dataset}")
    ds = _load_dataset(dataset, format=format, split=split)
    console.print(f"[green]Loaded {len(ds)} samples[/green]")

    retriever_list = [r.strip() for r in retrievers.split(",")]

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        results = asyncio.run(run_comparison(
            dataset=ds,
            retriever_names=retriever_list,
            top_k=top_k,
            batch_size=batch_size,
        ))

    _print_comparison(results)

    # Generate reports
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for fmt in report_formats.split(","):
        fmt = fmt.strip()
        if fmt:
            reporter = get_reporter(fmt)
            for name, result in results.items():
                report_path = reporter.generate(result, output_path)
                console.print(f"[green]{name} report:[/green] {report_path}")


@eval_app.command("ci")
def eval_ci(
    dataset: Annotated[str, typer.Argument(help="Dataset path or name")],
    retriever: Annotated[str, typer.Option("--retriever", "-r", help="Retriever to evaluate")] = "hybrid",
    top_k: Annotated[int, typer.Option("--top-k", "-k", help="Top-K")] = 10,
    format: Annotated[str, typer.Option("--format", "-f", help="Dataset format")] = "jsonl",
    split: Annotated[str, typer.Option("--split", "-s", help="Dataset split")] = "test",
    baseline: Annotated[Optional[str], typer.Option("--baseline", help="Baseline run ID or path")] = None,
    output_dir: Annotated[str, typer.Option("--output-dir", "-o", help="Output directory")] = "./reports",
):
    """Run CI evaluation with regression detection."""
    _setup_logging()

    console.print(f"[cyan]Running CI evaluation...[/cyan]")
    ds = _load_dataset(dataset, format=format, split=split)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        result = asyncio.run(run_evaluation(
            dataset=ds,
            retriever_name=retriever,
            top_k=top_k,
            progress=progress,
        ))

    _print_results(result)

    # Generate CI report (exits with code 1 on regression)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    reporter = get_reporter("ci")
    reporter.generate(result, output_path)


@eval_app.command("baseline")
def eval_baseline(
    action: Annotated[str, typer.Argument(help="Action: save, load, list")],
    dataset: Annotated[Optional[str], typer.Argument(help="Dataset name")] = None,
    retriever: Annotated[str, typer.Option("--retriever", "-r", help="Retriever")] = "hybrid",
    run_id: Annotated[Optional[str], typer.Option("--run-id", help="Run ID to save/load")] = None,
):
    """Manage evaluation baselines for regression detection."""
    _setup_logging()

    baseline_dir = Path("./benchmarks/baselines")
    baseline_dir.mkdir(parents=True, exist_ok=True)

    if action == "save":
        if not run_id:
            console.print("[red]Error:[/red] --run-id required for save")
            raise typer.Exit(1)
        # This would load a previous run and save as baseline
        console.print(f"[yellow]Baseline save not yet implemented[/yellow]")

    elif action == "list":
        baselines = list(baseline_dir.glob("*.json"))
        if baselines:
            table = Table(title="Available Baselines")
            table.add_column("Name")
            table.add_column("Path")
            for b in baselines:
                table.add_row(b.stem, str(b))
            console.print(table)
        else:
            console.print("[yellow]No baselines found[/yellow]")

    elif action == "load":
        console.print("[yellow]Baseline load not yet implemented[/yellow]")

    else:
        console.print(f"[red]Unknown action:[/red] {action}")
        raise typer.Exit(1)


@config_app.command("init")
def config_init(
    path: Annotated[str, typer.Option("--path", "-p", help="Output path for .env")] = ".env",
):
    """Initialize a .env configuration file from template."""
    _setup_logging()

    src = Path(".env.example")
    dst = Path(path)

    if dst.exists():
        console.print(f"[yellow]File exists:[/yellow] {dst}")
        if not typer.confirm("Overwrite?"):
            raise typer.Exit(0)

    if src.exists():
        dst.write_text(src.read_text())
        console.print(f"[green]Created:[/green] {dst}")
    else:
        console.print("[red]Template not found:[/red] .env.example")
        raise typer.Exit(1)


@config_app.command("show")
def config_show():
    """Show current configuration."""
    _setup_logging()

    table = Table(title="Current Configuration")
    table.add_column("Setting")
    table.add_column("Value")

    for section_name in ["database", "embedding", "reranker", "llm", "retrieval", "evaluation", "observability", "output"]:
        section = getattr(settings, section_name)
        for field_name, field_info in section.model_fields.items():
            value = getattr(section, field_name)
            if field_info.json_schema_extra and "password" in str(field_info.json_schema_extra).lower():
                value = "***"
            table.add_row(f"{section_name}.{field_name}", str(value))

    console.print(table)


@config_app.command("set-db")
def config_set_db(
    url: Annotated[str, typer.Argument(help="PostgreSQL connection URL")],
):
    """Set database URL in .env."""
    _setup_logging()

    env_path = Path(".env")
    content = env_path.read_text() if env_path.exists() else ""

    lines = content.splitlines()
    updated = False
    for i, line in enumerate(lines):
        if line.startswith("DATABASE_URL="):
            lines[i] = f"DATABASE_URL={url}"
            updated = True
            break

    if not updated:
        lines.append(f"DATABASE_URL={url}")

    env_path.write_text("\n".join(lines) + "\n")
    console.print(f"[green]Updated DATABASE_URL in[/green] {env_path}")


@app.callback()
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable verbose logging")] = False,
):
    """RAG Eval Toolkit - Production-grade RAG evaluation & benchmarking."""
    if verbose:
        settings.observability.log_level = "DEBUG"


def _print_results(result: EvaluationResult):
    """Print evaluation results to console."""
    retrieval = result.retrieval_metrics.to_dict() if result.retrieval_metrics else {}
    system = result.system_metrics.to_dict() if result.system_metrics else {}

    table = Table(title=f"Evaluation Results: {result.run_id}")
    table.add_column("Metric")
    table.add_column("Value", justify="right")

    for key, value in retrieval.items():
        if isinstance(value, float):
            table.add_row(key, f"{value:.4f}")
        elif isinstance(value, dict):
            for k, v in value.items():
                table.add_row(f"  {key}.{k}", f"{v:.4f}")
        else:
            table.add_row(key, str(value))

    table.add_section()
    for key, value in system.items():
        if isinstance(value, float):
            table.add_row(key, f"{value:.2f}")
        else:
            table.add_row(key, str(value))

    console.print(table)


def _print_comparison(results: dict[str, EvaluationResult]):
    """Print comparison table."""
    table = Table(title="Retriever Comparison")
    table.add_column("Retriever")

    # Collect all metric keys
    all_metrics = set()
    for result in results.values():
        if result.retrieval_metrics:
            all_metrics.update(result.retrieval_metrics.to_dict().keys())

    for metric in sorted(all_metrics):
        table.add_column(metric, justify="right")

    for name, result in results.items():
        row = [name]
        retrieval = result.retrieval_metrics.to_dict() if result.retrieval_metrics else {}
        for metric in sorted(all_metrics):
            value = retrieval.get(metric)
            row.append(f"{value:.4f}" if isinstance(value, float) else str(value or "N/A"))
        table.add_row(*row)

    console.print(table)


if __name__ == "__main__":
    app()