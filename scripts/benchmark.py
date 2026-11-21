#!/usr/bin/env python3
"""Benchmark script for RAG Eval Toolkit - runs automated evaluations."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

from rag_eval.config import settings
from rag_eval.core import load_dataset, Dataset
from rag_eval.core.runner import run_evaluation, run_comparison
from rag_eval.reporters import get_reporter
from rag_eval.utils.logging import setup_logging, get_logger

logger = get_logger(__name__)
console = Console()

app = typer.Typer(name="benchmark", help="Run automated benchmarks")

DEFAULT_BENCHMARKS = [
    {"dataset": "hotpotqa", "split": "validation", "name": "HotpotQA"},
    {"dataset": "squad", "split": "validation", "name": "SQuAD"},
    {"dataset": "msmarco", "split": "dev", "name": "MS MARCO"},
]

DEFAULT_RETRIEVERS = ["dense", "sparse", "hybrid", "reranked"]


def _load_dataset(name: str, split: str = "test") -> Dataset:
    """Load a benchmark dataset."""
    if name.lower() == "hotpotqa":
        from rag_eval.core.dataset import load_hotpotqa
        return load_hotpotqa(split=split)
    elif name.lower() == "squad":
        from rag_eval.core.dataset import load_squad
        return load_squad(split=split)
    elif name.lower() == "msmarco":
        from rag_eval.core.dataset import load_msmarco
        return load_msmarco(split=split)
    else:
        return load_dataset(name, format="jsonl", split=split)


@app.command("run")
def benchmark_run(
    benchmarks: Annotated[str, typer.Option("--benchmarks", "-b", help="Comma-separated benchmark names")] = "hotpotqa,squad,msmarco",
    retrievers: Annotated[str, typer.Option("--retrievers", "-r", help="Comma-separated retrievers")] = "dense,sparse,hybrid,reranked",
    top_k: Annotated[int, typer.Option("--top-k", "-k", help="Top-K for retrieval")] = 10,
    output_dir: Annotated[str, typer.Option("--output-dir", "-o", help="Output directory")] = "./benchmarks/results",
    save_baseline: Annotated[bool, typer.Option("--save-baseline", help="Save as baseline")] = False,
):
    """Run benchmarks across multiple datasets and retrievers."""
    setup_logging(level=settings.observability.log_level, format=settings.observability.log_format)

    benchmark_list = [b.strip() for b in benchmarks.split(",")]
    retriever_list = [r.strip() for r in retrievers.split(",")]

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    baseline_path = Path("./benchmarks/baselines")
    baseline_path.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for bench_name in benchmark_list:
        console.print(f"\n[bold cyan]Benchmark: {bench_name}[/bold cyan]")

        try:
            dataset = _load_dataset(bench_name)
            console.print(f"  Loaded {len(dataset)} samples")

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                console=console,
            ) as progress:
                results = asyncio.run(run_comparison(
                    dataset=dataset,
                    retriever_names=retriever_list,
                    top_k=top_k,
                ))

            all_results[bench_name] = {name: r.to_dict() for name, r in results.items()}

            # Save individual results
            for name, result in results.items():
                report_path = output_path / f"{bench_name}_{name}_{int(time.time())}.json"
                reporter = get_reporter("json")
                reporter.generate(result, output_path)
                console.print(f"  [green]{name}:[/green] Saved")

            if save_baseline:
                for name, result in results.items():
                    baseline_file = baseline_path / f"{bench_name}_{name}.json"
                    baseline_file.write_text(json.dumps(result.to_dict(), indent=2))
                    console.print(f"  [green]Baseline saved:[/green] {baseline_file}")

        except Exception as e:
            console.print(f"  [red]Error:[/red] {e}")
            logger.exception("Benchmark failed", benchmark=bench_name)

    # Save combined results
    combined_file = output_path / f"benchmark_all_{int(time.time())}.json"
    combined_file.write_text(json.dumps(all_results, indent=2))
    console.print(f"\n[green]Combined results saved:[/green] {combined_file}")

    _print_summary(all_results)


@app.command("compare-baselines")
def benchmark_compare(
    current_dir: Annotated[str, typer.Argument(help="Directory with current results")],
    baseline_dir: Annotated[str, typer.Option("--baseline-dir", help="Baseline directory")] = "./benchmarks/baselines",
):
    """Compare current results against baselines."""
    setup_logging(level=settings.observability.log_level, format=settings.observability.log_format)

    current_path = Path(current_dir)
    baseline_path = Path(baseline_dir)

    console.print("[cyan]Comparing against baselines...[/cyan]")

    for current_file in current_path.glob("*.json"):
        if "benchmark_all" in current_file.name:
            continue

        benchmark_name = current_file.stem.split("_")[0]
        retriever_name = "_".join(current_file.stem.split("_")[1:-1])

        baseline_file = baseline_path / f"{benchmark_name}_{retriever_name}.json"
        if not baseline_file.exists():
            console.print(f"[yellow]No baseline for {benchmark_name}/{retriever_name}[/yellow]")
            continue

        with open(current_file) as f:
            current = json.load(f)
        with open(baseline_file) as f:
            baseline = json.load(f)

        _compare_metrics(benchmark_name, retriever_name, current, baseline)


def _compare_metrics(benchmark: str, retriever: str, current: dict, baseline: dict):
    """Compare current metrics against baseline."""
    current_metrics = current.get("retrieval_metrics", {})
    baseline_metrics = baseline.get("retrieval_metrics", {})

    table = Table(title=f"{benchmark} / {retriever}")
    table.add_column("Metric")
    table.add_column("Current", justify="right")
    table.add_column("Baseline", justify="right")
    table.add_column("Delta", justify="right")

    all_keys = set(current_metrics.keys()) | set(baseline_metrics.keys())

    for key in sorted(all_keys):
        cur = current_metrics.get(key)
        base = baseline_metrics.get(key)

        if isinstance(cur, float) and isinstance(base, float):
            delta = cur - base
            delta_str = f"{delta:+.4f}"
            if delta > 0:
                delta_str = f"[green]{delta_str}[/green]"
            elif delta < 0:
                delta_str = f"[red]{delta_str}[/red]"
        else:
            delta_str = "N/A"

        table.add_row(key, str(cur), str(base), delta_str)

    console.print(table)


def _print_summary(results: dict[str, dict]):
    """Print benchmark summary."""
    console.print("\n[bold]Benchmark Summary[/bold]")

    table = Table()
    table.add_column("Dataset")
    table.add_column("Retriever")
    table.add_column("Recall@5", justify="right")
    table.add_column("Recall@10", justify="right")
    table.add_column("MRR", justify="right")
    table.add_column("Latency (ms)", justify="right")

    for dataset, retrievers in results.items():
        for name, result in retrievers.items():
            metrics = result.get("retrieval_metrics", {})
            system = result.get("system_metrics", {})
            table.add_row(
                dataset,
                name,
                f"{metrics.get('recall@5', 0):.4f}",
                f"{metrics.get('recall@10', 0):.4f}",
                f"{metrics.get('mrr', 0):.4f}",
                f"{system.get('latency_ms', 0):.1f}",
            )

    console.print(table)


@app.command("prepare")
def benchmark_prepare(
    datasets: Annotated[str, typer.Option("--datasets", help="Comma-separated datasets to download")] = "hotpotqa,squad,msmarco",
    output_dir: Annotated[str, typer.Option("--output-dir", "-o", help="Output directory")] = "./datasets",
):
    """Download and prepare benchmark datasets locally."""
    setup_logging(level=settings.observability.log_level, format=settings.observability.log_format)

    dataset_list = [d.strip() for d in datasets.split(",")]
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for dataset_name in dataset_list:
        console.print(f"[cyan]Preparing {dataset_name}...[/cyan]")
        try:
            dataset = _load_dataset(dataset_name)
            # Save as JSONL for local use
            output_file = output_path / f"{dataset_name}.jsonl"
            with open(output_file, "w", encoding="utf-8") as f:
                for sample in dataset:
                    f.write(json.dumps(sample.to_dict()) + "\n")
            console.print(f"  [green]Saved {len(dataset)} samples to[/green] {output_file}")
        except Exception as e:
            console.print(f"  [red]Error:[/red] {e}")


if __name__ == "__main__":
    app()