"""Command-line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from ts_classification.benchmark import run_benchmark, write_markdown
from ts_classification.config import Settings

console = Console()


def _cmd_benchmark(args) -> int:
    report = run_benchmark(Settings())
    table = Table(title="timeseries-classification · test-set benchmark")
    table.add_column("model")
    table.add_column("accuracy", justify="right")
    table.add_column("macro-F1", justify="right")
    table.add_column("balanced", justify="right")
    table.add_column("", justify="center")
    best = report.best()
    for s in sorted(report.scores, key=lambda s: s.accuracy, reverse=True):
        marker = "🏆" if s.name == best.name else ("·" if s.is_baseline else "")
        table.add_row(s.name, f"{s.accuracy:.4f}", f"{s.macro_f1:.4f}", f"{s.balanced_accuracy:.4f}", marker)
    console.print(table)
    a = report.aggregate
    console.print(
        f"best: [bold]{a['best_model']}[/] {a['best_accuracy']:.4f}  "
        f"(+{a['lift_over_majority']:.3f} over majority {a['majority_accuracy']:.4f})"
    )
    if args.report:
        write_markdown(report, Path(args.report))
        console.print(f"[dim]wrote report to {args.report}[/]")
    if report.passed():
        console.print("[bold green]GATE PASSED[/]")
        return 0
    console.print(f"[bold red]GATE FAILED[/]: {', '.join(report.failures())}")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ts-classify", description="Time-series classification benchmark.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("benchmark", help="Train + score all classifiers + gate.")
    p_bench.add_argument("--report", default=None, help="Write a markdown report to this path.")
    p_bench.set_defaults(func=_cmd_benchmark)

    sub.add_parser("demo", help="Run the benchmark.").set_defaults(func=_cmd_benchmark)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
