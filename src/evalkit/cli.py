"""Command-line interface."""

from __future__ import annotations

import asyncio
import warnings
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from evalkit import __version__
from evalkit.config import load_config
from evalkit.exceptions import (
    ConfigError,
    DailyLimitExceeded,
    JudgeError,
    RetriesExhaustedError,
)
from evalkit.report import render_html, render_json, render_terminal
from evalkit.runner import run as run_evaluation

EXIT_OK = 0
EXIT_CONFIG = 1
EXIT_DAILY_LIMIT = 2
EXIT_RETRIES_EXHAUSTED = 3
EXIT_JUDGE = 4

DEFAULT_TEMPLATE = Path("examples/templates/report.html")

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Local-first CLI for reproducible RAG evaluation.",
)


class OutputFormat(str, Enum):
    """Supported report formats."""

    terminal = "terminal"
    html = "html"
    json = "json"


def _version_callback(value: bool) -> None:
    """Print the version and exit when ``--version`` is given.

    Args:
        value: True if the flag was passed.

    Raises:
        typer.Exit: Always, after printing, when ``value`` is true.
    """
    if value:
        typer.echo(f"evalkit {__version__}")
        raise typer.Exit(code=EXIT_OK)


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Local-first CLI for reproducible RAG evaluation."""


@app.command("run")
def run_command(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to the YAML config file.")],
    output: Annotated[
        OutputFormat, typer.Option("--output", "-o", help="Report format.")
    ] = OutputFormat.terminal,
    html_path: Annotated[
        Path, typer.Option("--html-path", help="Where to write the HTML report.")
    ] = Path("report.html"),
    template: Annotated[
        Path | None,
        typer.Option("--template", help="Jinja2 template for the HTML report (default: built-in)."),
    ] = None,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Print progress details.")
    ] = False,
) -> None:
    """Compare the baseline and candidate retrievers from a YAML config.

    Exit codes: 0 success, 1 config error, 2 daily limit exceeded, 3 retries exhausted,
    4 judge error.
    """
    err = Console(stderr=True)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cfg = load_config(str(config))
        for item in caught:
            err.print(f"[yellow]Warning: {item.message}[/yellow]")
        if verbose:
            err.print(f"Loaded config '{config}' ({cfg.baseline.name} vs {cfg.candidate.name}).")
        report = asyncio.run(run_evaluation(cfg))
        if output is OutputFormat.terminal:
            render_terminal(report)
        elif output is OutputFormat.json:
            typer.echo(render_json(report))
        else:
            chosen = template
            if chosen is None and DEFAULT_TEMPLATE.is_file():
                chosen = DEFAULT_TEMPLATE
            page = render_html(report, chosen)
            try:
                html_path.write_text(page, encoding="utf-8")
            except OSError as exc:
                raise ConfigError(
                    f"Cannot write HTML report to '{html_path}': {exc}. Check --html-path."
                ) from exc
            typer.echo(f"Wrote HTML report to {html_path}")
    except ConfigError as exc:
        err.print(f"[red]Config error:[/red] {exc}")
        raise typer.Exit(code=EXIT_CONFIG) from exc
    except DailyLimitExceeded as exc:
        err.print(f"[red]Daily limit exceeded:[/red] {exc}")
        raise typer.Exit(code=EXIT_DAILY_LIMIT) from exc
    except RetriesExhaustedError as exc:
        err.print(f"[red]Retries exhausted:[/red] {exc}")
        raise typer.Exit(code=EXIT_RETRIES_EXHAUSTED) from exc
    except JudgeError as exc:
        err.print(f"[red]Judge error:[/red] {exc}")
        raise typer.Exit(code=EXIT_JUDGE) from exc


if __name__ == "__main__":  # pragma: no cover
    app()
