"""Render a :class:`~evalkit.runner.ScoreReport` as terminal, HTML or JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, StrictUndefined
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from evalkit.exceptions import ConfigError
from evalkit.runner import ScoreReport

LATENCY_METRICS = ("latency_p50", "latency_p95")
MIN_LATENCY_TOLERANCE_MS = 1.0
RELATIVE_LATENCY_TOLERANCE = 0.05
WORST_CASE_COUNT = 3

_FALLBACK_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{{ title }}</title></head>
<body>
<h1>{{ title }}</h1>
<p>{{ summary }}</p>
<table border="1" cellpadding="4" cellspacing="0">
<tr><th>Metric</th><th>Baseline</th><th>Candidate</th><th>Delta</th><th>Verdict</th></tr>
{% for row in rows %}<tr><td>{{ row.label }}</td><td>{{ row.baseline }}</td>
<td>{{ row.candidate }}</td><td>{{ row.delta }}</td><td>{{ row.verdict }}</td></tr>
{% endfor %}</table>
{% if failed %}<p>{{ failed|length }} question(s) failed and were excluded.</p>{% endif %}
{% for group in worst %}<h2>Worst cases: {{ group.label }}</h2><ul>
{% for case in group.cases %}<li>{{ case.query }} ({{ case.baseline }} to {{ case.candidate }})
</li>{% endfor %}</ul>{% endfor %}
</body></html>
"""


def metric_label(metric: str, k: int) -> str:
    """Return the display name of a metric key.

    Args:
        metric: Metric key such as ``hit_rate`` or ``latency_p50``.
        k: The cut-off used for retrieval metrics.

    Returns:
        A human-readable label.
    """
    labels = {
        "hit_rate": f"Hit rate@{k}",
        "mrr": f"MRR@{k}",
        "faithfulness": "Faithfulness",
        "latency_p50": "Latency p50",
        "latency_p95": "Latency p95",
        "latency": "Latency",
    }
    return labels.get(metric, metric)


def format_value(metric: str, value: float) -> str:
    """Format a metric value for display.

    Args:
        metric: Metric key.
        value: The raw value.

    Returns:
        Milliseconds with one decimal for latency, three decimals otherwise.
    """
    if metric.startswith("latency"):
        return f"{value:.1f} ms"
    return f"{value:.3f}"


def format_delta(metric: str, value: float) -> str:
    """Format a signed delta for display.

    Args:
        metric: Metric key.
        value: The raw delta.

    Returns:
        A string with an explicit sign.
    """
    if metric.startswith("latency"):
        return f"{value:+.1f} ms"
    return f"{value:+.3f}"


def verdict(metric: str, delta: float, baseline_value: float, tolerance: float) -> str:
    """Classify a delta as ``better``, ``worse`` or ``same``.

    Latency is better when lower and is compared with a tolerance of
    ``max(1 ms, 5% of the baseline)``. Other metrics are better when higher and use
    ``tolerance`` directly.

    Args:
        metric: Metric key.
        delta: ``candidate - baseline``.
        baseline_value: The baseline value (used for the relative latency tolerance).
        tolerance: Absolute tolerance for non-latency metrics.

    Returns:
        ``"better"``, ``"worse"`` or ``"same"``.

    Example:
        >>> verdict("hit_rate", 0.2, 0.5, 0.01)
        'better'
        >>> verdict("latency_p50", 0.3, 18.0, 0.01)
        'same'
    """
    if metric in LATENCY_METRICS:
        threshold = max(MIN_LATENCY_TOLERANCE_MS, RELATIVE_LATENCY_TOLERANCE * baseline_value)
        if abs(delta) < threshold:
            return "same"
        return "better" if delta < 0 else "worse"
    if abs(delta) < tolerance:
        return "same"
    return "better" if delta > 0 else "worse"


def summary_rows(report: ScoreReport) -> list[dict[str, str]]:
    """Build the rows of the summary table.

    Args:
        report: The finished report.

    Returns:
        One dict per metric with ``metric``, ``label``, ``baseline``, ``candidate``, ``delta``
        and ``verdict`` keys, all strings.
    """
    k = int(report.metadata.get("k", 0))
    tolerance = float(report.metadata.get("verdict_tolerance", 0.01))
    rows: list[dict[str, str]] = []
    for metric, base_value in report.baseline.items():
        delta = report.delta[metric]
        rows.append(
            {
                "metric": metric,
                "label": metric_label(metric, k),
                "baseline": format_value(metric, base_value),
                "candidate": format_value(metric, report.candidate[metric]),
                "delta": format_delta(metric, delta),
                "verdict": verdict(metric, delta, base_value, tolerance),
            }
        )
    return rows


def summary_line(rows: list[dict[str, str]]) -> str:
    """Summarize the verdicts in one sentence.

    Args:
        rows: Output of :func:`summary_rows`.

    Returns:
        For example ``"Candidate is better on 3 of 5 metrics, worse on 0."``
    """
    better = sum(1 for r in rows if r["verdict"] == "better")
    worse = sum(1 for r in rows if r["verdict"] == "worse")
    return f"Candidate is better on {better} of {len(rows)} metrics, worse on {worse}."


def worst_cases(report: ScoreReport, n: int = WORST_CASE_COUNT) -> list[dict[str, Any]]:
    """Find the questions where the candidate did worst compared with the baseline.

    For hit rate, MRR and faithfulness the worst cases are the questions with the lowest
    ``candidate - baseline`` delta. For latency they are the questions with the highest delta
    (the candidate slowed down the most).

    Args:
        report: The finished report.
        n: How many cases to return per metric.

    Returns:
        One group per metric: ``{"metric", "label", "cases"}``, where each case has ``query``,
        ``baseline``, ``candidate`` and ``delta`` (all strings).
    """
    k = int(report.metadata.get("k", 0))
    per_question: list[dict[str, Any]] = report.metadata.get("per_question", [])
    keys = [("hit_rate", "hit_rate"), ("mrr", "mrr")]
    if report.metadata.get("faithfulness_enabled"):
        keys.append(("faithfulness", "faithfulness"))
    keys.append(("latency", "latency_ms"))

    groups: list[dict[str, Any]] = []
    for metric, field_name in keys:
        scored = [
            (
                entry["query"],
                float(entry["baseline"][field_name]),
                float(entry["candidate"][field_name]),
            )
            for entry in per_question
        ]
        is_latency = metric == "latency"
        scored.sort(key=lambda item: -(item[2] - item[1]) if is_latency else item[2] - item[1])
        cases = [
            {
                "query": query,
                "baseline": format_value(metric, base),
                "candidate": format_value(metric, cand),
                "delta": format_delta(metric, cand - base),
            }
            for query, base, cand in scored[:n]
        ]
        groups.append({"metric": metric, "label": metric_label(metric, k), "cases": cases})
    return groups


def render_terminal(report: ScoreReport) -> None:
    """Print the report to the terminal with Rich.

    Prints the summary table, a one-line summary, a yellow warning when some questions failed,
    and the three worst cases for each metric.

    Args:
        report: The finished report.
    """
    console = Console()
    rows = summary_rows(report)
    title = f"{report.metadata.get('baseline_name', 'baseline')} vs " + str(
        report.metadata.get("candidate_name", "candidate")
    )
    table = Table(title=escape(title))
    table.add_column("Metric")
    table.add_column("Baseline", justify="right")
    table.add_column("Candidate", justify="right")
    table.add_column("Delta", justify="right")
    table.add_column("Verdict")
    styles = {"better": "green", "worse": "red", "same": "dim"}
    for row in rows:
        table.add_row(
            row["label"],
            row["baseline"],
            row["candidate"],
            row["delta"],
            f"[{styles[row['verdict']]}]{row['verdict']}[/]",
        )
    console.print(table)
    console.print(summary_line(rows))
    if report.failed_questions:
        console.print(
            f"[yellow]Warning: {len(report.failed_questions)} question(s) failed and were "
            "excluded from the scores:[/yellow]"
        )
        for item in report.failed_questions:
            console.print(f"[yellow]  - {escape(item['query'])}: {escape(item['error'])}[/yellow]")
    for group in worst_cases(report):
        worst = Table(title=f"Worst cases: {group['label']}")
        worst.add_column("Question", overflow="fold")
        worst.add_column("Baseline", justify="right")
        worst.add_column("Candidate", justify="right")
        worst.add_column("Delta", justify="right")
        for case in group["cases"]:
            worst.add_row(escape(case["query"]), case["baseline"], case["candidate"], case["delta"])
        console.print(worst)


def render_html(report: ScoreReport, template_path: Path | None = None) -> str:
    """Render the report as a self-contained HTML page.

    Args:
        report: The finished report.
        template_path: Jinja2 template file. When ``None`` a minimal built-in template is used.

    Returns:
        The HTML document as a string. Values are HTML-escaped.

    Raises:
        ConfigError: If ``template_path`` is given but cannot be read.
    """
    if template_path is None:
        source = _FALLBACK_TEMPLATE
    else:
        try:
            source = Path(template_path).read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(
                f"HTML template '{template_path}' cannot be read: {exc}. "
                "Check the --template option."
            ) from exc
    rows = summary_rows(report)
    environment = Environment(autoescape=True, undefined=StrictUndefined)
    template = environment.from_string(source)
    return template.render(
        title=f"{report.metadata.get('baseline_name', 'baseline')} vs "
        f"{report.metadata.get('candidate_name', 'candidate')}",
        run_name=report.metadata.get("name", ""),
        rows=rows,
        summary=summary_line(rows),
        failed=report.failed_questions,
        worst=worst_cases(report),
        metadata={k: v for k, v in report.metadata.items() if k != "per_question"},
    )


def render_json(report: ScoreReport) -> str:
    """Serialize the report as indented JSON.

    Args:
        report: The finished report.

    Returns:
        A JSON string.
    """
    return json.dumps(report.to_dict(), indent=2, sort_keys=True)
