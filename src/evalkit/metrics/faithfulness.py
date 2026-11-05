"""Faithfulness: does the retrieved context support the answer? Scored by an LLM judge."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from evalkit.logging import get_logger

if TYPE_CHECKING:
    from evalkit.judges.base import JudgeLLM

logger = get_logger(__name__)

FAITHFULNESS_PROMPT = """You are a strict evaluator of retrieval-augmented answers.

Decide whether the ANSWER is fully supported by the CONTEXT. Use only the CONTEXT. Do not use
outside knowledge. An answer is faithful when every factual claim in it can be found in, or
directly inferred from, the CONTEXT. If the CONTEXT is missing information the ANSWER relies on,
the answer is not faithful.

QUESTION:
{query}

CONTEXT:
{context}

ANSWER:
{answer}

Respond with exactly two lines and nothing else:
FAITHFUL: yes|no
SCORE: <a number from 0.0 to 1.0>

Scoring guide: 1.0 = every claim is supported, 0.5 = about half of the claims are supported,
0.0 = nothing is supported or the answer contradicts the CONTEXT.
"""

_SCORE_RE = re.compile(r"SCORE\s*:\s*([01](?:\.\d+)?|\.\d+)", re.IGNORECASE)
_FAITHFUL_RE = re.compile(r"FAITHFUL\s*:\s*(yes|no)", re.IGNORECASE)


def parse_faithfulness_response(raw: str) -> float:
    r"""Extract a 0.0-1.0 faithfulness score from a judge reply.

    The ``SCORE:`` line wins. If it is missing, the ``FAITHFUL: yes|no`` line is mapped to
    1.0 / 0.0. A reply with neither is unusable: a warning is logged and 0.0 is returned.

    Args:
        raw: The raw text returned by the judge.

    Returns:
        A score clamped to the range 0.0-1.0.

    Example:
        >>> parse_faithfulness_response("FAITHFUL: yes\nSCORE: 0.8")
        0.8
    """
    score_match = _SCORE_RE.search(raw)
    if score_match:
        return min(max(float(score_match.group(1)), 0.0), 1.0)
    verdict_match = _FAITHFUL_RE.search(raw)
    if verdict_match:
        return 1.0 if verdict_match.group(1).lower() == "yes" else 0.0
    logger.warning("Could not parse a faithfulness score from judge reply: %r", raw[:200])
    return 0.0


async def measure_faithfulness(judge: JudgeLLM, query: str, answer: str, context: str) -> float:
    """Ask the judge how well ``context`` supports ``answer``.

    Args:
        judge: Any object implementing :class:`~evalkit.judges.base.JudgeLLM`.
        query: The user question.
        answer: The answer being checked.
        context: The retrieved text the answer should be grounded in.

    Returns:
        A faithfulness score between 0.0 and 1.0.

    Raises:
        RetriesExhaustedError: If the judge keeps failing with retryable errors.
        JudgeError: If the judge fails permanently.
    """
    prompt = FAITHFULNESS_PROMPT.format(query=query, context=context, answer=answer)
    raw = await judge.judge(prompt)
    return parse_faithfulness_response(raw)
