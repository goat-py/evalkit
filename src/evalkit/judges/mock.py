"""Deterministic judge for tests and offline demos."""

from __future__ import annotations

import asyncio
import hashlib

DEFAULT_RESPONSE = "FAITHFUL: yes\nSCORE: 1.0"


class MockJudge:
    r"""Judge that returns canned replies without any network access.

    Replies are looked up by the SHA-256 hex digest of the prompt (see :meth:`key_for`);
    unmatched prompts get ``default_response``.

    Args:
        responses: Mapping of prompt digest to reply text.
        default_response: Reply for prompts without an entry.

    Example:
        >>> judge = MockJudge()
        >>> asyncio.run(judge.judge("anything"))
        'FAITHFUL: yes\nSCORE: 1.0'
    """

    def __init__(
        self,
        responses: dict[str, str] | None = None,
        default_response: str = DEFAULT_RESPONSE,
    ) -> None:
        """Create the judge."""
        self.responses: dict[str, str] = dict(responses or {})
        self.default_response = default_response
        self.calls: list[str] = []

    @staticmethod
    def key_for(prompt: str) -> str:
        """Return the lookup key for ``prompt``.

        Args:
            prompt: The prompt text.

        Returns:
            Its SHA-256 hex digest.
        """
        return hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    async def judge(self, prompt: str) -> str:
        """Return the mapped reply for ``prompt`` and record the call.

        Args:
            prompt: The prompt text.

        Returns:
            The canned reply, or the default.
        """
        await asyncio.sleep(0)
        self.calls.append(prompt)
        return self.responses.get(self.key_for(prompt), self.default_response)
