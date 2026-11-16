"""OpenRouter judge (OpenAI-compatible chat completions API)."""

from __future__ import annotations

import httpx

from evalkit.exceptions import JudgeError, ModelNotFoundError, RateLimitError, ServerError


def _parse_retry_after(value: str | None) -> float | None:
    """Parse a ``Retry-After`` header given in seconds.

    Args:
        value: Raw header value, or ``None``.

    Returns:
        The number of seconds, or ``None`` if absent or not numeric (HTTP-dates are ignored).
    """
    if value is None:
        return None
    try:
        return max(float(value), 0.0)
    except ValueError:
        return None


class OpenRouterJudge:
    """Judge backed by the OpenRouter chat completions endpoint.

    Args:
        api_key: OpenRouter API key.
        model: Model slug, for example ``nvidia/nemotron-3-ultra-550b-a55b:free``.
        base_url: API base URL without a trailing slash.
        timeout: Per-request timeout in seconds.
    """

    DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
    ) -> None:
        """Store connection settings."""
        self._api_key = api_key
        self._model = model
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._timeout = timeout

    async def judge(self, prompt: str) -> str:
        """Send ``prompt`` and return the model's reply.

        Args:
            prompt: The full prompt text.

        Returns:
            The text in ``choices[0].message.content``.

        Raises:
            RateLimitError: On HTTP 429. Carries ``retry_after`` when the server sent it.
            ServerError: On HTTP 5xx.
            ModelNotFoundError: On HTTP 404.
            JudgeError: On HTTP 401, other 4xx, timeouts, network errors or a malformed body.
        """
        payload = {"model": self._model, "messages": [{"role": "user", "content": prompt}]}
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(self._url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise JudgeError(
                f"OpenRouter request timed out after {self._timeout:.0f}s. "
                "Try again or raise judge.timeout."
            ) from exc
        except httpx.HTTPError as exc:
            raise JudgeError(f"Cannot reach OpenRouter at {self._url}: {exc}") from exc

        status = response.status_code
        if status == 429:
            raise RateLimitError(
                "OpenRouter rate limit hit (HTTP 429).",
                retry_after=_parse_retry_after(response.headers.get("Retry-After")),
            )
        if status >= 500:
            raise ServerError(f"OpenRouter server error (HTTP {status}).")
        if status == 404:
            raise ModelNotFoundError(
                f"OpenRouter does not know model '{self._model}' (HTTP 404). "
                "Check judge.model against https://openrouter.ai/models."
            )
        if status == 401:
            raise JudgeError("Invalid API key (HTTP 401). Check your OpenRouter API key.")
        if status >= 400:
            raise JudgeError(
                f"OpenRouter rejected the request (HTTP {status}): {response.text[:200]}"
            )
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise JudgeError(
                f"Unexpected OpenRouter response shape: {response.text[:200]!r}"
            ) from exc
        if not isinstance(content, str):
            raise JudgeError("OpenRouter returned an empty or non-text message content.")
        return content
