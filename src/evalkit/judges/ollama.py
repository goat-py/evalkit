"""Ollama judge (local models via the /api/chat endpoint)."""

from __future__ import annotations

import os

import httpx

from evalkit.exceptions import JudgeError, ModelNotFoundError, ServerError

DEFAULT_OLLAMA_URL = "http://localhost:11434"


class OllamaJudge:
    """Judge backed by a local Ollama server.

    Sends ``POST {base_url}/api/chat`` with ``stream: false`` and reads
    ``response["message"]["content"]``.

    Args:
        model: Ollama model name, for example ``llama3.2``.
        base_url: Server URL. Falls back to ``$OLLAMA_HOST`` and then
            ``http://localhost:11434``.
        timeout: Per-request timeout in seconds. Local models can be slow, so keep it generous.
    """

    def __init__(self, model: str, base_url: str | None = None, timeout: float = 120.0) -> None:
        """Store connection settings."""
        resolved = base_url or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_URL
        self._base_url = resolved.rstrip("/")
        self._url = f"{self._base_url}/api/chat"
        self._model = model
        self._timeout = timeout

    async def judge(self, prompt: str) -> str:
        """Send ``prompt`` and return the model's reply.

        Args:
            prompt: The full prompt text.

        Returns:
            The assistant message content.

        Raises:
            JudgeError: If the server is unreachable, times out, rejects the request or returns
                a malformed body.
            ModelNotFoundError: On HTTP 404 (model not pulled).
            ServerError: On HTTP 5xx.
        """
        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(self._url, json=payload)
        except httpx.ConnectError as exc:
            raise JudgeError(
                f"Cannot reach Ollama at {self._base_url}. Is Ollama running? "
                "See docs/how-to/ollama.md"
            ) from exc
        except httpx.TimeoutException as exc:
            raise JudgeError(
                f"Ollama request timed out after {self._timeout:.0f}s. "
                "The model may still be loading; try again or raise judge.timeout."
            ) from exc
        except httpx.HTTPError as exc:
            raise JudgeError(f"Ollama request failed: {exc}") from exc

        status = response.status_code
        if status == 404:
            raise ModelNotFoundError(
                f"Ollama has no model '{self._model}'. Run: ollama pull {self._model}"
            )
        if status >= 500:
            raise ServerError(f"Ollama server error (HTTP {status}).")
        if status >= 400:
            raise JudgeError(f"Ollama rejected the request (HTTP {status}): {response.text[:200]}")
        try:
            content = response.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise JudgeError(f"Unexpected Ollama response shape: {response.text[:200]!r}") from exc
        if not isinstance(content, str):
            raise JudgeError("Ollama returned a non-text message content.")
        return content
