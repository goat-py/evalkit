"""Tests for RetryingJudge and the HTTP judges, with HTTP mocked by respx."""

from __future__ import annotations

import asyncio

import httpx
import pytest
import respx

from evalkit.exceptions import (
    JudgeError,
    ModelNotFoundError,
    RateLimitError,
    RetriesExhaustedError,
)
from evalkit.judges import OllamaJudge, OpenRouterJudge, RetryingJudge

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OLLAMA_URL = "http://localhost:11434/api/chat"


def ok_response(text: str = "FAITHFUL: yes\nSCORE: 1.0") -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


class SleepRecorder:
    """Awaitable sleep replacement that records requested delays."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def make_judge(sleeper: SleepRecorder, max_attempts: int = 3) -> RetryingJudge:
    inner = OpenRouterJudge(api_key="k", model="m")
    return RetryingJudge(inner, max_attempts=max_attempts, backoff_base=2.0, sleep=sleeper)


async def test_success_on_first_try(respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(OPENROUTER_URL).mock(return_value=ok_response("hello"))
    sleeper = SleepRecorder()
    assert await make_judge(sleeper).judge("prompt") == "hello"
    assert route.call_count == 1
    assert sleeper.delays == []


async def test_success_after_429(respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(OPENROUTER_URL).mock(
        side_effect=[httpx.Response(429), ok_response("later")]
    )
    sleeper = SleepRecorder()
    assert await make_judge(sleeper).judge("prompt") == "later"
    assert route.call_count == 2
    assert sleeper.delays == [1.0]  # backoff_base ** 0


async def test_retry_after_header_is_respected(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(OPENROUTER_URL).mock(
        side_effect=[httpx.Response(429, headers={"Retry-After": "7"}), ok_response()]
    )
    sleeper = SleepRecorder()
    await make_judge(sleeper).judge("prompt")
    assert sleeper.delays == [7.0]


async def test_max_attempts_exhausted_raises_wrapped_error(respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(OPENROUTER_URL).mock(return_value=httpx.Response(429))
    sleeper = SleepRecorder()
    with pytest.raises(RetriesExhaustedError, match="3 attempts") as info:
        await make_judge(sleeper, max_attempts=3).judge("prompt")
    assert isinstance(info.value.last_exception, RateLimitError)
    assert route.call_count == 3
    assert sleeper.delays == [1.0, 2.0]  # no sleep after the final attempt


async def test_5xx_is_retried(respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(OPENROUTER_URL).mock(
        side_effect=[httpx.Response(503), httpx.Response(500), ok_response("fine")]
    )
    assert await make_judge(SleepRecorder()).judge("prompt") == "fine"
    assert route.call_count == 3


async def test_cancellation_propagates_immediately() -> None:
    started = asyncio.Event()

    class Hanging:
        async def judge(self, prompt: str) -> str:
            started.set()
            await asyncio.Event().wait()
            return "never"

    sleeper = SleepRecorder()
    task = asyncio.create_task(RetryingJudge(Hanging(), sleep=sleeper).judge("p"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sleeper.delays == []


async def test_invalid_api_key_is_not_retried(respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(OPENROUTER_URL).mock(return_value=httpx.Response(401))
    with pytest.raises(JudgeError, match="Invalid API key"):
        await make_judge(SleepRecorder()).judge("prompt")
    assert route.call_count == 1


async def test_unknown_model_is_not_retried(respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(OPENROUTER_URL).mock(return_value=httpx.Response(404))
    with pytest.raises(ModelNotFoundError, match="openrouter.ai/models"):
        await make_judge(SleepRecorder()).judge("prompt")
    assert route.call_count == 1


async def test_openrouter_timeout_becomes_judge_error(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(OPENROUTER_URL).mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(JudgeError, match="timed out"):
        await OpenRouterJudge(api_key="k", model="m").judge("prompt")


async def test_openrouter_malformed_body(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(OPENROUTER_URL).mock(return_value=httpx.Response(200, json={"oops": 1}))
    with pytest.raises(JudgeError, match="Unexpected OpenRouter response"):
        await OpenRouterJudge(api_key="k", model="m").judge("prompt")


async def test_ollama_success_parses_message_content(respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(OLLAMA_URL).mock(
        return_value=httpx.Response(
            200, json={"message": {"role": "assistant", "content": "FAITHFUL: yes"}}
        )
    )
    judge = OllamaJudge(model="llama3.2", base_url="http://localhost:11434")
    assert await judge.judge("prompt") == "FAITHFUL: yes"
    body = route.calls.last.request.read()
    assert b'"stream":false' in body.replace(b" ", b"")
    assert b'"model":"llama3.2"' in body.replace(b" ", b"")


async def test_ollama_connect_error_has_clear_message(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(OLLAMA_URL).mock(side_effect=httpx.ConnectError("refused"))
    judge = OllamaJudge(model="llama3.2", base_url="http://localhost:11434")
    with pytest.raises(JudgeError, match="Cannot reach Ollama at http://localhost:11434"):
        await judge.judge("prompt")


async def test_ollama_missing_model(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(OLLAMA_URL).mock(return_value=httpx.Response(404))
    judge = OllamaJudge(model="llama3.2", base_url="http://localhost:11434")
    with pytest.raises(ModelNotFoundError, match="ollama pull llama3.2"):
        await judge.judge("prompt")


def test_retrying_judge_rejects_zero_attempts() -> None:
    with pytest.raises(ValueError):
        RetryingJudge(OpenRouterJudge(api_key="k", model="m"), max_attempts=0)
