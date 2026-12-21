"""Calls to OpenAI-compatible chat endpoints (Ollama, vLLM, hosted APIs) over plain HTTP.

``POST {base_url}/chat/completions``; the base URL includes the version path, e.g.
``http://localhost:11434/v1`` for Ollama. Timeouts and ``max_tokens`` come from the serving
config. 429 and 5xx answers are retried with exponential back-off. The API key is sent as a
bearer token and never logged nor put in an error message.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import httpx

log = logging.getLogger(__name__)


class ModelCallError(RuntimeError):
    """The endpoint could not be reached or returned no usable answer."""


@dataclass(frozen=True)
class ChatResult:
    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    #: True when the endpoint returned no ``usage`` and tokens were estimated (4 chars / token).
    usage_estimated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _scrub(text: str, api_key: str | None) -> str:
    """Remove the key (and its common 4-character tails) from an upstream error body."""
    if not api_key:
        return text
    text = text.replace(api_key, "***")
    if len(api_key) >= 12:  # providers often echo "sk-...ABCD"
        text = text.replace(api_key[-4:], "***")
    return text


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


class ChatClient:
    """Synchronous client; ``transport`` and ``sleep`` let tests replace the network and time."""

    def __init__(
        self,
        timeout_s: float = 60.0,
        max_tokens: int = 1024,
        max_retries: int = 2,
        backoff_s: float = 1.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_tokens = int(max_tokens)
        self.max_retries = int(max_retries)
        self.backoff_s = float(backoff_s)
        self._sleep = sleep
        self._http = httpx.Client(timeout=timeout_s, transport=transport)

    def _post(self, url: str, body: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
        """POST with retries on 429 / 5xx (``backoff_s * 2**attempt``); errors propagate."""
        for attempt in range(self.max_retries + 1):
            response = self._http.post(url, json=body, headers=headers)
            if response.status_code not in _RETRY_STATUS or attempt == self.max_retries:
                return response
            delay = self.backoff_s * 2**attempt
            log.info("HTTP %d from %s, retry in %.1f s", response.status_code, url, delay)
            self._sleep(delay)
        raise AssertionError("unreachable")

    def close(self) -> None:
        self._http.close()

    def chat(
        self,
        base_url: str,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        api_key: str | None = None,
        max_tokens: int | None = None,
    ) -> ChatResult:
        url = base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        body = {
            "model": model,
            "messages": [dict(message) for message in messages],
            "max_tokens": int(max_tokens or self.max_tokens),
            "stream": False,
        }
        start = time.perf_counter()
        try:
            response = self._post(url, body, headers)
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, UnicodeError) as error:
            # Only the exception type: a message could quote the URL or the header (the key).
            raise ModelCallError(f"{model} at {base_url}: {type(error).__name__}") from None
        latency_ms = (time.perf_counter() - start) * 1000.0
        if response.status_code >= 400:
            detail = _scrub(response.text[:300].strip(), api_key)
            raise ModelCallError(f"{model} at {base_url}: HTTP {response.status_code} {detail}")
        try:
            data = response.json()
            text = data["choices"][0]["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ModelCallError(f"{model} at {base_url}: malformed response") from error
        usage = data.get("usage") or {}
        if "prompt_tokens" in usage and "completion_tokens" in usage:
            tokens_in, tokens_out, estimated = (
                int(usage["prompt_tokens"]),
                int(usage["completion_tokens"]),
                False,
            )
        else:
            prompt_text = " ".join(str(m.get("content", "")) for m in messages)
            tokens_in, tokens_out, estimated = (
                _estimate_tokens(prompt_text),
                _estimate_tokens(text),
                True,
            )
        log.debug("model call %s: %.0f ms, %d+%d tokens", model, latency_ms, tokens_in, tokens_out)
        return ChatResult(text, tokens_in, tokens_out, latency_ms, estimated)

    def ping(self, base_url: str, model: str, api_key: str | None = None) -> ChatResult:
        """Connection test: one short question with a small ``max_tokens``."""
        return self.chat(
            base_url, model, [{"role": "user", "content": "Reply with OK."}], api_key, max_tokens=8
        )
