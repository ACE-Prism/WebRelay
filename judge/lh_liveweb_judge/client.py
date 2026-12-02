"""The judge model's endpoint: one OpenAI-compatible chat-completions call, and how much may be sent."""

from __future__ import annotations

import os
import random
import re
import time
from collections.abc import Mapping, Sequence
from typing import Any
import httpx


DEFAULT_REPLY_BUDGET = 128_000


_NAMES_A_CEILING = re.compile(
    r"supported range is from \d+ \(inclusive\) to (\d+) \(exclusive\)",
    re.IGNORECASE,
)


def _output_ceiling(response: httpx.Response) -> int:
    """The model's own max-output limit, if its refusal says what it is."""

    if response.status_code != 400:
        return 0
    found = _NAMES_A_CEILING.search(response.text[:2000])
    if not found:
        return 0
    try:
        return int(found.group(1)) - 1
    except ValueError:
        return 0


def _reply_budget() -> int:
    raw = os.getenv("JUDGE_MAX_TOKENS", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return DEFAULT_REPLY_BUDGET


DEFAULT_EVIDENCE_BUDGET = 1_000_000


def evidence_budget() -> int:
    """Characters of evidence per judge prompt, overridable per deployment."""

    raw = os.getenv("JUDGE_MAX_EVIDENCE_CHARS", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return DEFAULT_EVIDENCE_BUDGET


_TOKENS_FIELD: dict[tuple[str, str], str] = {}


class QuotaRefused(RuntimeError):
    """The endpoint refused on budget, not on the merits."""


class RateLimited(RuntimeError):
    """The endpoint answered HTTP 429 on every attempt."""


class HttpReviewClient:
    """The deployment's own judge endpoint, read from the environment."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 180.0,
        max_tokens: int | None = None,
        max_attempts: int = 4,
        per_model_options: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv("JUDGE_MODEL_URL")
            or ""
        ).rstrip("/")
        self.api_key = (
            api_key
            or os.getenv("JUDGE_MODEL_API_KEY")
            or ""
        )
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens or _reply_budget()
        self.per_model_options = dict(per_model_options or {})
        self.max_attempts = max(1, int(max_attempts))
        if not self.base_url or not self.api_key:
            raise ValueError(
                "the judge needs JUDGE_MODEL_URL and JUDGE_MODEL_API_KEY"
            )

    def _backoff_seconds(self, response: httpx.Response, attempt: int) -> float:
        """How long to wait after a 429, preferring what the server asked for."""

        header = (response.headers.get("retry-after") or "").strip()
        if header.isdigit():
            return min(float(header), 60.0)
        return min(2.0**attempt, 30.0) * (1.0 + random.random())

    def ask(self, model: str, prompt: str | Sequence[Mapping[str, Any]]) -> str:
        """One chat-completions call, and the text of its reply.

        The output limit goes out as ``max_tokens``. An endpoint that refuses that field and
        names ``max_completion_tokens`` is asked again with the second, and from then on.
        """

        if not isinstance(prompt, str):
            prompt = [dict(part) for part in prompt]
        last: httpx.Response | None = None
        budget = self.max_tokens
        endpoint = (self.base_url, model)
        for attempt in range(self.max_attempts):
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"authorization": f"Bearer {self.api_key}"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    _TOKENS_FIELD.get(endpoint, "max_tokens"): budget,
                    **self.per_model_options.get(model, {}),
                },
                timeout=self.timeout_seconds,
            )
            if response.status_code == 429:
                last = response
                if attempt + 1 < self.max_attempts:
                    time.sleep(self._backoff_seconds(response, attempt))
                    continue
                break
            if response.status_code in {402, 403}:
                raise QuotaRefused(
                    f"{model}: HTTP {response.status_code} reserving "
                    f"{self.max_tokens} reply tokens. Check the account balance "
                    f"before lowering the reservation. Endpoint said: "
                    f"{response.text[:300]}"
                )
            if (
                response.status_code == 400
                and endpoint not in _TOKENS_FIELD
                and "max_completion_tokens" in response.text[:2000]
            ):
                _TOKENS_FIELD[endpoint] = "max_completion_tokens"
                continue
            ceiling = _output_ceiling(response)
            if ceiling and ceiling < budget:
                budget = ceiling
                continue
            if not response.is_success:
                raise httpx.HTTPStatusError(
                    f"{model}: HTTP {response.status_code}. Endpoint said: {response.text[:300]}",
                    request=response.request,
                    response=response,
                )
            payload = response.json()
            return str(payload["choices"][0]["message"]["content"])
        raise RateLimited(
            f"{model}: HTTP 429 on all {self.max_attempts} attempts. This is "
            f"concurrency, not balance -- lower --concurrency. "
            f"Endpoint said: "
            f"{last.text[:300] if last is not None else ''}"
        )
