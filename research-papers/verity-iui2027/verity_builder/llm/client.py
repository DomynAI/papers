# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""The only module that talks to an LLM provider.

Any OpenAI-compatible chat-completions endpoint works (vLLM, OpenAI, a hosted
gateway). Endpoint, key and model come from the caller; ``verity_web.config``
reads them from the environment.
"""

from __future__ import annotations

from typing import Any

import httpx
from openai import OpenAI

_SYSTEM_PROMPT = "You are a helpful data quality assistant."


class LLMClient:
    """Chat-completions client for one endpoint and one model."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 600.0,
        max_connections: int = 256,
    ) -> None:
        """Create the client.

        Args:
            base_url: Endpoint URL, such as ``http://localhost:8000/v1``.
            api_key: Key for the endpoint.
            model: Model identifier used when a call names none.
            timeout: Seconds before a request is abandoned.
            max_connections: Size of the HTTP connection pool.

        Raises:
            ValueError: If no API key is given.
        """
        if not api_key or api_key == "EMPTY":
            msg = (
                "VERITY_LLM_API_KEY not set. Please create a .env file with your API key. "
                "See .env.example for template."
            )
            raise ValueError(msg)
        # Size the connection pool to the real concurrency (max_workers x n_self_consistency).
        # The OpenAI SDK's default pool of 100 throttles at 8 outer x 15 inner = 120 requests.
        self._client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            http_client=httpx.Client(
                limits=httpx.Limits(
                    max_connections=max_connections,
                    max_keepalive_connections=max_connections // 2,
                )
            ),
        )
        self.model = model

    def _create(
        self, prompt: str, *, model: str | None, temperature: float, max_tokens: int, **extra: Any
    ) -> list[str]:
        response = self._client.chat.completions.create(
            model=model or self.model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            **extra,
        )
        return [(choice.message.content or "") for choice in (response.choices or [])]

    def complete(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.7,
        reasoning: str = "auto",
        max_tokens: int = 2048,
    ) -> str:
        """Return one completion for ``prompt``.

        Args:
            prompt: The user message.
            model: Model identifier; defaults to the client's model.
            temperature: Sampling temperature.
            reasoning: Accepted for the Level 2 adapter protocol; the endpoint receives no such parameter.
            max_tokens: Completion token limit.

        Returns:
            The completion text.
        """
        del reasoning
        return self._create(prompt, model=model, temperature=temperature, max_tokens=max_tokens)[0]

    def complete_n(
        self,
        prompt: str,
        *,
        n: int,
        model: str | None = None,
        temperature: float = 0.7,
        reasoning: str = "auto",
        max_tokens: int = 2048,
    ) -> list[str]:
        """Return ``n`` completions for one prompt in a single request, using the ``n`` parameter.

        If the endpoint returns fewer than ``n`` choices, the rest are fetched one at a
        time. If it rejects ``n``, all ``n`` are fetched one at a time.

        Args:
            prompt: The user message.
            n: Number of completions.
            model: Model identifier; defaults to the client's model.
            temperature: Sampling temperature.
            reasoning: Accepted for the Level 2 adapter protocol; the endpoint receives no such parameter.
            max_tokens: Completion token limit.

        Returns:
            Exactly ``n`` completion texts.
        """
        if n <= 0:
            return []

        def one() -> str:
            return self.complete(
                prompt, model=model, temperature=temperature, reasoning=reasoning, max_tokens=max_tokens
            )

        try:
            texts = self._create(prompt, model=model, temperature=temperature, max_tokens=max_tokens, n=n)
            while len(texts) < n:
                texts.append(one())
        except Exception:
            return [one() for _ in range(n)]
        return texts[:n]
