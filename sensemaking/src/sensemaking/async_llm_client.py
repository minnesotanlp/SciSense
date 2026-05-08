"""Async LLM client for high-concurrency vLLM server requests.

This module provides an async HTTP client for making completion requests to a vLLM server.
It uses aiohttp for truly async I/O, allowing thousands of concurrent requests.

Usage:
    async with AsyncLLMClient(model, port, semaphore) as client:
        response = await client.complete(prompt, temperature, max_tokens)
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Optional

import aiohttp


@dataclass
class CompletionResponse:
    """Response from a completion request."""
    text: str
    prompt_tokens: int
    completion_tokens: int


class AsyncLLMClient:
    """Async client for vLLM server completion requests.

    Uses aiohttp for non-blocking HTTP requests, allowing true async concurrency.
    A shared semaphore controls the maximum number of concurrent requests.
    """

    def __init__(
        self,
        model: str,
        port: int,
        semaphore: asyncio.Semaphore,
        timeout_seconds: int = 3600,
        vllm_router_hostname: str = "gpu001",
        max_retries: int = 10,
    ) -> None:
        self.model = model
        self.port = port
        self.semaphore = semaphore
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.base_url = f"http://{vllm_router_hostname}:{port}/v1/completions"
        self._session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self) -> "AsyncLLMClient":
        connector = aiohttp.TCPConnector(
            limit=0,  # No limit on connector - semaphore controls concurrency
            limit_per_host=0,
        )
        timeout = aiohttp.ClientTimeout(total=self.timeout_seconds)
        self._session = aiohttp.ClientSession(connector=connector, timeout=timeout)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._session:
            await self._session.close()
            self._session = None

    async def complete(
        self,
        prompt: str,
        temperature: float = 1.0,
        max_tokens: int = 2000,
    ) -> CompletionResponse:
        """Make a completion request to the vLLM server.

        Acquires the semaphore before making the request to control concurrency.
        Includes exponential backoff retry logic for transient failures.

        Args:
            prompt: The prompt text to complete
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            CompletionResponse with the generated text and token counts
        """
        if self._session is None:
            raise RuntimeError("Client not initialized. Use 'async with' context manager.")

        payload = {
            "model": self.model,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        retry_delay = 1
        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries):
            async with self.semaphore:
                try:
                    async with self._session.post(self.base_url, json=payload) as resp:
                        if resp.status != 200:
                            error_text = await resp.text()
                            raise aiohttp.ClientResponseError(
                                resp.request_info,
                                resp.history,
                                status=resp.status,
                                message=f"HTTP {resp.status}: {error_text}",
                                headers=resp.headers,
                            )
                        data = await resp.json()

                        # Extract response text
                        choices = data.get("choices", [])
                        if not choices:
                            raise ValueError("No choices in response")
                        text = choices[0].get("text", "").strip()

                        # Extract usage stats
                        usage = data.get("usage", {})
                        return CompletionResponse(
                            text=text,
                            prompt_tokens=usage.get("prompt_tokens", 0),
                            completion_tokens=usage.get("completion_tokens", 0),
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    last_error = e
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(retry_delay)
                        retry_delay = min(retry_delay * 2, 60)  # Cap at 60 seconds
                    continue

        # All retries exhausted
        raise RuntimeError(f"Failed after {self.max_retries} retries: {last_error}")


async def create_shared_client(
    model: str,
    port: int,
    max_concurrent: int,
) -> tuple[AsyncLLMClient, asyncio.Semaphore]:
    """Create a shared async LLM client with a semaphore for concurrency control.

    Args:
        model: The model identifier/path
        port: The vLLM server port
        max_concurrent: Maximum concurrent requests

    Returns:
        Tuple of (client, semaphore) - caller must use client as context manager
    """
    semaphore = asyncio.Semaphore(max_concurrent)
    client = AsyncLLMClient(model, port, semaphore)
    return client, semaphore
