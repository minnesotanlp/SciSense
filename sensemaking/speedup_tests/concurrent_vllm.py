#!/usr/bin/env python3
"""
Concurrent vLLM benchmark tool.

Sends concurrent requests to a vLLM server and measures throughput.
Designed to handle thousands of concurrent connections efficiently.

Usage
-----

Template:
    python concurrent_vllm.py <MAX_JOBS> <PORT> [-k K]

Run with 1 concurrent job to the server on port 9001 with verbose outputting:
    python concurrent_vllm.py 1 9001

Run with 8192 concurrent jobs to the server on port 8000, setting k large enough such that we don't stop early due to k-stopping criterion:
    python concurrent_vllm.py 8192 9001 -k 10000

Run with 1 concurrent job to the server on port 9001, only output the CSV line:
    python concurrent_vllm.py 1 9001 --quiet

Output (CSV)
------------
    measurement_window_sec,prompt_tokens,completion_tokens,total_tokens,avg_input_tps,avg_output_tps,avg_total_tps
"""

import argparse
import asyncio
import secrets
import sys
import time
from dataclasses import dataclass

import aiohttp

# -----------------------------
# Load shaping parameters
# -----------------------------
RAMP_BATCH_SIZE = 256      # how many tasks to create at once
RAMP_BATCH_DELAY = 0.01   # seconds between batches (10ms)

MODEL_ID = "/lustre/fs0/scratch/jmooney/hf_cache/hub/models--Qwen--Qwen3-235B-A22B-Instruct-2507/snapshots/ac9c66cc9b46af7306746a9250f23d47083d689e"

PROMPTS = [
    "Explain in precise technical terms how DNS resolution works from a client requesting a domain name to receiving the final IP address, including recursive resolvers, root servers, TLD servers, and authoritative name servers.",
    "Write a short fictional scene in which a linguist and a cryptographer attempt to communicate with an alien species that uses probability distributions rather than symbols as its primary language.",
    "Derive the Bellman optimality equations for a discounted infinite-horizon Markov Decision Process, and explain how value iteration converges under contraction mapping assumptions.",
    "Compare and contrast event-driven concurrency models (epoll, kqueue, IOCP) with thread-per-request models in high-throughput network servers, focusing on cache locality, context switching, tail latency, and failure modes.",
    "Analyze the ethical, legal, and economic implications of fully autonomous weapons systems, with emphasis on accountability, escalation dynamics, and international humanitarian law.",
    "Explain how the immune system distinguishes self from non-self at the molecular level, including the roles of MHC presentation, central and peripheral tolerance, clonal deletion, and regulatory T cells.",
    "You are asked to produce a comprehensive, analytically rigorous response that begins with a concise scientific foundation and then expands into a historically grounded geopolitical analysis...",
    "You are tasked with writing a deep technical essay on the evolution of large language model training paradigms...",
    "Construct a legal argument both for and against the admissibility of algorithmically generated evidence in criminal trials, considering standards of reliability, explainability, chain of custody, and the right to confront one's accuser.",
    "Is mathematical truth discovered or invented? Analyze this question through the lenses of Platonism, formalism, intuitionism, and structuralism, and explain how each perspective would interpret the status of unprovable but intuitively compelling conjectures.",
    # "What is the capital of France?",
    # "What is 2 + 2? Relate this briefly to Peano arithmetic.",
]


@dataclass
class RequestResult:
    prompt_tokens: int
    completion_tokens: int
    finish_time: float


class ProgressTracker:
    """Track and report progress every N completions."""

    def __init__(self, total: int, interval: int = 100, quiet: bool = False):
        self.total = total
        self.interval = interval
        self.completed = 0
        self.lock = asyncio.Lock()
        self.quiet = quiet

    async def increment(self) -> None:
        async with self.lock:
            self.completed += 1
            if not self.quiet and (self.completed % self.interval == 0 or self.completed == self.total):
                print(
                    f"Progress: {self.completed}/{self.total} requests completed",
                    file=sys.stderr,
                )


async def send_request(
    session: aiohttp.ClientSession,
    api_url: str,
    prompt: str,
    semaphore: asyncio.Semaphore,
    progress: ProgressTracker,
    quiet: bool = False,
) -> RequestResult:
    """Send a single request to the vLLM server."""
    nonce = secrets.token_urlsafe(16)
    full_prompt = f"RUN_ID:{nonce}\nIgnore the run id above.\n{prompt}"

    payload = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": full_prompt}],
    }

    async with semaphore:
        try:
            async with session.post(api_url, json=payload) as resp:
                if resp.status != 200:
                    raise aiohttp.ClientResponseError(
                        resp.request_info,
                        resp.history,
                        status=resp.status,
                        message=f"HTTP {resp.status}",
                        headers=resp.headers,
                    )
                data = await resp.json()
                finish_time = time.perf_counter()

                usage = data.get("usage", {})
                result = RequestResult(
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    finish_time=finish_time,
                )
        except asyncio.CancelledError:
            # Task was cancelled during early exit, not an error
            raise
        except aiohttp.ClientError as e:
            if not quiet:
                print(f"Request failed (ClientError): {type(e).__name__}: {e}", file=sys.stderr)
            result = RequestResult(
                prompt_tokens=0,
                completion_tokens=0,
                finish_time=time.perf_counter(),
            )
        except Exception as e:
            if not quiet:
                print(f"Request failed ({type(e).__name__}): {e}", file=sys.stderr)
            result = RequestResult(
                prompt_tokens=0,
                completion_tokens=0,
                finish_time=time.perf_counter(),
            )

        await progress.increment()
        return result


async def run_benchmark(max_jobs: int, port: int, k: int = 10, quiet: bool = False) -> None:
    """Run the benchmark with the specified concurrency."""
    api_url = f"http://localhost:{port}/v1/chat/completions"

    # Sample size: number of completions to measure (capped at max_jobs)
    sample_size = min(len(PROMPTS) * k, max_jobs)
    # Total requests to launch (enough to keep server saturated)
    total_prompts = max_jobs * 2

    # Create connector with high connection limit
    connector = aiohttp.TCPConnector(limit=max_jobs + 100, limit_per_host=max_jobs + 100)
    timeout = aiohttp.ClientTimeout(total=3600)  # 60 minute timeout per request

    semaphore = asyncio.Semaphore(max_jobs)
    # Progress interval: every 10% or every 10 completions, whichever is larger
    progress_interval = max(10, sample_size // 10)
    progress = ProgressTracker(total=sample_size, interval=progress_interval, quiet=quiet)

    if not quiet:
        print(f"Launching {total_prompts} requests with {max_jobs} concurrent, measuring {sample_size} completions", file=sys.stderr)

    results: list[RequestResult] = []

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        start_time = time.perf_counter()
        tasks = []

        # Ramped launch: submit requests in small bursts to avoid socket storms
        for i in range(total_prompts):
            tasks.append(
                asyncio.create_task(
                    send_request(session, api_url, PROMPTS[i % len(PROMPTS)], semaphore, progress, quiet)
                )
            )

            # After every batch, yield to the event loop briefly
            if (i + 1) % RAMP_BATCH_SIZE == 0:
                await asyncio.sleep(RAMP_BATCH_DELAY)

        # Collect results as they complete, exit early after sample_size
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)

            if len(results) >= sample_size:
                # We have enough results, cancel remaining tasks
                for task in tasks:
                    if not task.done():
                        task.cancel()
                break

    # Calculate metrics for the saturated window
    total_in = sum(r.prompt_tokens for r in results)
    total_out = sum(r.completion_tokens for r in results)
    total_tokens = total_in + total_out

    # Saturated window ends when MAX_JOBS-th request completes
    mid_time = max(r.finish_time for r in results)
    sat_time = mid_time - start_time

    if sat_time <= 0:
        print("Error: measurement window is zero or negative", file=sys.stderr)
        sys.exit(1)

    avg_in_tps = total_in / sat_time
    avg_out_tps = total_out / sat_time
    avg_total_tps = total_tokens / sat_time

    # Output CSV
    print(
        f"{sat_time:.3f},{total_in},{total_out},{total_tokens},"
        f"{avg_in_tps:.2f},{avg_out_tps:.2f},{avg_total_tps:.2f}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark vLLM server with concurrent requests"
    )
    parser.add_argument("max_jobs", type=int, help="Number of concurrent requests")
    parser.add_argument(
        "port", type=int, choices=[8000, 9001, 9002, 9003], help="Server port (8000 or 9001 or 9002 or 9003)"
    )
    parser.add_argument(
        "-k", type=int, default=10,
        help="Sample multiplier: measure len(PROMPTS)*k completions (default: 10)"
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true",
        help="Quiet mode: only output the CSV line, suppress all other output"
    )

    args = parser.parse_args()

    if args.max_jobs < 1:
        print("MAX_JOBS must be a positive integer", file=sys.stderr)
        sys.exit(1)

    if args.k < 1:
        print("k must be a positive integer", file=sys.stderr)
        sys.exit(1)

    asyncio.run(run_benchmark(args.max_jobs, args.port, args.k, args.quiet))


if __name__ == "__main__":
    main()
