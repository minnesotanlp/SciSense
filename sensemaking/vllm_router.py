#!/usr/bin/env python3
"""
vLLM Router (round-robin)
"""

import argparse
import asyncio
import itertools
import logging
import time
from typing import Optional, Tuple
from logging.handlers import TimedRotatingFileHandler

import aiohttp
from quart import Quart, Response, jsonify, request

app = Quart(__name__)

# -----------------------------
# Argument parsing
# -----------------------------
parser = argparse.ArgumentParser(description="vLLM round-robin router")
parser.add_argument("--port", type=int, default=9001)
parser.add_argument(
    "--servers",
    type=int,
    nargs="+",
    choices=range(1, 9),
    default=[3],
)
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--limit-per-host", type=int, default=0)
parser.add_argument("--keepalive-timeout", type=int, default=30)
parser.add_argument("--backend-connect-timeout", type=float, default=10.0)
parser.add_argument("--backend-sock-read-timeout", type=float, default=3600.0)
parser.add_argument("--backend-total-timeout", type=float, default=0.0)

args = parser.parse_args()

ROUTER_PORT = args.port
SERVER_IDS = args.servers

# -----------------------------
# Logging (HOURLY ROTATION)
# -----------------------------
LOG_DIR = "/lustre/fs0/scratch/jmooney/sciphi-data/outputs/Qwen235B_outputs_large_run/server_logging"
LOG_PATH = f"{LOG_DIR}/log.out"

request_logger = logging.getLogger("vllm_router.requests")
request_logger.setLevel(logging.INFO)
request_logger.propagate = False

handler = TimedRotatingFileHandler(
    LOG_PATH,
    when="H",
    interval=1,
    backupCount=168,   # 7 days of hourly logs
    encoding="utf-8",
)
handler.suffix = "%Y%m%d-%H"
handler.setFormatter(logging.Formatter("%(asctime)s - %(message)s"))
request_logger.addHandler(handler)

# -----------------------------
# Backend server selection
# -----------------------------
SERVER_TEMPLATE = "http://gpu{:03d}:8000/v1"
servers = [SERVER_TEMPLATE.format(i) for i in SERVER_IDS]
if not servers:
    raise RuntimeError("No backend servers selected.")

print(f"[router] Using backends: {servers}")
print(f"[router] Listening on port: {ROUTER_PORT}")

# -----------------------------
# Round-robin state
# -----------------------------
rr = itertools.cycle(servers)
rr_lock = asyncio.Lock()

async def get_next_server() -> str:
    async with rr_lock:
        return next(rr)

# -----------------------------
# Connection pool + session
# -----------------------------
session: Optional[aiohttp.ClientSession] = None

def _make_timeout() -> aiohttp.ClientTimeout:
    total = None if args.backend_total_timeout == 0 else args.backend_total_timeout
    return aiohttp.ClientTimeout(
        total=total,
        sock_connect=args.backend_connect_timeout,
        sock_read=args.backend_sock_read_timeout,
    )

async def init_session() -> None:
    global session
    connector = aiohttp.TCPConnector(
        limit=args.limit,
        limit_per_host=args.limit_per_host,
        keepalive_timeout=args.keepalive_timeout,
        ttl_dns_cache=60,
    )
    session = aiohttp.ClientSession(connector=connector, timeout=_make_timeout())

# -----------------------------
# Backend request helper
# -----------------------------
async def forward_request(
    data: dict,
    stream: bool,
    endpoint: str,
) -> Tuple[Optional[aiohttp.ClientResponse], Optional[dict], Optional[Tuple[int, str]]]:

    assert session is not None, "Session not initialized"

    tried = 0
    last_err = None

    while tried < len(servers):
        server = await get_next_server()
        url = f"{server}/{endpoint}"

        try:
            resp = await session.post(url, json=data)

            if resp.status < 200 or resp.status >= 300:
                body = await resp.text()
                await resp.release()
                return None, None, (resp.status, body)

            if stream:
                return resp, None, None
            else:
                js = await resp.json()
                await resp.release()
                return None, js, None

        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            last_err = e
            tried += 1
        except Exception as e:
            last_err = e
            tried += 1

    if last_err is not None:
        print(f"[router] All backends failed for {endpoint}: {type(last_err).__name__}: {last_err}")

    return None, None, None

# -----------------------------
# Helpers
# -----------------------------
def _extract_usage(js: Optional[dict]) -> Tuple[str, str]:
    """
    Returns (input_tokens, output_tokens) as strings.
    If unavailable, returns ("N/A", "N/A").
    """
    if not js:
        return "N/A", "N/A"

    usage = js.get("usage")
    if not isinstance(usage, dict):
        return "N/A", "N/A"

    in_tok = usage.get("prompt_tokens")
    out_tok = usage.get("completion_tokens")

    if in_tok is None or out_tok is None:
        return "N/A", "N/A"

    return str(in_tok), str(out_tok)

# -----------------------------
# Routes
# -----------------------------
@app.route("/v1/chat/completions", methods=["POST"])
async def chat_completions():
    start_time = time.time()
    data = await request.get_json()
    stream = bool(data.get("stream", False))

    if stream:
        async def generate():
            resp, _, err = await forward_request(data, stream=True, endpoint="chat/completions")
            if err is not None:
                status, body = err
                yield f"data: {body}\n\n".encode("utf-8", errors="ignore")
                return
            if resp is None:
                yield b'data: {"error":"All vLLM backends unreachable"}\n\n'
                return

            try:
                async for chunk in resp.content.iter_chunked(8192):
                    yield chunk
            finally:
                resp.close()

            duration = time.time() - start_time
            request_logger.info(
                f"chat/completions (stream) - Duration: {duration:.3f}s "
                f"input_tokens=N/A output_tokens=N/A"
            )

        return Response(generate(), content_type="text/event-stream")

    # ---------- non-stream ----------
    _, js, err = await forward_request(data, stream=False, endpoint="chat/completions")
    duration = time.time() - start_time
    in_tok, out_tok = _extract_usage(js)

    if err is not None:
        status, body = err
        request_logger.info(
            f"chat/completions - Duration: {duration:.3f}s "
            f"input_tokens={in_tok} output_tokens={out_tok} (backend {status})"
        )
        return Response(body, status=status, content_type="application/json")

    if js is None:
        request_logger.info(
            f"chat/completions - Duration: {duration:.3f}s "
            f"input_tokens={in_tok} output_tokens={out_tok} (failed: all backends)"
        )
        return jsonify({"error": "All vLLM backend instances are unreachable"}), 503

    request_logger.info(
        f"chat/completions - Duration: {duration:.3f}s "
        f"input_tokens={in_tok} output_tokens={out_tok}"
    )
    return jsonify(js)

@app.route("/v1/completions", methods=["POST"])
async def completions():
    start_time = time.time()
    data = await request.get_json()
    stream = bool(data.get("stream", False))

    if stream:
        async def generate():
            resp, _, err = await forward_request(data, stream=True, endpoint="completions")
            if err is not None:
                status, body = err
                yield f"data: {body}\n\n".encode("utf-8", errors="ignore")
                return
            if resp is None:
                yield b'data: {"error":"All vLLM backends unreachable"}\n\n'
                return

            try:
                async for chunk in resp.content.iter_chunked(8192):
                    yield chunk
            finally:
                resp.close()

            duration = time.time() - start_time
            request_logger.info(
                f"completions (stream) - Duration: {duration:.3f}s "
                f"input_tokens=N/A output_tokens=N/A"
            )

        return Response(generate(), content_type="text/event-stream")

    # ---------- non-stream ----------
    _, js, err = await forward_request(data, stream=False, endpoint="completions")
    duration = time.time() - start_time
    in_tok, out_tok = _extract_usage(js)

    if err is not None:
        status, body = err
        request_logger.info(
            f"completions - Duration: {duration:.3f}s "
            f"input_tokens={in_tok} output_tokens={out_tok} (backend {status})"
        )
        return Response(body, status=status, content_type="application/json")

    if js is None:
        request_logger.info(
            f"completions - Duration: {duration:.3f}s "
            f"input_tokens={in_tok} output_tokens={out_tok} (failed: all backends)"
        )
        return jsonify({"error": "All vLLM backend instances are unreachable"}), 503

    request_logger.info(
        f"completions - Duration: {duration:.3f}s "
        f"input_tokens={in_tok} output_tokens={out_tok}"
    )
    return jsonify(js)

# -----------------------------
# Lifecycle hooks
# -----------------------------
@app.before_serving
async def startup():
    await init_session()

@app.after_serving
async def cleanup():
    global session
    if session is not None:
        await session.close()
        session = None

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=ROUTER_PORT)
