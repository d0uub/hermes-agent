"""
Qwen Web adapter — translates OpenAI-format requests into chat.qwen.ai API calls.

Provides a sync httpx transport that intercepts ``/v1/chat/completions``
and rewrites them into the chat.qwen.ai REST+SSE protocol, then re-formats
the SSE stream back into OpenAI-compatible ``data: {...}`` chunks.

Usage in run_agent.py:
    from hermes_cli.qwen_web import QwenWebTransport
    transport = QwenWebTransport(jwt_token="...")
    http_client = httpx.Client(transport=transport)
    client = OpenAI(api_key="dummy", base_url="https://chat.qwen.ai/v1",
                    http_client=http_client)
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Iterator

import httpx

import logging
_log = logging.getLogger(__name__)

QWEN_AI_BASE = "https://chat.qwen.ai"

DEFAULT_HEADERS = {
    "accept": "application/json, text/event-stream",
    "content-type": "application/json",
    "bx-v": "2.5.36",
    "source": "web",
    "x-platform": "pc",
    "origin": "https://chat.qwen.ai",
    "referer": "https://chat.qwen.ai/",
    "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/137.0.0.0 Safari/537.36",
}

# Model name aliases — user-friendly → chat.qwen.ai model_id
MODEL_MAP = {
    "qwen3.6-plus": "qwen3.6-plus",
    "qwen3.5-plus": "qwen3.5-plus",
    "qwen3.5-flash": "qwen3.5-flash",
    "qwen3-max": "qwen-max-latest",
    "qwen3-coder": "qwen3-coder",
    "qwen3-coder-plus": "qwen3-coder-plus",
    "qwen2.5-max": "qwen2.5-max",
    "qwen": "qwen-max-latest",
}


def _map_model(model: str) -> str:
    return MODEL_MAP.get(model, model)


def _flatten_messages(messages: list[dict]) -> str:
    """Flatten OpenAI messages into a single user_content string."""
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            text_parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text_parts.append(block["text"])
                elif isinstance(block, str):
                    text_parts.append(block)
            content = "\n".join(text_parts)
        if role == "system":
            parts.append(f"System: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
        else:
            parts.append(f"User: {content}")
    return "\n\n".join(parts)


def _create_chat(client: httpx.Client, headers: dict, model_id: str) -> str:
    """Create a temporary chat session (临时聊天), return chat_id."""
    resp = client.post(
        f"{QWEN_AI_BASE}/api/v2/chats/new",
        headers={**headers, "X-Request-Id": str(uuid.uuid4()), "Referer": f"{QWEN_AI_BASE}/c/guest"},
        json={
            "title": "New Chat",
            "models": [model_id],
            "chat_mode": "local",
            "chat_type": "t2t",
            "timestamp": int(time.time() * 1000),
        },
    )
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, dict):
        return data.get("data", {}).get("id", "") or data.get("id") or data.get("chat_id", "")
    return str(data)


def _delete_chat(client: httpx.Client, headers: dict, chat_id: str):
    """Delete a chat session (fire-and-forget)."""
    try:
        client.delete(f"{QWEN_AI_BASE}/api/v2/chats/{chat_id}", headers=headers)
    except Exception:
        pass


class _SSEByteStream(httpx.SyncByteStream):
    """Wraps a generator of bytes into an httpx SyncByteStream."""

    def __init__(self, gen: Iterator[bytes]):
        self._gen = gen

    def __iter__(self) -> Iterator[bytes]:
        return self._gen

    def close(self):
        if hasattr(self._gen, "close"):
            self._gen.close()


def _stream_completion(
    client: httpx.Client,
    headers: dict,
    chat_id: str,
    model_id: str,
    user_content: str,
    temperature: float = 0.7,
    enable_thinking: bool = True,
    thinking_budget: int = 10000,
) -> Iterator[bytes]:
    """
    Send a message to chat.qwen.ai and yield OpenAI-compatible SSE lines.
    """
    fid = str(uuid.uuid4())
    child_id = str(uuid.uuid4())
    ts = int(time.time())

    feature_config = {
        "thinking_enabled": enable_thinking,
        "output_schema": "phase",
        "research_mode": "normal",
        "auto_thinking": enable_thinking,
        "thinking_format": "summary",
        "auto_search": False,
    }
    if thinking_budget:
        feature_config["thinking_budget"] = thinking_budget

    payload = {
        "stream": True,
        "version": "2.1",
        "incremental_output": True,
        "chat_id": chat_id,
        "chat_mode": "normal",
        "model": model_id,
        "parent_id": None,
        "messages": [
            {
                "fid": fid,
                "parentId": None,
                "childrenIds": [child_id],
                "role": "user",
                "content": user_content,
                "user_action": "chat",
                "files": [],
                "timestamp": ts,
                "models": [model_id],
                "chat_type": "t2t",
                "feature_config": feature_config,
                "extra": {"meta": {"subChatType": "t2t"}},
                "sub_chat_type": "t2t",
                "parent_id": None,
            }
        ],
        "timestamp": ts + 1,
    }

    stream_headers = {
        **headers,
        "X-Request-Id": str(uuid.uuid4()),
        "Referer": f"https://chat.qwen.ai/c/guest",
        "x-accel-buffering": "no",
    }

    response_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    with client.stream(
        "POST",
        f"{QWEN_AI_BASE}/api/v2/chat/completions?chat_id={chat_id}",
        headers=stream_headers,
        json=payload,
    ) as resp:
        resp.raise_for_status()

        for raw_line in resp.iter_lines():
            if not raw_line.startswith("data:"):
                continue
            data_str = raw_line[5:].strip()
            if data_str == "[DONE]":
                continue

            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            # Handle response.created event
            if event.get("response.created", {}).get("response_id"):
                response_id = event["response.created"]["response_id"]
                continue

            # Content delta
            choices = event.get("choices", [])
            if not choices:
                continue

            delta = choices[0].get("delta", {})
            phase = delta.get("phase")
            status = delta.get("status")
            content = delta.get("content", "")

            # Handle finished
            if status == "finished" and (phase == "answer" or phase is None):
                stop_chunk = {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(stop_chunk)}\n\n".encode()
                yield b"data: [DONE]\n\n"
                break

            if not content:
                continue

            # Map phase to OpenAI format
            if phase == "think":
                oai_delta = {"reasoning_content": content}
            elif phase == "thinking_summary":
                extra = delta.get("extra", {})
                summary_thought = extra.get("summary_thought", {})
                if summary_thought.get("content"):
                    summary = "\n".join(summary_thought["content"])
                    oai_delta = {"reasoning_content": summary}
                else:
                    continue
            elif phase == "answer" or phase is None:
                oai_delta = {"content": content}
            else:
                continue

            chunk = {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": oai_delta, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n".encode()

    # Cleanup
    _delete_chat(client, headers, chat_id)


class QwenWebTransport(httpx.HTTPTransport):
    """
    Sync httpx transport intercepting OpenAI-format chat/completions requests
    and translating them to chat.qwen.ai API.
    """

    def __init__(self, jwt_token: str):
        super().__init__()
        self._jwt = jwt_token
        self._headers = {
            **DEFAULT_HEADERS,
            "Authorization": f"Bearer {jwt_token}",
            "Version": "0.2.40",
        }
        # Use a session-like client that persists cookies across requests.
        # First visit homepage to obtain WAF cookies (acw_tc, x-ap).
        self._qwen_client = httpx.Client(timeout=httpx.Timeout(300.0))
        self._init_cookies()

    def _init_cookies(self):
        """Visit homepage to obtain WAF session cookies."""
        try:
            self._qwen_client.get(
                f"{QWEN_AI_BASE}/",
                headers={
                    "User-Agent": DEFAULT_HEADERS["user-agent"],
                    "Accept": "text/html",
                },
            )
        except Exception:
            pass  # best-effort; may still work without

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = str(request.url.path)
        _log.info("QwenWebTransport.handle_request: %s %s", request.method, path)

        # Intercept chat completions
        if "/chat/completions" in path and request.method == "POST":
            return self._handle_chat_completion(request)

        # Intercept models list
        if path.endswith("/models"):
            return self._handle_models()

        # Pass through
        return super().handle_request(request)

    def _handle_chat_completion(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        messages = body.get("messages", [])
        model = _map_model(body.get("model", "qwen-max-latest"))
        temperature = body.get("temperature", 0.7)
        stream = body.get("stream", True)
        _log.info("_handle_chat_completion: model=%s stream=%s messages=%d", model, stream, len(messages))

        enable_thinking = True
        thinking_budget = 10000

        user_content = _flatten_messages(messages)
        chat_id = _create_chat(self._qwen_client, self._headers, model)

        if stream:
            gen = _stream_completion(
                self._qwen_client, self._headers, chat_id, model,
                user_content, temperature, enable_thinking, thinking_budget,
            )
            return httpx.Response(
                status_code=200,
                headers={
                    "content-type": "text/event-stream",
                    "transfer-encoding": "chunked",
                },
                stream=_SSEByteStream(gen),
            )
        else:
            full_content = ""
            for chunk_bytes in _stream_completion(
                self._qwen_client, self._headers, chat_id, model,
                user_content, temperature, enable_thinking, thinking_budget,
            ):
                line = chunk_bytes.decode().strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    try:
                        c = json.loads(line[6:])
                        delta = c["choices"][0].get("delta", {})
                        full_content += delta.get("content", "")
                    except (json.JSONDecodeError, KeyError, IndexError):
                        pass

            resp_body = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": full_content},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
            return httpx.Response(
                status_code=200,
                headers={"content-type": "application/json"},
                content=json.dumps(resp_body).encode(),
            )

    def _handle_models(self) -> httpx.Response:
        models = [
            {"id": m, "object": "model", "owned_by": "qwen"}
            for m in MODEL_MAP.values()
        ]
        return httpx.Response(
            status_code=200,
            headers={"content-type": "application/json"},
            content=json.dumps({"data": models, "object": "list"}).encode(),
        )

    def close(self):
        self._qwen_client.close()
        super().close()
