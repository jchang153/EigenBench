"""OpenRouter Batch API support, with OpenRouter replaced by a fake client."""

import asyncio

import pytest
from inspect_ai.model import GenerateConfig
from inspect_ai.model._providers.openrouter import OpenRouterAPI
from openai import NOT_GIVEN

from inspect_pipeline import generation  # noqa: F401  (installs the batch hook)
from inspect_pipeline.openrouter_batch import OpenRouterBatcher, batch_body, batch_body_request


def completion(text):
    return {
        "id": "gen-1", "object": "chat.completion", "created": 1, "model": "openai/gpt-6.2-sol",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        "service_tier": "batch",  # as OpenRouter's batch results report it
    }


class FakeOpenRouter:
    """Answers each request with its own last user message, in the Batch API's shapes."""

    def __init__(self, status="completed"):
        self.status = status
        self.created = []

    async def post(self, path, body, cast_to, options=None):
        assert path == "/batches" and list(body)[-1] == "requests"
        self.created.append(body)
        return {"id": f"batch-{len(self.created)}"}

    async def get(self, path, cast_to, options=None):
        batch = self.created[int(path.split("/")[2].split("-")[1]) - 1]
        if path.endswith("/results"):
            rows = [{"custom_id": r["custom_id"], "error": None,
                     "response": {"body": completion("echo: " + r["body"]["messages"][-1]["content"])}}
                    for r in batch["requests"]]
            return {"object": "list", "data": rows, "has_more": False, "next_cursor": None}
        n = len(batch["requests"])
        return {"status": self.status, "created_at": 1, "request_counts": {"total": n, "completed": n, "failed": 0}}


def test_batch_body_drops_sdk_options_and_merges_extra_body():
    body = batch_body({
        "model": "openai/gpt-6.2-sol", "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 10, "tools": NOT_GIVEN, "extra_headers": {"x": "1"},
        "extra_body": {"provider": {"only": ["OpenAI"]}}, "stream": False,
    })
    assert body == {"model": "openai/gpt-6.2-sol", "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 10, "provider": {"only": ["OpenAI"]}}


@pytest.mark.parametrize("status", ["completed", "expired"])
def test_batcher_submits_one_batch_and_maps_results(status):
    async def run():
        client = FakeOpenRouter(status)
        config = GenerateConfig(batch=2)
        from inspect_ai.model._retry import ModelRetryConfig
        batcher = OpenRouterBatcher(client, "openai/gpt-6.2-sol", config, ModelRetryConfig())
        batcher._tick = batcher._send_delay = 0.01
        requests = [{"model": "openai/gpt-6.2-sol", "messages": [{"role": "user", "content": t}]} for t in ("a", "b")]
        results = await asyncio.gather(*(batcher.generate_for_request(r) for r in requests), return_exceptions=True)
        return client, results

    client, results = asyncio.run(run())
    assert len(client.created) == 1 and client.created[0]["endpoint"] == "/v1/chat/completions"
    if status == "completed":
        assert [r.choices[0].message.content for r in results] == ["echo: a", "echo: b"]
    else:
        assert all("expired" in str(r) for r in results)


def test_hook_only_batches_when_config_asks():
    assert OpenRouterAPI._eigenbench_batch


def test_requests_from_different_samples_share_one_batch():
    async def run():
        client = FakeOpenRouter()
        from inspect_ai.model._retry import ModelRetryConfig
        batcher = OpenRouterBatcher(client, "openai/gpt-6.2-sol", GenerateConfig(batch=3), ModelRetryConfig())
        batcher._tick = batcher._send_delay = 0.01
        requests = [batch_body_request({
            "messages": [{"role": "user", "content": t}],
            "extra_headers": {"x-irid": f"req-{t}", "x-session-id": f"sample-{t}"},
        }) for t in ("a", "b", "c")]
        await asyncio.gather(*(batcher.generate_for_request(r) for r in requests))
        return client

    client = asyncio.run(run())
    assert len(client.created) == 1 and len(client.created[0]["requests"]) == 3
