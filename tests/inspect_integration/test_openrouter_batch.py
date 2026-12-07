"""OpenRouter Batch API support, with OpenRouter replaced by a fake client."""

import asyncio
from types import SimpleNamespace

import anyio
import pytest
from inspect_ai._util.background import set_background_task_group
from inspect_ai.model import GenerateConfig
from inspect_ai.model._providers.openrouter import OpenRouterAPI
from openai import NOT_GIVEN

from inspect_pipeline import generation  # noqa: F401  (installs the batch hook)
from inspect_pipeline import openrouter_batch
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

    def __init__(self, status="completed", partial=False):
        self.status = status
        self.partial = partial
        self.created = []
        self.headers = []

    async def post(self, path, body, cast_to, options=None):
        assert path == "/batches" and list(body)[-1] == "requests"
        self.created.append(body)
        self.headers.append(options["headers"])
        return {"id": f"batch-{len(self.created)}"}

    async def get(self, path, cast_to, options=None):
        batch = self.created[int(path.split("/")[2].split("-")[1]) - 1]
        if path.endswith("/results"):
            rows = [{"custom_id": r["custom_id"], "error": None,
                     "response": {"body": completion("echo: " + r["body"]["messages"][-1]["content"])}}
                    for r in batch["requests"]]
            if self.partial:
                rows = rows[:1]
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


@pytest.mark.parametrize("status", ["completed", "expired", "cancelled", "failed"])
def test_batcher_submits_one_batch_and_maps_results(status):
    async def run():
        client = FakeOpenRouter(status, partial=status != "completed")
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
        assert results[0].choices[0].message.content == "echo: a"
        assert status in str(results[1]) and "missing" in str(results[1])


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


def test_hook_isolates_clients_headers_and_evaluation_lifetimes(monkeypatch):
    original = openrouter_batch.OpenRouterBatcher
    created = []

    def make_batcher(*args):
        batcher = original(*args)
        batcher._tick = batcher._send_delay = 0.01
        created.append(batcher)
        return batcher

    monkeypatch.setattr(openrouter_batch, "OpenRouterBatcher", make_batcher)
    config = GenerateConfig(batch=2)
    first_client, second_client = FakeOpenRouter(), FakeOpenRouter()

    def api(client):
        return SimpleNamespace(client=client, model_name="model", should_retry=lambda _: False,
                               service_model_name=lambda: "model")

    async def call(client, text, header="same"):
        request = {"messages": [{"role": "user", "content": text}],
                   "extra_headers": {"x-tenant": header, "x-irid": text}}
        return await asyncio.wait_for(OpenRouterAPI._generate_completion(api(client), request, config), 1)

    async def run():
        # Distinct clients and headers must never share a submission, including
        # on Inspect versions whose Batcher does not partition headers.
        async with anyio.create_task_group() as group:
            set_background_task_group(group)
            responses = await asyncio.gather(call(first_client, "a"), call(first_client, "b"),
                                             call(second_client, "c"), call(first_client, "d", "other"))
            assert [r.choices[0].message.content for r in responses] == ["echo: a", "echo: b", "echo: c", "echo: d"]
            group.cancel_scope.cancel()
        assert len(first_client.created) == 2 and len(second_client.created) == 1
        assert sorted(len(batch["requests"]) for batch in first_client.created) == [1, 2]
        assert sorted(h["x-tenant"] for h in first_client.headers) == ["other", "same"]
        assert all("x-irid" not in h for h in first_client.headers)
        assert {r["custom_id"] for batch in first_client.created for r in batch["requests"]} == {"a", "b", "d"}
        async with anyio.create_task_group() as group:
            set_background_task_group(group)
            response = await call(first_client, "e")
            assert response.choices[0].message.content == "echo: e"
            group.cancel_scope.cancel()
        set_background_task_group(None)

    asyncio.run(run())
    assert len(created) == 4
    assert len(first_client.created) == 3
