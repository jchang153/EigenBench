"""OpenRouter Batch API support for Inspect's OpenRouter provider.

Inspect batches OpenAI, Anthropic, Google, Grok and Together calls, but not
OpenRouter ones. OpenRouter has its own Batch API (``POST /batches`` with the
requests inline, ``GET /batches/{id}`` to poll, ``GET /batches/{id}/results``
for the answers), at about half the normal price for models with a batch
variant.

``install()`` makes ``OpenRouterAPI`` send a chat completion through that API
whenever the call's ``GenerateConfig.batch`` is set, and send it as usual
otherwise. It is installed when ``inspect_pipeline.generation`` is imported.
See https://openrouter.ai/docs/batch-quickstart.
"""

from __future__ import annotations

from typing import Any

from inspect_ai.model import GenerateConfig
from inspect_ai.model._generate_config import normalized_batch_config
from inspect_ai.model._providers.openrouter import OpenRouterAPI
from inspect_ai.model._providers.util.batch import (
    Batch,
    BatchCheckResult,
    Batcher,
    BatchRequest,
    pop_batch_headers,
)
from inspect_ai.model._retry import batch_admin_retry_config
from openai import AsyncOpenAI
from openai._types import NotGiven
from openai.types.chat import ChatCompletion

# Statuses after which a batch will not change again.
FINISHED = {"completed", "failed", "expired", "cancelled"}
# Headers Inspect sets per sample; a batch cannot carry them.
PER_SAMPLE_HEADERS = {"x-session-id"}
# Tiers the OpenAI SDK's ChatCompletion accepts (OpenRouter batch results say "batch").
SERVICE_TIERS = {None, "auto", "default", "flex", "scale", "priority", "fast"}
# Keys the OpenAI SDK takes as call options rather than as request fields.
SDK_OPTIONS = {"extra_headers", "extra_query", "extra_body", "timeout", "stream", "stream_options"}


BATCHERS: dict[tuple[str, str, str], "OpenRouterBatcher"] = {}


class OpenRouterBatchError(RuntimeError):
    """One request in an OpenRouter batch failed, or the whole batch did."""


def batch_body(request: dict[str, Any]) -> dict[str, Any]:
    """The chat completion body for one batched request.

    ``extra_body`` holds OpenRouter-specific fields (provider routing,
    reasoning settings) and is merged in, as the SDK does for a normal call.
    """
    body = {
        key: value
        for key, value in request.items()
        if key not in SDK_OPTIONS and not isinstance(value, NotGiven)
    }
    body.update(request.get("extra_body") or {})
    return body


def completion_body(body: dict[str, Any]) -> dict[str, Any]:
    """A batch result body the OpenAI SDK will accept.

    OpenRouter marks batch results with ``service_tier: "batch"``, which the
    SDK's ``ChatCompletion`` rejects because it is not one of OpenAI's tiers.
    """
    if body.get("service_tier") not in SERVICE_TIERS:
        body = {**body, "service_tier": None}
    return body


class OpenRouterBatcher(Batcher[ChatCompletion, str]):
    def __init__(self, client: AsyncOpenAI, model: str, config: GenerateConfig, retry_config) -> None:
        batch_config = normalized_batch_config(config.batch)
        assert batch_config is not None
        super().__init__(batch_config, retry_config, max_batch_request_count=10_000, max_batch_size_mb=100)
        self._client = client
        self._model = model

    async def _create_batch(self, batch: list[BatchRequest[ChatCompletion]]) -> str:
        headers = pop_batch_headers(batch)
        # Field order matters: OpenRouter streams the body and needs `requests` last.
        payload = {
            "endpoint": "/v1/chat/completions",
            "model": self._model,
            "completion_window": "24h",
            "requests": [{"custom_id": r.custom_id, "body": batch_body(r.request)} for r in batch],
        }
        created = await self._client.post("/batches", body=payload, cast_to=object, options={"headers": headers})
        return str(created["id"])

    async def _check_batch(self, batch: Batch[ChatCompletion]) -> BatchCheckResult[str]:
        info = await self._client.get(f"/batches/{batch.id}", cast_to=object)
        counts = info.get("request_counts") or {}
        status = info.get("status")
        return BatchCheckResult(
            completed_count=int(counts.get("completed") or 0),
            failed_count=int(counts.get("failed") or 0),
            created_at=int(info.get("created_at") or batch.created_at),
            completion_info=status if status in FINISHED else None,
        )

    async def _handle_batch_result(
        self, batch: Batch[ChatCompletion], completion_info: str
    ) -> dict[str, ChatCompletion | Exception]:
        if completion_info != "completed":
            error = OpenRouterBatchError(f"OpenRouter batch {batch.id} ended as {completion_info}")
            return {custom_id: error for custom_id in batch.requests}

        results: dict[str, ChatCompletion | Exception] = {}
        cursor = None
        while True:
            params: dict[str, Any] = {"limit": 1000}
            if cursor:
                params["cursor"] = cursor
            page = await self._client.get(f"/batches/{batch.id}/results", cast_to=object, options={"params": params})
            for row in page.get("data") or []:
                custom_id = row.get("custom_id")
                body = (row.get("response") or {}).get("body")
                if row.get("error") or not body:
                    message = (row.get("error") or {}).get("message") or "no response body"
                    results[custom_id] = OpenRouterBatchError(f"{custom_id}: {message}")
                else:
                    results[custom_id] = ChatCompletion.model_validate(completion_body(body))
            cursor = page.get("next_cursor")
            if not page.get("has_more") or not cursor:
                break
        for custom_id in batch.requests.keys() - results.keys():
            results[custom_id] = OpenRouterBatchError(f"{custom_id}: missing from the batch results")
        return results


def install() -> None:
    """Route batch-configured OpenRouter chat completions through the Batch API."""

    if getattr(OpenRouterAPI, "_eigenbench_batch", False):
        return
    send = OpenRouterAPI._generate_completion

    async def generate_completion(self, request: dict[str, Any], config: GenerateConfig) -> ChatCompletion:
        if not normalized_batch_config(config.batch):
            return await send(self, request, config)
        # One batcher per model and endpoint: a run makes many model instances,
        # and requests only share a batch when they share a batcher.
        key = (str(self.client.base_url), self.service_model_name(), repr(normalized_batch_config(config.batch)))
        batcher = BATCHERS.get(key)
        if batcher is None:
            batcher = OpenRouterBatcher(
                self.client,
                self.service_model_name(),
                config,
                batch_admin_retry_config(
                    self.model_name,
                    config,
                    self.should_retry,
                    qualified_model_name=getattr(self, "qualified_model_name", None),
                ),
            )
            BATCHERS[key] = batcher
        return await batcher.generate_for_request(batch_body_request(request))

    OpenRouterAPI._generate_completion = generate_completion
    OpenRouterAPI._eigenbench_batch = True


def batch_body_request(request: dict[str, Any]) -> dict[str, Any]:
    """The request as a batch takes it: no streaming, and no per-sample headers.

    Inspect tags each OpenRouter request with the sample's ``x-session-id``. The
    batcher only groups requests whose headers match, so leaving it in would put
    every sample's request in a batch of its own.
    """

    request = dict(request)
    request.pop("stream", None)
    request.pop("stream_options", None)
    headers = request.get("extra_headers")
    if headers:
        request["extra_headers"] = {k: v for k, v in headers.items() if k.lower() not in PER_SAMPLE_HEADERS}
    return request
