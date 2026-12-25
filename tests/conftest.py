"""Shared pytest fixtures for deterministic, offline deep research tests."""

from __future__ import annotations

from typing import Any

import pytest


class FakeStructuredModel:
    """Minimal mock for ``model.with_structured_output(schema)``."""

    def __init__(self, result: Any = None, exc: Exception | None = None) -> None:
        self._result = result
        self._exc = exc
        self.calls: list[Any] = []

    def invoke(self, messages: Any) -> Any:
        self.calls.append(messages)
        if self._exc is not None:
            raise self._exc
        return self._result


class FakeChatModel:
    """Minimal mock chat model supporting invoke, ainvoke, bind_tools, and structured output."""

    def __init__(
        self,
        *,
        responses: list[Any] | None = None,
        structured_result: Any = None,
        structured_exc: Exception | None = None,
        invoke_exc: Exception | None = None,
    ) -> None:
        self._responses = list(responses or [])
        self._structured_result = structured_result
        self._structured_exc = structured_exc
        self._invoke_exc = invoke_exc
        self.calls: list[Any] = []

    def _next_response(self, messages: Any) -> Any:
        self.calls.append(messages)
        if self._invoke_exc is not None:
            raise self._invoke_exc
        if not self._responses:
            raise AssertionError("FakeChatModel received more calls than configured responses.")
        return self._responses.pop(0)

    def invoke(self, messages: Any) -> Any:
        return self._next_response(messages)

    async def ainvoke(self, messages: Any) -> Any:
        return self._next_response(messages)

    def bind_tools(self, tools: Any) -> FakeChatModel:
        return self

    def with_structured_output(self, schema: Any) -> FakeStructuredModel:
        return FakeStructuredModel(result=self._structured_result, exc=self._structured_exc)


@pytest.fixture(autouse=True)
def _reset_lazy_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate module-level model/client caches between tests."""
    from deep_research_from_scratch import (
        multi_agent_supervisor,
        research_agent,
        research_agent_full,
        research_agent_scope,
        utils,
    )

    monkeypatch.setattr(utils, "summarization_model", None)
    monkeypatch.setattr(utils, "tavily_client", None)
    monkeypatch.setattr(research_agent_scope, "model", None)
    monkeypatch.setattr(research_agent, "model", None)
    monkeypatch.setattr(research_agent, "model_with_tools", None)
    monkeypatch.setattr(research_agent, "compress_model", None)
    monkeypatch.setattr(multi_agent_supervisor, "supervisor_model", None)
    monkeypatch.setattr(multi_agent_supervisor, "supervisor_model_with_tools", None)
    monkeypatch.setattr(research_agent_full, "writer_model", None)
