"""Tests for activities/invoke_model.py — the OpenAI client is always closed."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from activities.invoke_model import InvokeModelRequest, invoke_model


def _request() -> InvokeModelRequest:
    return InvokeModelRequest(model="gpt-test", instructions="Be helpful.", input="Hi")


def _mock_client() -> MagicMock:
    client = MagicMock()
    client.responses.parse = AsyncMock()
    client.close = AsyncMock()
    return client


def test_invoke_model_closes_client_on_success():
    client = _mock_client()
    client.responses.parse.return_value = MagicMock(output_text="Hello")

    with patch("activities.invoke_model.AsyncOpenAI", return_value=client):
        result = asyncio.run(invoke_model(_request()))

    assert result.response_model == "Hello"
    client.close.assert_awaited_once()


def test_invoke_model_closes_client_on_error():
    client = _mock_client()
    client.responses.parse.side_effect = RuntimeError("boom")

    with patch("activities.invoke_model.AsyncOpenAI", return_value=client):
        with pytest.raises(RuntimeError, match="boom"):
            asyncio.run(invoke_model(_request()))

    client.close.assert_awaited_once()
