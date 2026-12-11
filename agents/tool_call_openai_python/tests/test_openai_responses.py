"""Tests for activities/openai_responses.py — the OpenAI client is always closed."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from activities.openai_responses import OpenAIResponsesRequest, create


def _request() -> OpenAIResponsesRequest:
    return OpenAIResponsesRequest(
        model="gpt-test", instructions="Be helpful.", input="Hi", tools=[]
    )


def _mock_client() -> MagicMock:
    client = MagicMock()
    client.responses.create = AsyncMock()
    client.close = AsyncMock()
    return client


class TestCreateClosesClient:
    @pytest.mark.asyncio
    async def test_closes_client_on_success(self):
        client = _mock_client()
        client.responses.create.return_value = "response"

        with patch("activities.openai_responses.AsyncOpenAI", return_value=client):
            result = await create(_request())

        assert result == "response"
        client.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_closes_client_on_error(self):
        client = _mock_client()
        client.responses.create.side_effect = RuntimeError("boom")

        with patch("activities.openai_responses.AsyncOpenAI", return_value=client):
            with pytest.raises(RuntimeError, match="boom"):
                await create(_request())

        client.close.assert_awaited_once()
