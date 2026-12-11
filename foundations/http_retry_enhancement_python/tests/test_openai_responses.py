import asyncio
from datetime import timedelta
from unittest.mock import AsyncMock, Mock, patch

import pytest
from openai import APIStatusError
from temporalio.exceptions import ApplicationError

from activities.openai_responses import OpenAIResponsesRequest, create


@pytest.mark.parametrize("rate_limited", [False, True], ids=["success", "rate-limit"])
def test_create_closes_client(rate_limited):
    request = OpenAIResponsesRequest(
        model="test-model", instructions="Help", input="Hi"
    )
    result = Mock()
    with patch("activities.openai_responses.AsyncOpenAI") as openai_client:
        client = openai_client.return_value
        client.close = AsyncMock()
        client.responses.create = AsyncMock(return_value=result)

        if rate_limited:
            response = Mock(status_code=429, headers={"retry-after": "20"})
            error = APIStatusError("Rate limited", response=response, body=None)
            client.responses.create.side_effect = error

            with pytest.raises(ApplicationError) as exc_info:
                asyncio.run(create(request))
            assert exc_info.value.__cause__ is error
            assert exc_info.value.non_retryable is False
            assert exc_info.value.next_retry_delay == timedelta(seconds=20)
        else:
            assert asyncio.run(create(request)) is result

        openai_client.assert_called_once_with(max_retries=0)
        client.close.assert_awaited_once()
