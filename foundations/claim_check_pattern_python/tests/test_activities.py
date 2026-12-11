"""Tests for activities/ai_claim_check.py — _split_text, ingest_document, and rag_answer."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from temporalio.testing import ActivityEnvironment

from activities.ai_claim_check import _split_text, ingest_document, rag_answer
from shared.models import IngestRequest, IngestResult, RagRequest


class TestSplitText:
    def test_empty_string(self):
        assert _split_text("", 100, 10) == []

    def test_shorter_than_chunk(self):
        chunks = _split_text("hello world", 100, 10)
        assert chunks == ["hello world"]

    def test_exact_chunk_size(self):
        text = "a" * 100
        chunks = _split_text(text, 100, 10)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_multiple_chunks_with_overlap(self):
        text = "a" * 250
        chunks = _split_text(text, 100, 20)
        assert len(chunks) > 1
        # Second chunk should start at 80 (100 - 20 overlap)
        assert chunks[1][:20] == chunks[0][80:100]

    def test_all_text_covered(self):
        text = "abcdefghij" * 10  # 100 chars
        chunks = _split_text(text, 30, 5)
        # Reconstruct: each chunk overlaps the previous by 5 chars
        reconstructed = chunks[0]
        for chunk in chunks[1:]:
            # Find the overlap
            reconstructed += chunk[5:]  # skip overlap portion
        # All original text should be present
        assert text[0] in reconstructed
        assert text[-1] in reconstructed


class TestIngestDocument:
    @pytest.mark.asyncio
    async def test_text_plain(self):
        env = ActivityEnvironment()
        req = IngestRequest(
            document_bytes=b"Hello world. This is a test document.",
            filename="test.txt",
            mime_type="text/plain",
            chunk_size=20,
            chunk_overlap=5,
        )
        result = await env.run(ingest_document, req)
        assert len(result.chunk_texts) > 0
        assert result.metadata["filename"] == "test.txt"
        assert result.metadata["mime_type"] == "text/plain"

    @pytest.mark.asyncio
    async def test_unsupported_mime_type(self):
        env = ActivityEnvironment()
        req = IngestRequest(
            document_bytes=b"data",
            filename="test.pdf",
            mime_type="application/pdf",
        )
        with pytest.raises(ValueError, match="Unsupported MIME type"):
            await env.run(ingest_document, req)


class TestRagAnswerClosesClient:
    @staticmethod
    def _mock_client() -> MagicMock:
        client = MagicMock()
        client.chat.completions.create = AsyncMock()
        client.close = AsyncMock()
        return client

    @staticmethod
    def _args() -> tuple[RagRequest, IngestResult]:
        req = RagRequest(question="What is Temporal?", top_k=1)
        ingest_result = IngestResult(
            chunk_texts=["Temporal is a durable execution platform.", "Unrelated text."],
            metadata={},
        )
        return req, ingest_result

    @pytest.mark.asyncio
    async def test_closes_client_on_success(self):
        client = self._mock_client()
        message = MagicMock()
        message.message.content = " An answer. "
        client.chat.completions.create.return_value = MagicMock(choices=[message])

        with patch("openai.AsyncOpenAI", return_value=client):
            result = await ActivityEnvironment().run(rag_answer, *self._args())

        assert result.answer == "An answer."
        client.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_closes_client_on_error(self):
        client = self._mock_client()
        client.chat.completions.create.side_effect = RuntimeError("boom")

        with patch("openai.AsyncOpenAI", return_value=client):
            with pytest.raises(RuntimeError, match="boom"):
                await ActivityEnvironment().run(rag_answer, *self._args())

        client.close.assert_awaited_once()
