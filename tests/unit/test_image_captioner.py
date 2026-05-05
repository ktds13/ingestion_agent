"""
Unit tests for image_captioner.

All Azure OpenAI calls are mocked — no real API or model is needed.
Tests cover: successful caption, empty response fallback, exception fallback,
concurrent captioning, and the sync wrapper.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ingestion_agent.chunking.image_captioner import caption_images, caption_images_async


# ── Fixtures ───────────────────────────────────────────────────────────────────


def _image(page: int = 1, index: int = 0, ext: str = "png") -> dict:
    return {
        "page": page,
        "index": index,
        "bytes": b"\x89PNG\r\n" + bytes(range(100)),  # fake PNG bytes > 100
        "ext": ext,
        "bbox": [0.0, 0.0, 100.0, 100.0],
    }


def _mock_openai_response(content: str) -> MagicMock:
    """Build a minimal mock that mimics AsyncAzureOpenAI chat completion response."""
    message = MagicMock()
    message.content = content
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]
    return response


# ── caption_images_async tests ─────────────────────────────────────────────────


class TestCaptionImagesAsync:
    @pytest.mark.asyncio
    async def test_returns_caption_for_single_image(self):
        expected = "A flowchart showing the CI/CD pipeline."
        mock_create = AsyncMock(return_value=_mock_openai_response(expected))

        with patch("ingestion_agent.chunking.image_captioner.AsyncAzureOpenAI") as mock_cls:
            instance = MagicMock()
            instance.chat.completions.create = mock_create
            instance.close = AsyncMock()
            mock_cls.return_value = instance

            captions = await caption_images_async([_image()])

        assert captions == [expected]

    @pytest.mark.asyncio
    async def test_returns_multiple_captions_in_order(self):
        texts = ["First image caption.", "Second image caption.", "Third image caption."]
        call_count = 0

        async def _fake_create(**kwargs):
            nonlocal call_count
            result = _mock_openai_response(texts[call_count])
            call_count += 1
            return result

        with patch("ingestion_agent.chunking.image_captioner.AsyncAzureOpenAI") as mock_cls:
            instance = MagicMock()
            instance.chat.completions.create = _fake_create
            instance.close = AsyncMock()
            mock_cls.return_value = instance

            images = [_image(page=i + 1) for i in range(3)]
            captions = await caption_images_async(images)

        assert len(captions) == 3
        assert captions == texts

    @pytest.mark.asyncio
    async def test_fallback_on_empty_content(self):
        """Empty string from API → fallback placeholder, not an exception."""
        mock_create = AsyncMock(return_value=_mock_openai_response(""))

        with patch("ingestion_agent.chunking.image_captioner.AsyncAzureOpenAI") as mock_cls:
            instance = MagicMock()
            instance.chat.completions.create = mock_create
            instance.close = AsyncMock()
            mock_cls.return_value = instance

            captions = await caption_images_async([_image(page=2, index=1)])

        assert len(captions) == 1
        assert "page 2" in captions[0].lower() or "unavailable" in captions[0].lower()

    @pytest.mark.asyncio
    async def test_fallback_on_api_exception(self):
        """API exception → fallback placeholder, no re-raise."""
        mock_create = AsyncMock(side_effect=RuntimeError("connection refused"))

        with patch("ingestion_agent.chunking.image_captioner.AsyncAzureOpenAI") as mock_cls:
            instance = MagicMock()
            instance.chat.completions.create = mock_create
            instance.close = AsyncMock()
            mock_cls.return_value = instance

            captions = await caption_images_async([_image(page=3, index=0)])

        assert len(captions) == 1
        assert "unavailable" in captions[0].lower() or "page 3" in captions[0].lower()

    @pytest.mark.asyncio
    async def test_skips_empty_bytes(self):
        """Image dict with empty bytes → fallback without calling API."""
        img = {"page": 1, "index": 0, "bytes": b"", "ext": "png", "bbox": []}
        mock_create = AsyncMock()

        with patch("ingestion_agent.chunking.image_captioner.AsyncAzureOpenAI") as mock_cls:
            instance = MagicMock()
            instance.chat.completions.create = mock_create
            instance.close = AsyncMock()
            mock_cls.return_value = instance

            captions = await caption_images_async([img])

        mock_create.assert_not_called()
        assert "unavailable" in captions[0].lower() or "page 1" in captions[0].lower()

    @pytest.mark.asyncio
    async def test_empty_input_returns_empty_list(self):
        captions = await caption_images_async([])
        assert captions == []

    @pytest.mark.asyncio
    async def test_mixed_success_and_failure(self):
        """One image succeeds, one fails — both return a string, no exception."""
        success_text = "A successful caption."
        call_count = 0

        async def _fake_create(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _mock_openai_response(success_text)
            raise ValueError("rate limit")

        with patch("ingestion_agent.chunking.image_captioner.AsyncAzureOpenAI") as mock_cls:
            instance = MagicMock()
            instance.chat.completions.create = _fake_create
            instance.close = AsyncMock()
            mock_cls.return_value = instance

            captions = await caption_images_async([_image(page=1), _image(page=2)])

        assert len(captions) == 2
        assert captions[0] == success_text
        assert isinstance(captions[1], str) and len(captions[1]) > 0


# ── caption_images (sync wrapper) tests ───────────────────────────────────────


class TestCaptionImagesSync:
    def test_sync_wrapper_returns_captions(self):
        expected = "A synchronous caption result."
        mock_create = AsyncMock(return_value=_mock_openai_response(expected))

        with patch("ingestion_agent.chunking.image_captioner.AsyncAzureOpenAI") as mock_cls:
            instance = MagicMock()
            instance.chat.completions.create = mock_create
            instance.close = AsyncMock()
            mock_cls.return_value = instance

            result = caption_images([_image()])

        assert result == [expected]

    def test_sync_wrapper_empty_input(self):
        result = caption_images([])
        assert result == []
