"""Unit tests for api/ollama_patch.py — model checking and document processing."""

import os
import sys
from copy import deepcopy
from unittest.mock import patch, MagicMock, Mock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from api.ollama_patch import (
    check_ollama_model_exists,
    OllamaModelNotFoundError,
    OllamaDocumentProcessor,
)


# ---------------------------------------------------------------------------
# check_ollama_model_exists
# ---------------------------------------------------------------------------
class TestCheckOllamaModelExists:
    def test_model_found(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "models": [
                {"name": "llama3:latest"},
                {"name": "nomic-embed-text:latest"},
            ]
        }
        with patch("api.ollama_patch.requests.get", return_value=mock_resp):
            assert check_ollama_model_exists("llama3") is True

    def test_model_not_found(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "models": [{"name": "llama3:latest"}]
        }
        with patch("api.ollama_patch.requests.get", return_value=mock_resp):
            assert check_ollama_model_exists("nomic-embed-text") is False

    def test_model_with_tag(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "models": [{"name": "llama3:8b"}]
        }
        with patch("api.ollama_patch.requests.get", return_value=mock_resp):
            assert check_ollama_model_exists("llama3:8b") is True

    def test_non_200_status(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        with patch("api.ollama_patch.requests.get", return_value=mock_resp):
            assert check_ollama_model_exists("llama3") is False

    def test_connection_error(self):
        import requests as req
        with patch("api.ollama_patch.requests.get", side_effect=req.exceptions.ConnectionError):
            assert check_ollama_model_exists("llama3") is False

    def test_timeout_error(self):
        import requests as req
        with patch("api.ollama_patch.requests.get", side_effect=req.exceptions.Timeout):
            assert check_ollama_model_exists("llama3") is False

    def test_custom_host(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"models": [{"name": "llama3:latest"}]}
        with patch("api.ollama_patch.requests.get", return_value=mock_resp) as mock_get:
            check_ollama_model_exists("llama3", ollama_host="http://myhost:11434")
            call_url = mock_get.call_args[0][0]
            assert "myhost:11434" in call_url

    def test_host_with_api_suffix_stripped(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"models": [{"name": "llama3:latest"}]}
        with patch("api.ollama_patch.requests.get", return_value=mock_resp) as mock_get:
            check_ollama_model_exists("llama3", ollama_host="http://localhost:11434/api")
            call_url = mock_get.call_args[0][0]
            assert call_url == "http://localhost:11434/api/tags"

    def test_empty_models_list(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"models": []}
        with patch("api.ollama_patch.requests.get", return_value=mock_resp):
            assert check_ollama_model_exists("llama3") is False

    def test_generic_exception(self):
        with patch("api.ollama_patch.requests.get", side_effect=Exception("boom")):
            assert check_ollama_model_exists("llama3") is False


# ---------------------------------------------------------------------------
# OllamaModelNotFoundError
# ---------------------------------------------------------------------------
class TestOllamaModelNotFoundError:
    def test_is_exception(self):
        err = OllamaModelNotFoundError("model not found")
        assert isinstance(err, Exception)
        assert str(err) == "model not found"


# ---------------------------------------------------------------------------
# OllamaDocumentProcessor
# ---------------------------------------------------------------------------
class TestOllamaDocumentProcessor:
    def _make_doc(self, text, file_path="test.py"):
        doc = MagicMock()
        doc.text = text
        doc.meta_data = {"file_path": file_path}
        doc.vector = None
        return doc

    def test_processes_single_document(self):
        mock_embedder = MagicMock()
        embedding = [0.1, 0.2, 0.3]
        mock_result = MagicMock()
        mock_result.data = [MagicMock(embedding=embedding)]
        mock_embedder.return_value = mock_result

        processor = OllamaDocumentProcessor(embedder=mock_embedder)
        docs = [self._make_doc("hello world")]
        result = processor(docs)

        assert len(result) == 1

    def test_processes_multiple_documents(self):
        mock_embedder = MagicMock()
        embedding = [0.1, 0.2, 0.3]
        mock_result = MagicMock()
        mock_result.data = [MagicMock(embedding=embedding)]
        mock_embedder.return_value = mock_result

        processor = OllamaDocumentProcessor(embedder=mock_embedder)
        docs = [self._make_doc(f"doc {i}") for i in range(3)]
        result = processor(docs)

        assert len(result) == 3

    def test_skips_document_with_empty_embedding(self):
        mock_embedder = MagicMock()
        mock_result = MagicMock()
        mock_result.data = []
        mock_embedder.return_value = mock_result

        processor = OllamaDocumentProcessor(embedder=mock_embedder)
        docs = [self._make_doc("hello")]
        result = processor(docs)

        assert len(result) == 0

    def test_skips_document_on_exception(self):
        mock_embedder = MagicMock()
        mock_embedder.side_effect = Exception("embedding error")

        processor = OllamaDocumentProcessor(embedder=mock_embedder)
        docs = [self._make_doc("hello")]
        result = processor(docs)

        assert len(result) == 0

    def test_skips_inconsistent_embedding_size(self):
        mock_embedder = MagicMock()

        # First doc returns 3-dim, second returns 5-dim
        result1 = MagicMock()
        result1.data = [MagicMock(embedding=[0.1, 0.2, 0.3])]
        result2 = MagicMock()
        result2.data = [MagicMock(embedding=[0.1, 0.2, 0.3, 0.4, 0.5])]
        mock_embedder.side_effect = [result1, result2]

        processor = OllamaDocumentProcessor(embedder=mock_embedder)
        docs = [self._make_doc("doc1"), self._make_doc("doc2")]
        result = processor(docs)

        # Only the first document should be kept (consistent size)
        assert len(result) == 1
