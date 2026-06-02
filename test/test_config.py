"""Unit tests for api/config.py — environment placeholder replacement, JSON loading, and model config."""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from api.config import replace_env_placeholders, load_json_config


class TestReplaceEnvPlaceholders:
    """Tests for the recursive env-var placeholder replacer."""

    def test_simple_string_replacement(self):
        with patch.dict(os.environ, {"MY_KEY": "secret123"}):
            assert replace_env_placeholders("${MY_KEY}") == "secret123"

    def test_missing_env_var_keeps_placeholder(self):
        env = {k: v for k, v in os.environ.items() if k != "NONEXISTENT_VAR_XYZ"}
        with patch.dict(os.environ, env, clear=True):
            result = replace_env_placeholders("${NONEXISTENT_VAR_XYZ}")
            assert result == "${NONEXISTENT_VAR_XYZ}"

    def test_multiple_placeholders_in_string(self):
        with patch.dict(os.environ, {"HOST": "localhost", "PORT": "8080"}):
            result = replace_env_placeholders("http://${HOST}:${PORT}/api")
            assert result == "http://localhost:8080/api"

    def test_dict_values_replaced_recursively(self):
        with patch.dict(os.environ, {"DB_HOST": "db.example.com"}):
            config = {"database": {"host": "${DB_HOST}", "port": 5432}}
            result = replace_env_placeholders(config)
            assert result["database"]["host"] == "db.example.com"
            assert result["database"]["port"] == 5432

    def test_list_values_replaced_recursively(self):
        with patch.dict(os.environ, {"ITEM": "value"}):
            result = replace_env_placeholders(["${ITEM}", "static"])
            assert result == ["value", "static"]

    def test_non_string_passthrough(self):
        assert replace_env_placeholders(42) == 42
        assert replace_env_placeholders(None) is None
        assert replace_env_placeholders(True) is True
        assert replace_env_placeholders(3.14) == 3.14

    def test_empty_string_unchanged(self):
        assert replace_env_placeholders("") == ""

    def test_string_without_placeholder_unchanged(self):
        assert replace_env_placeholders("no placeholders here") == "no placeholders here"

    def test_nested_dict_and_list(self):
        with patch.dict(os.environ, {"A": "1", "B": "2"}):
            config = {"list": ["${A}", {"nested": "${B}"}]}
            result = replace_env_placeholders(config)
            assert result == {"list": ["1", {"nested": "2"}]}


class TestLoadJsonConfig:
    """Tests for loading JSON config files."""

    def test_load_existing_config(self):
        # The config directory has known files; lang.json is a small one
        config = load_json_config("lang.json")
        assert isinstance(config, dict)
        # lang.json should have supported_languages
        assert "supported_languages" in config or config == {}

    def test_load_nonexistent_config_returns_empty(self):
        config = load_json_config("nonexistent_file_xyz.json")
        assert config == {}

    def test_load_config_with_custom_dir(self, tmp_path):
        test_config = {"key": "value", "number": 123}
        config_file = tmp_path / "test.json"
        config_file.write_text(json.dumps(test_config))

        with patch("api.config.CONFIG_DIR", str(tmp_path)):
            result = load_json_config("test.json")
            assert result["key"] == "value"
            assert result["number"] == 123

    def test_load_config_with_env_placeholders(self, tmp_path):
        test_config = {"api_key": "${TEST_API_KEY_XYZ}"}
        config_file = tmp_path / "test.json"
        config_file.write_text(json.dumps(test_config))

        with patch("api.config.CONFIG_DIR", str(tmp_path)):
            with patch.dict(os.environ, {"TEST_API_KEY_XYZ": "sk-test123"}):
                result = load_json_config("test.json")
                assert result["api_key"] == "sk-test123"

    def test_load_invalid_json_returns_empty(self, tmp_path):
        config_file = tmp_path / "bad.json"
        config_file.write_text("not valid json {{{")

        with patch("api.config.CONFIG_DIR", str(tmp_path)):
            result = load_json_config("bad.json")
            assert result == {}


class TestLoadLangConfig:
    """Tests for language configuration loading."""

    def test_default_lang_config_structure(self):
        from api.config import load_lang_config
        config = load_lang_config()
        assert "supported_languages" in config
        assert "default" in config
        assert "en" in config["supported_languages"]

    def test_lang_config_default_is_en(self):
        from api.config import load_lang_config
        config = load_lang_config()
        assert config["default"] == "en"


class TestEmbedderTypeDetection:
    """Tests for embedder type detection functions."""

    def test_get_embedder_type_returns_valid_string(self):
        from api.config import get_embedder_type
        result = get_embedder_type()
        assert result in ("openai", "google", "ollama", "bedrock")

    def test_is_ollama_embedder_returns_bool(self):
        from api.config import is_ollama_embedder
        assert isinstance(is_ollama_embedder(), bool)

    def test_is_google_embedder_returns_bool(self):
        from api.config import is_google_embedder
        assert isinstance(is_google_embedder(), bool)

    def test_is_bedrock_embedder_returns_bool(self):
        from api.config import is_bedrock_embedder
        assert isinstance(is_bedrock_embedder(), bool)

    def test_get_embedder_config_returns_dict(self):
        from api.config import get_embedder_config
        result = get_embedder_config()
        assert isinstance(result, dict)


class TestDefaultExclusions:
    """Verify the default exclusion lists are populated."""

    def test_default_excluded_dirs_not_empty(self):
        from api.config import DEFAULT_EXCLUDED_DIRS
        assert len(DEFAULT_EXCLUDED_DIRS) > 0
        assert "./.git/" in DEFAULT_EXCLUDED_DIRS

    def test_default_excluded_files_not_empty(self):
        from api.config import DEFAULT_EXCLUDED_FILES
        assert len(DEFAULT_EXCLUDED_FILES) > 0
        assert "yarn.lock" in DEFAULT_EXCLUDED_FILES


class TestClientClasses:
    """Verify the CLIENT_CLASSES mapping."""

    def test_client_classes_contains_expected_keys(self):
        from api.config import CLIENT_CLASSES
        expected_keys = [
            "OpenAIClient",
            "GoogleEmbedderClient",
            "OllamaClient",
            "BedrockClient",
            "GoogleGenAIClient",
            "OpenRouterClient",
            "AzureAIClient",
            "DashscopeClient",
        ]
        for key in expected_keys:
            assert key in CLIENT_CLASSES, f"{key} missing from CLIENT_CLASSES"

    def test_client_classes_values_are_callable(self):
        from api.config import CLIENT_CLASSES
        for name, cls in CLIENT_CLASSES.items():
            assert callable(cls), f"{name} is not callable"
