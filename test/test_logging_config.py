"""Unit tests for api/logging_config.py — log setup, path validation, env-var parsing."""

import logging
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from api.logging_config import setup_logging, IgnoreLogChangeDetectedFilter


class TestIgnoreLogChangeDetectedFilter:
    def test_allows_normal_message(self):
        filt = IgnoreLogChangeDetectedFilter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="Normal log message", args=(), exc_info=None,
        )
        assert filt.filter(record) is True

    def test_blocks_detected_file_change(self):
        filt = IgnoreLogChangeDetectedFilter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="Detected file change in /some/path", args=(), exc_info=None,
        )
        assert filt.filter(record) is False


class TestSetupLogging:
    def test_default_setup(self):
        setup_logging()
        root = logging.getLogger()
        assert root.level <= logging.INFO

    def test_custom_format(self):
        custom_fmt = "%(levelname)s: %(message)s"
        setup_logging(format=custom_fmt)
        root = logging.getLogger()
        # Verify at least one handler uses the custom format
        has_custom = any(
            h.formatter and h.formatter._fmt == custom_fmt
            for h in root.handlers
        )
        assert has_custom

    def test_log_level_from_env(self):
        with patch.dict(os.environ, {"LOG_LEVEL": "DEBUG"}):
            setup_logging()
            root = logging.getLogger()
            assert root.level == logging.DEBUG

    def test_invalid_max_size_falls_back(self):
        with patch.dict(os.environ, {"LOG_MAX_SIZE": "not_a_number"}):
            # Should not raise
            setup_logging()

    def test_invalid_backup_count_falls_back(self):
        with patch.dict(os.environ, {"LOG_BACKUP_COUNT": "abc"}):
            setup_logging()

    def test_path_traversal_rejected(self):
        # LOG_FILE_PATH outside the trusted log directory should raise
        with patch.dict(os.environ, {"LOG_FILE_PATH": "/tmp/evil.log"}):
            with pytest.raises(ValueError, match="outside the trusted log directory"):
                setup_logging()
