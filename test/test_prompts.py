"""Unit tests for api/prompts.py — verify all prompt constants exist and have expected content."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from api.prompts import (
    RAG_SYSTEM_PROMPT,
    RAG_TEMPLATE,
    DEEP_RESEARCH_FIRST_ITERATION_PROMPT,
    DEEP_RESEARCH_FINAL_ITERATION_PROMPT,
)


class TestRAGPrompts:
    def test_system_prompt_is_nonempty_string(self):
        assert isinstance(RAG_SYSTEM_PROMPT, str)
        assert len(RAG_SYSTEM_PROMPT) > 50

    def test_system_prompt_mentions_markdown(self):
        assert "markdown" in RAG_SYSTEM_PROMPT.lower()

    def test_system_prompt_mentions_language_detection(self):
        assert "language" in RAG_SYSTEM_PROMPT.lower()

    def test_template_is_nonempty_string(self):
        assert isinstance(RAG_TEMPLATE, str)
        assert len(RAG_TEMPLATE) > 50

    def test_template_contains_placeholders(self):
        assert "{system_prompt}" in RAG_TEMPLATE
        assert "{input_str}" in RAG_TEMPLATE

    def test_template_has_context_section(self):
        assert "START_OF_CONTEXT" in RAG_TEMPLATE
        assert "END_OF_CONTEXT" in RAG_TEMPLATE

    def test_template_has_conversation_history_section(self):
        assert "START_OF_CONVERSATION_HISTORY" in RAG_TEMPLATE
        assert "END_OF_CONVERSATION_HISTORY" in RAG_TEMPLATE


class TestDeepResearchPrompts:
    def test_first_iteration_is_nonempty(self):
        assert isinstance(DEEP_RESEARCH_FIRST_ITERATION_PROMPT, str)
        assert len(DEEP_RESEARCH_FIRST_ITERATION_PROMPT) > 100

    def test_first_iteration_has_placeholders(self):
        assert "{repo_type}" in DEEP_RESEARCH_FIRST_ITERATION_PROMPT
        assert "{repo_url}" in DEEP_RESEARCH_FIRST_ITERATION_PROMPT
        assert "{repo_name}" in DEEP_RESEARCH_FIRST_ITERATION_PROMPT
        assert "{language_name}" in DEEP_RESEARCH_FIRST_ITERATION_PROMPT

    def test_first_iteration_mentions_research_plan(self):
        assert "Research Plan" in DEEP_RESEARCH_FIRST_ITERATION_PROMPT

    def test_final_iteration_is_nonempty(self):
        assert isinstance(DEEP_RESEARCH_FINAL_ITERATION_PROMPT, str)
        assert len(DEEP_RESEARCH_FINAL_ITERATION_PROMPT) > 100

    def test_final_iteration_has_placeholders(self):
        assert "{repo_type}" in DEEP_RESEARCH_FINAL_ITERATION_PROMPT
        assert "{repo_url}" in DEEP_RESEARCH_FINAL_ITERATION_PROMPT
        assert "{repo_name}" in DEEP_RESEARCH_FINAL_ITERATION_PROMPT
        assert "{language_name}" in DEEP_RESEARCH_FINAL_ITERATION_PROMPT

    def test_final_iteration_mentions_conclusion(self):
        assert "Final Conclusion" in DEEP_RESEARCH_FINAL_ITERATION_PROMPT
