"""Unit tests for api/rag.py — Memory, CustomConversation, dataclasses, RAGAnswer."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from api.rag import (
    UserQuery,
    AssistantResponse,
    DialogTurn,
    CustomConversation,
    Memory,
    RAGAnswer,
)


# ---------------------------------------------------------------------------
# Dataclass basics
# ---------------------------------------------------------------------------
class TestDataclasses:
    def test_user_query(self):
        q = UserQuery(query_str="What is X?")
        assert q.query_str == "What is X?"

    def test_assistant_response(self):
        r = AssistantResponse(response_str="X is Y.")
        assert r.response_str == "X is Y."

    def test_dialog_turn(self):
        turn = DialogTurn(
            id="abc-123",
            user_query=UserQuery(query_str="Q"),
            assistant_response=AssistantResponse(response_str="A"),
        )
        assert turn.id == "abc-123"
        assert turn.user_query.query_str == "Q"
        assert turn.assistant_response.response_str == "A"


class TestRAGAnswer:
    def test_defaults(self):
        ans = RAGAnswer()
        assert ans.rationale == ""
        assert ans.answer == ""

    def test_custom_values(self):
        ans = RAGAnswer(rationale="Because...", answer="42")
        assert ans.rationale == "Because..."
        assert ans.answer == "42"

    def test_output_fields(self):
        assert "rationale" in RAGAnswer.__output_fields__
        assert "answer" in RAGAnswer.__output_fields__


# ---------------------------------------------------------------------------
# CustomConversation
# ---------------------------------------------------------------------------
class TestCustomConversation:
    def test_init_empty(self):
        conv = CustomConversation()
        assert conv.dialog_turns == []

    def test_append_dialog_turn(self):
        conv = CustomConversation()
        turn = DialogTurn(
            id="1",
            user_query=UserQuery(query_str="Hi"),
            assistant_response=AssistantResponse(response_str="Hello"),
        )
        conv.append_dialog_turn(turn)
        assert len(conv.dialog_turns) == 1
        assert conv.dialog_turns[0].id == "1"

    def test_append_multiple_turns(self):
        conv = CustomConversation()
        for i in range(5):
            conv.append_dialog_turn(
                DialogTurn(
                    id=str(i),
                    user_query=UserQuery(query_str=f"Q{i}"),
                    assistant_response=AssistantResponse(response_str=f"A{i}"),
                )
            )
        assert len(conv.dialog_turns) == 5

    def test_append_recovers_missing_attr(self):
        conv = CustomConversation()
        del conv.dialog_turns
        turn = DialogTurn(
            id="x",
            user_query=UserQuery(query_str="Q"),
            assistant_response=AssistantResponse(response_str="A"),
        )
        conv.append_dialog_turn(turn)
        assert len(conv.dialog_turns) == 1


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
class TestMemory:
    def test_init_empty(self):
        mem = Memory()
        result = mem.call()
        assert result == {}

    def test_add_and_retrieve_dialog_turn(self):
        mem = Memory()
        success = mem.add_dialog_turn("Hello?", "Hi there!")
        assert success is True
        result = mem.call()
        assert len(result) == 1
        turn = list(result.values())[0]
        assert turn.user_query.query_str == "Hello?"
        assert turn.assistant_response.response_str == "Hi there!"

    def test_add_multiple_turns(self):
        mem = Memory()
        mem.add_dialog_turn("Q1", "A1")
        mem.add_dialog_turn("Q2", "A2")
        mem.add_dialog_turn("Q3", "A3")
        result = mem.call()
        assert len(result) == 3

    def test_dialog_turn_ids_are_unique(self):
        mem = Memory()
        mem.add_dialog_turn("Q1", "A1")
        mem.add_dialog_turn("Q2", "A2")
        result = mem.call()
        ids = list(result.keys())
        assert ids[0] != ids[1]

    def test_memory_call_returns_ordered_dict(self):
        mem = Memory()
        mem.add_dialog_turn("First", "Response1")
        mem.add_dialog_turn("Second", "Response2")
        result = mem.call()
        assert isinstance(result, dict)

    def test_recovery_on_corrupted_conversation(self):
        mem = Memory()
        # Simulate corruption
        mem.current_conversation = None
        # add_dialog_turn should try to recover
        result = mem.add_dialog_turn("Q", "A")
        # Whether recovery succeeds or returns False, it shouldn't crash
        assert isinstance(result, bool)

    def test_call_with_no_dialog_turns_attr(self):
        mem = Memory()
        del mem.current_conversation.dialog_turns
        result = mem.call()
        assert result == {}
