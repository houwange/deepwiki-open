"""Shared utilities for model client implementations.

This module centralizes helper functions that were previously duplicated across
openai_client.py, azureai_client.py, and dashscope_client.py.
"""

import logging
from typing import List, Union, Generator, Dict, Any

from openai import (
    APITimeoutError,
    InternalServerError,
    RateLimitError,
    UnprocessableEntityError,
    BadRequestError,
)
from openai.types import CreateEmbeddingResponse
from openai.types.chat import ChatCompletionChunk, ChatCompletion
from openai import Stream

from adalflow.core.types import (
    TokenLogProb,
    CompletionUsage,
    GeneratorOutput,
    EmbedderOutput,
)
from adalflow.components.model_client.utils import parse_embedding_response

log = logging.getLogger(__name__)

# Shared exception tuple for @backoff.on_exception decorators across clients.
OPENAI_BACKOFF_EXCEPTIONS = (
    APITimeoutError,
    InternalServerError,
    RateLimitError,
    UnprocessableEntityError,
    BadRequestError,
)


# ---------------------------------------------------------------------------
# Completion parsing helpers
# ---------------------------------------------------------------------------

def get_first_message_content(completion: ChatCompletion) -> str:
    """Extract the content of the first message from a chat completion."""
    log.debug(f"raw completion: {completion}")
    return completion.choices[0].message.content


def parse_stream_response(completion: ChatCompletionChunk) -> str:
    """Parse the response of the stream API."""
    return completion.choices[0].delta.content


def handle_streaming_response(generator: Stream[ChatCompletionChunk]):
    """Handle the streaming response by yielding parsed content."""
    for completion in generator:
        log.debug(f"Raw chunk completion: {completion}")
        parsed_content = parse_stream_response(completion)
        yield parsed_content


def get_all_messages_content(completion: ChatCompletion) -> List[str]:
    """When n > 1, get all the messages content."""
    return [c.message.content for c in completion.choices]


def get_probabilities(completion: ChatCompletion) -> List[List[TokenLogProb]]:
    """Get the probabilities of each token in the completion."""
    log_probs = []
    for c in completion.choices:
        content = c.logprobs.content
        log_probs_for_choice = []
        for openai_token_logprob in content:
            token = openai_token_logprob.token
            logprob = openai_token_logprob.logprob
            log_probs_for_choice.append(TokenLogProb(token=token, logprob=logprob))
        log_probs.append(log_probs_for_choice)
    return log_probs


def estimate_token_count(text: str) -> int:
    """Estimate the token count of a given text using a simple space-split heuristic."""
    return len(text.split())


# ---------------------------------------------------------------------------
# Chat completion & usage helpers
# ---------------------------------------------------------------------------

def parse_chat_completion(
    completion: Union[ChatCompletion, Generator[ChatCompletionChunk, None, None]],
    chat_completion_parser=None,
) -> GeneratorOutput:
    """Parse a chat completion into a GeneratorOutput.

    Shared implementation used by OpenAIClient and AzureAIClient.
    """
    parser = chat_completion_parser or get_first_message_content
    try:
        data = parser(completion)
    except Exception as e:
        log.error(f"Error parsing the completion: {e}")
        return GeneratorOutput(data=None, error=str(e), raw_response=completion)

    try:
        usage = track_completion_usage(completion)
        return GeneratorOutput(
            data=None, error=None, raw_response=data, usage=usage
        )
    except Exception as e:
        log.error(f"Error tracking the completion usage: {e}")
        return GeneratorOutput(data=None, error=str(e), raw_response=data)


def track_completion_usage(
    completion: Union[ChatCompletion, Generator[ChatCompletionChunk, None, None]],
) -> CompletionUsage:
    """Extract usage information from a chat completion."""
    try:
        return CompletionUsage(
            completion_tokens=completion.usage.completion_tokens,
            prompt_tokens=completion.usage.prompt_tokens,
            total_tokens=completion.usage.total_tokens,
        )
    except Exception as e:
        log.error(f"Error tracking the completion usage: {e}")
        return CompletionUsage(
            completion_tokens=None, prompt_tokens=None, total_tokens=None
        )


# ---------------------------------------------------------------------------
# Embedding response helper
# ---------------------------------------------------------------------------

def parse_embedding_response_safe(response: CreateEmbeddingResponse) -> EmbedderOutput:
    """Parse an embedding response with error handling.

    Wraps adalflow's ``parse_embedding_response`` in a try/except so callers
    don't need to duplicate the same error-handling boilerplate.
    """
    try:
        return parse_embedding_response(response)
    except Exception as e:
        log.error(f"Error parsing the embedding response: {e}")
        return EmbedderOutput(data=[], error=str(e), raw_response=response)


# ---------------------------------------------------------------------------
# Pickle (serialisation) helpers for model clients
# ---------------------------------------------------------------------------

def client_pickle_getstate(instance) -> Dict[str, Any]:
    """Shared __getstate__ for model clients that exclude unpicklable client objects."""
    state = instance.__dict__.copy()
    if "sync_client" in state:
        del state["sync_client"]
    if "async_client" in state:
        del state["async_client"]
    return state


def client_pickle_setstate(instance, state: Dict[str, Any]) -> None:
    """Shared __setstate__ for model clients that re-initialise clients after unpickling."""
    instance.__dict__.update(state)
    instance.sync_client = instance.init_sync_client()
    instance.async_client = None
