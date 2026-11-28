"""Shared fakes: a fake OpenAI client that returns REAL openai SDK types."""
import hashlib
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from openai.types import CreateEmbeddingResponse, Embedding
from openai.types.chat import ChatCompletion, ChatCompletionMessage, ChatCompletionMessageFunctionToolCall
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message_function_tool_call import Function
from openai.types.create_embedding_response import Usage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DIMS = 1024


def fake_vector(text):
    """Deterministic bag-of-words embedding: each word adds weight to a hashed dimension."""
    vec = np.zeros(DIMS)
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        vec[h % DIMS] += 1.0
    if not vec.any():
        vec[0] = 1.0
    return (vec / np.linalg.norm(vec)).tolist()


def completion(message, finish_reason="stop"):
    return ChatCompletion(
        id="chatcmpl-test",
        object="chat.completion",
        created=0,
        model="gpt-4o-mini",
        choices=[Choice(index=0, finish_reason=finish_reason, message=message)],
    )


def text_reply(text):
    return completion(ChatCompletionMessage(role="assistant", content=text))


def tool_reply(*calls):
    """calls: (id, name, arguments_json_string)"""
    tool_calls = [
        ChatCompletionMessageFunctionToolCall(
            id=i, type="function", function=Function(name=n, arguments=a)
        )
        for i, n, a in calls
    ]
    return completion(
        ChatCompletionMessage(role="assistant", content=None, tool_calls=tool_calls),
        finish_reason="tool_calls",
    )


class FakeEmbeddings:
    def __init__(self):
        self.calls = []  # list of input lists

    def create(self, model, input, **kwargs):
        assert model == "text-embedding-3-small"
        texts = [input] if isinstance(input, str) else list(input)
        self.calls.append(texts)
        return CreateEmbeddingResponse(
            data=[Embedding(embedding=fake_vector(t), index=i, object="embedding") for i, t in enumerate(texts)],
            model=model,
            object="list",
            usage=Usage(prompt_tokens=1, total_tokens=1),
        )


class FakeCompletions:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []  # the kwargs of every create() call

    def create(self, **kwargs):
        # Snapshot the messages: the agent mutates the list later.
        snap = dict(kwargs)
        snap["messages"] = list(kwargs["messages"])
        self.calls.append(snap)
        if not self.script:
            raise AssertionError("FakeClient ran out of scripted replies")
        return self.script.pop(0)


class FakeClient:
    def __init__(self, script=()):
        self.embeddings = FakeEmbeddings()
        self.chat = type("Chat", (), {})()
        self.chat.completions = FakeCompletions(script)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """A scratch folder with a copy of docs/, so cache and memory files never touch the project."""
    shutil.copytree(ROOT / "docs", tmp_path / "docs")
    monkeypatch.chdir(tmp_path)
    return tmp_path
