"""Run the real app.py headlessly with Streamlit's AppTest. Only the OpenAI client is faked."""
from unittest.mock import patch

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from memory import load_memory
from tests.conftest import ROOT, FakeClient, text_reply, tool_reply

APP = str(ROOT / "app.py")


@pytest.fixture(autouse=True)
def fresh(workdir, monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    yield
    st.cache_resource.clear()


def run_app(client):
    """Patch openai.OpenAI so app.py's `OpenAI(api_key=...)` returns our fake."""
    p = patch("openai.OpenAI", return_value=client)
    p.start()
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    return at, p


def test_renders_without_input(workdir):
    client = FakeClient()
    at, p = run_app(client)
    try:
        assert not at.exception
        assert at.title[0].value == "🤖 StudyNest Assistant"
        assert len(at.chat_input) == 1
        assert at.chat_input[0].max_chars == 500
        assert len(at.chat_message) == 0
        assert (workdir / ".cache" / "embeddings.json").exists()
    finally:
        p.stop()


def test_question_gets_reply_with_tool_and_sources(workdir):
    client = FakeClient([
        tool_reply(("c1", "search_docs", '{"query": "refund window annual plans"}')),
        text_reply("Annual plans can be refunded within 45 days [policies.txt]."),
    ])
    at, p = run_app(client)
    try:
        at.chat_input[0].set_value("What is the refund window for annual plans?").run()
        assert not at.exception
        roles = [m.name for m in at.chat_message]
        assert roles == ["user", "assistant"]
        assert "45 days" in at.chat_message[1].markdown[0].value
        captions = [c.value for c in at.caption]
        assert any("Retrieved from: policies.txt" in c for c in captions)
        # sidebar shows the tool call
        side = [c.value for c in at.sidebar.code]
        assert any(c.startswith("search_docs(") for c in side)
        assert at.session_state.question_count == 1
        assert len(at.session_state.messages) == 2
    finally:
        p.stop()


def test_memory_second_turn_sends_history(workdir):
    client = FakeClient([text_reply("Hi Satish."), text_reply("You said hi.")])
    at, p = run_app(client)
    try:
        at.chat_input[0].set_value("hi").run()
        at.chat_input[0].set_value("what did I say?").run()
        assert not at.exception
        second_call = client.chat.completions.calls[1]["messages"]
        assert [m["role"] for m in second_call] == ["system", "user", "assistant", "user"]
        assert second_call[1]["content"] == "hi"
        assert set(second_call[2].keys()) == {"role", "content"}  # 'sources' is NOT sent to the model
        assert len(at.chat_message) == 4
    finally:
        p.stop()


def test_history_is_trimmed_to_six_turns(workdir):
    client = FakeClient([text_reply(f"a{i}") for i in range(9)])
    at, p = run_app(client)
    try:
        for i in range(9):
            at.chat_input[0].set_value(f"q{i}").run()
        last = client.chat.completions.calls[8]["messages"]
        assert len(last) == 1 + 12 + 1  # system + 6 turns + new question
        assert last[1]["content"] == "q2"
        assert len(at.chat_message) == 18  # but the screen still shows everything
    finally:
        p.stop()


def test_clear_chat_button(workdir):
    client = FakeClient([text_reply("ok")])
    at, p = run_app(client)
    try:
        at.chat_input[0].set_value("hello").run()
        assert len(at.chat_message) == 2
        at.sidebar.button[0].click().run()
        assert len(at.chat_message) == 0
        assert at.session_state.question_count == 0
        assert at.session_state.tool_log == []
    finally:
        p.stop()


def test_persistence_saves_and_loads(workdir):
    client = FakeClient([text_reply("saved reply")])
    at, p = run_app(client)
    try:
        at.sidebar.checkbox(key="persist").check().run()
        at.chat_input[0].set_value("remember me").run()
        saved = load_memory(workdir / "memory.json")
        assert [m["content"] for m in saved] == ["remember me", "saved reply"]
    finally:
        p.stop()

    # a brand-new session with persistence on loads it back
    st.cache_resource.clear()
    at2, p2 = run_app(FakeClient())
    try:
        at2.sidebar.checkbox(key="persist").check().run()
        assert [m.name for m in at2.chat_message] == ["user", "assistant"]
        # clearing also empties the file
        at2.sidebar.button[0].click().run()
        assert load_memory(workdir / "memory.json") == []
    finally:
        p2.stop()


def test_persistence_off_by_default(workdir):
    at, p = run_app(FakeClient([text_reply("x")]))
    try:
        at.chat_input[0].set_value("hi").run()
        assert not (workdir / "memory.json").exists()
    finally:
        p.stop()


def test_missing_api_key_shows_error(workdir, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("No API key" in e.value for e in at.error)
    assert len(at.chat_input) == 0  # st.stop() before the chat box


def test_key_from_streamlit_secrets(workdir, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    seen = {}

    def factory(api_key=None, **kw):
        seen["key"] = api_key
        return FakeClient([text_reply("ok")])

    with patch("openai.OpenAI", side_effect=factory):
        at = AppTest.from_file(APP, default_timeout=30)
        at.secrets["OPENAI_API_KEY"] = "sk-from-secrets"
        at.run()
        assert not at.exception
        at.chat_input[0].set_value("hi").run()
    assert seen["key"] == "sk-from-secrets"
    assert at.chat_message[1].markdown[0].value == "ok"


def test_api_error_is_shown_not_crashed(workdir):
    import httpx2 as httpx
    import openai

    client = FakeClient()

    def raise_err(**kw):
        raise openai.APIConnectionError(request=httpx.Request("POST", "https://x"))

    client.chat.completions.create = raise_err
    at, p = run_app(client)
    try:
        at.chat_input[0].set_value("hi").run()
        assert not at.exception
        assert any("error" in e.value.lower() for e in at.error)
        assert at.session_state.messages == []  # failed turn is not stored
    finally:
        p.stop()


def test_session_question_limit(workdir):
    client = FakeClient()
    at, p = run_app(client)
    try:
        at.session_state.question_count = 25
        at.run()
        assert at.chat_input[0].disabled
        assert any("limit" in i.value.lower() for i in at.info)
    finally:
        p.stop()


def test_embedding_failure_is_shown_not_crashed(workdir):
    import httpx2 as httpx
    import openai

    client = FakeClient()

    def raise_err(**kw):
        raise openai.APIConnectionError(request=httpx.Request("POST", "https://x"))

    client.embeddings.create = raise_err
    at, p = run_app(client)
    try:
        assert not at.exception
        assert any("Could not prepare the documents" in e.value for e in at.error)
        assert len(at.chat_input) == 0
    finally:
        p.stop()
