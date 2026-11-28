import json

from agent_core import SYSTEM_PROMPT, run_agent
from rag import build_index
from tests.conftest import FakeClient, text_reply, tool_reply


def make(workdir, script):
    client = FakeClient(script)
    index = build_index(client, "docs", ".cache/embeddings.json")
    return client, index


def test_plain_answer_no_tools(workdir):
    client, index = make(workdir, [text_reply("Hello!")])
    out = run_agent(client, index, [], "hi")
    assert out == {"answer": "Hello!", "tool_calls": [], "sources": []}
    sent = client.chat.completions.calls[0]
    assert sent["temperature"] == 0.2 and sent["model"] == "gpt-4o-mini"
    assert sent["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert len(sent["tools"]) == 3


def test_order_tool_then_answer(workdir):
    client, index = make(workdir, [
        tool_reply(("call_1", "get_order_status", '{"order_id": "1042"}')),
        text_reply("Order 1042 shipped on 2026-11-05, arriving in about 4 days."),
    ])
    out = run_agent(client, index, [], "Where is order 1042?")
    assert out["tool_calls"] == [{"name": "get_order_status", "args": {"order_id": "1042"}}]
    second = client.chat.completions.calls[1]["messages"]
    assert second[-2].tool_calls[0].id == "call_1"          # assistant message with the request
    assert second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "call_1"
    assert json.loads(second[-1]["content"])["status"] == "shipped"


def test_search_docs_real_retrieval_and_sources(workdir):
    client, index = make(workdir, [
        tool_reply(("c1", "search_docs", '{"query": "refund window annual plans"}')),
        text_reply("Annual plans can be refunded within 45 days [policies.txt]."),
    ])
    out = run_agent(client, index, [], "Refund window for annual?")
    assert out["sources"][0] == "policies.txt"
    result = json.loads(client.chat.completions.calls[1]["messages"][-1]["content"])
    assert len(result["results"]) == 3
    assert "45 days" in result["results"][0]["text"]
    assert "[policies.txt]" in out["answer"]


def test_two_tools_in_one_turn_and_history(workdir):
    client, index = make(workdir, [
        tool_reply(("a", "get_order_status", '{"order_id": "1043"}'), ("b", "calculate", '{"expression": "4999 * 0.18"}')),
        text_reply("done"),
    ])
    history = [{"role": "user", "content": "earlier q"}, {"role": "assistant", "content": "earlier a"}]
    out = run_agent(client, index, history, "now")
    assert [c["name"] for c in out["tool_calls"]] == ["get_order_status", "calculate"]
    msgs = client.chat.completions.calls[0]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    tools = client.chat.completions.calls[1]["messages"][-2:]
    assert json.loads(tools[1]["content"]) == {"result": 899.82}


def test_bad_tool_args_do_not_crash(workdir):
    client, index = make(workdir, [
        tool_reply(("a", "calculate", "{broken")),
        tool_reply(("b", "mystery_tool", "{}")),
        text_reply("Sorry, something went wrong."),
    ])
    out = run_agent(client, index, [], "x")
    assert out["answer"] == "Sorry, something went wrong."
    err = json.loads(client.chat.completions.calls[1]["messages"][-1]["content"])
    assert "error" in err


def test_max_steps(workdir):
    loop = [tool_reply((f"c{i}", "calculate", '{"expression": "1+1"}')) for i in range(10)]
    client, index = make(workdir, loop)
    out = run_agent(client, index, [], "loop forever", max_steps=5)
    assert out["answer"] == "Sorry, I couldn't finish that in time."
    assert len(client.chat.completions.calls) == 5


def test_empty_content(workdir):
    client, index = make(workdir, [text_reply(None)])
    assert run_agent(client, index, [], "x")["answer"] == ""


def test_optional_model_settings(workdir, monkeypatch):
    import agent_core

    monkeypatch.setattr(agent_core, "TEMPERATURE", None)
    monkeypatch.setattr(agent_core, "REASONING_EFFORT", "none")
    client, index = make(workdir, [text_reply("ok")])
    run_agent(client, index, [], "hi")
    sent = client.chat.completions.calls[0]
    assert "temperature" not in sent and sent["reasoning_effort"] == "none"

    monkeypatch.setattr(agent_core, "TEMPERATURE", 0.2)
    monkeypatch.setattr(agent_core, "REASONING_EFFORT", None)
    assert agent_core.model_settings() == {"temperature": 0.2}
