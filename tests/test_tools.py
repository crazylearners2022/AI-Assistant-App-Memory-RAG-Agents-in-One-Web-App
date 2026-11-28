import json

import agent_core
from agent_core import calculate, get_order_status, run_tool, tool_specs
from tests.conftest import FakeClient, tool_reply


def test_get_order_status():
    assert get_order_status("1042") == {"status": "shipped", "shipped_on": "2026-11-05", "eta_days": 4}
    assert get_order_status(1043)["status"] == "processing"  # numbers work too
    assert "error" in get_order_status("9999")


def test_calculate():
    assert calculate("4999 * 0.18") == {"result": 899.82}
    assert calculate("100 / 4") == {"result": 25}
    assert calculate("2 + 3") == {"result": 5}
    assert "error" in calculate("5/0")
    assert "error" in calculate("__import__('os').system('ls')")
    assert "error" in calculate("1" * 200)


def test_calculate_power_does_not_hang():
    # '*' is allowed, so '**' reaches eval. Make sure a huge power is rejected, not computed.
    out = calculate("9**9**9")
    assert "error" in out


def test_tool_specs_valid_shape():
    names = [t["function"]["name"] for t in tool_specs]
    assert names == ["get_order_status", "calculate", "search_docs"]
    for t in tool_specs:
        assert t["type"] == "function"
        assert t["function"]["parameters"]["type"] == "object"
        json.dumps(t)


def call(name, args):
    resp = tool_reply(("c1", name, args))
    return resp.choices[0].message.tool_calls[0]


def test_run_tool_errors():
    c = FakeClient()
    assert "error" in run_tool(call("nope", "{}"), c, None)[0]
    assert "error" in run_tool(call("calculate", "not json"), c, None)[0]
    assert "error" in run_tool(call("calculate", "[1,2]"), c, None)[0]
    assert "error" in run_tool(call("calculate", '{"wrong": 1}'), c, None)[0]
    # the model must not be able to pass client/index itself
    assert "error" in run_tool(call("search_docs", '{"query": "x", "client": 1}'), c, None)[0]
    assert run_tool(call("get_order_status", '{"order_id": 1042}'), c, None)[0]["status"] == "shipped"


def test_missing_secrets_file_is_a_file_not_found_error():
    # app.py relies on this: with no secrets.toml, st.secrets[...] raises a FileNotFoundError subclass.
    import streamlit.errors

    assert issubclass(streamlit.errors.StreamlitSecretNotFoundError, FileNotFoundError)
