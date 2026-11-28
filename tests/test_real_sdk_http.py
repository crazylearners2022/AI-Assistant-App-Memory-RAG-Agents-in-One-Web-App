"""Real openai SDK -> real HTTP -> fake local server. Proves the request/response shapes work with the SDK."""
import threading

import pytest
from openai import OpenAI

from agent_core import run_agent
from rag import build_index
from tests import fake_openai_server as srv


@pytest.fixture
def client(workdir):
    srv.REQUESTS.clear()
    server = srv.serve(0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield OpenAI(api_key="sk-test-not-real", base_url=f"http://127.0.0.1:{port}/v1", max_retries=0)
    server.shutdown()


def test_full_flow_over_http(client):
    index = build_index(client)
    emb = [r for r in srv.REQUESTS if r["path"].endswith("/embeddings")]
    assert emb[0]["body"]["model"] == "text-embedding-3-small"

    out = run_agent(client, index, [], "Where is my order 1042?")
    assert out["tool_calls"] == [{"name": "get_order_status", "args": {"order_id": "1042"}}]
    assert "shipped" in out["answer"]
    chats = [r for r in srv.REQUESTS if r["path"].endswith("/chat/completions")]
    assert len(chats) == 2
    assert chats[0]["auth"] == "Bearer sk-test-not-real"
    assert chats[0]["body"]["temperature"] == 0.2
    assert len(chats[0]["body"]["tools"]) == 3
    # second request carries the assistant tool_calls message + the tool result
    msgs = chats[1]["body"]["messages"]
    assert msgs[-2]["tool_calls"][0]["id"] == "call_1"
    assert msgs[-1]["role"] == "tool" and msgs[-1]["tool_call_id"] == "call_1"

    out = run_agent(client, index, [], "What is your refund policy?")
    assert out["sources"] and out["tool_calls"][0]["name"] == "search_docs"
    assert "policies.txt" in out["sources"]
