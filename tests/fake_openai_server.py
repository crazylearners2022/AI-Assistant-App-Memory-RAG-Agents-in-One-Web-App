"""A tiny local stand-in for api.openai.com, so the REAL openai SDK sends REAL HTTP requests.

Run:  python tests/fake_openai_server.py 8765
Then: OPENAI_BASE_URL=http://127.0.0.1:8765/v1 OPENAI_API_KEY=sk-test streamlit run app.py
"""
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests.conftest import fake_vector  # noqa: E402

REQUESTS = []  # every request body, for the tests to inspect


def chat_response(body):
    messages = body["messages"]
    last = messages[-1]
    if last["role"] == "tool":
        answer = "Tool said: " + last["content"][:80]
        msg = {"role": "assistant", "content": answer}
        finish = "stop"
    else:
        text = last["content"].lower()
        if "order" in text:
            call = {"id": "call_1", "type": "function",
                    "function": {"name": "get_order_status", "arguments": json.dumps({"order_id": "1042"})}}
        elif "refund" in text:
            call = {"id": "call_2", "type": "function",
                    "function": {"name": "search_docs", "arguments": json.dumps({"query": "refund window"})}}
        else:
            call = None
        if call:
            msg = {"role": "assistant", "content": None, "tool_calls": [call]}
            finish = "tool_calls"
        else:
            msg = {"role": "assistant", "content": "Hello from the fake server."}
            finish = "stop"
    return {"id": "chatcmpl-fake", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}]}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        REQUESTS.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        if self.path.endswith("/embeddings"):
            inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
            out = {"object": "list", "model": body["model"],
                   "data": [{"object": "embedding", "index": i, "embedding": fake_vector(t)} for i, t in enumerate(inputs)],
                   "usage": {"prompt_tokens": 1, "total_tokens": 1}}
        elif self.path.endswith("/chat/completions"):
            out = chat_response(body)
        else:
            self.send_response(404); self.end_headers(); return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def serve(port):
    return HTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    serve(int(sys.argv[1])).serve_forever()
