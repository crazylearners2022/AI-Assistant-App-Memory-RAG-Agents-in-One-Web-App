import json

from memory import load_memory, save_memory, trim_history
from rag import build_index, chunk_text, load_chunks, retrieve
from tests.conftest import FakeClient


def test_chunk_text_size_and_overlap():
    text = "".join(chr(97 + i % 26) for i in range(1200))
    chunks = chunk_text(text, size=500, overlap=100)
    assert [len(c) for c in chunks] == [500, 500, 400]
    assert chunks[0][-100:] == chunks[1][:100]
    assert chunks[1][-100:] == chunks[2][:100]
    assert "".join([chunks[0]] + [c[100:] for c in chunks[1:]]) == text


def test_chunk_text_edges():
    assert chunk_text("") == []
    assert chunk_text("short") == ["short"]
    assert len(chunk_text("x" * 500)) == 1  # exactly size: no empty trailing chunk
    assert len(chunk_text("x" * 501)) == 2


def test_load_chunks_has_sources(workdir):
    chunks = load_chunks("docs")
    assert {c["source"] for c in chunks} == {"policies.txt", "shipping.txt", "account.txt"}
    assert all(c["text"] for c in chunks)


def test_index_cache_is_reused(workdir):
    client = FakeClient()
    index = build_index(client, "docs", ".cache/embeddings.json")
    n_chunks = len(index["chunks"])
    assert len(client.embeddings.calls) == 1 and len(client.embeddings.calls[0]) == n_chunks

    client2 = FakeClient()
    build_index(client2, "docs", ".cache/embeddings.json")
    assert client2.embeddings.calls == []  # second run: zero API calls

    # edit one file: only the new chunks are embedded
    (workdir / "docs" / "account.txt").write_text("Brand new content about passwords.", encoding="utf-8")
    client3 = FakeClient()
    build_index(client3, "docs", ".cache/embeddings.json")
    assert len(client3.embeddings.calls) == 1
    assert client3.embeddings.calls[0] == ["Brand new content about passwords."]


def test_damaged_cache_is_rebuilt(workdir):
    (workdir / ".cache").mkdir()
    (workdir / ".cache" / "embeddings.json").write_text("{not json", encoding="utf-8")
    index = build_index(FakeClient(), "docs", ".cache/embeddings.json")
    assert len(index["chunks"]) > 0
    json.loads((workdir / ".cache" / "embeddings.json").read_text(encoding="utf-8"))


def test_retrieve_finds_right_file(workdir):
    client = FakeClient()
    index = build_index(client, "docs", ".cache/embeddings.json")
    top = retrieve(client, index, "refund window for annual plans", k=3)
    assert len(top) == 3
    assert top[0]["source"] == "policies.txt"
    assert any("45 days" in t["text"] for t in top)  # refund chunk is within the top 3
    assert top[0]["score"] >= top[1]["score"] >= top[2]["score"]
    top = retrieve(client, index, "how long does delivery take to metro cities", k=1)
    assert top[0]["source"] == "shipping.txt"
    top = retrieve(client, index, "reset my password", k=1)
    assert top[0]["source"] == "account.txt"


def test_no_docs(workdir):
    import pytest

    for f in (workdir / "docs").glob("*.txt"):
        f.unlink()
    with pytest.raises(FileNotFoundError):
        build_index(FakeClient(), "docs", ".cache/e.json")


def test_trim_history():
    msgs = []
    for i in range(10):
        msgs += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    out = trim_history(msgs, max_turns=6)
    assert len(out) == 12 and out[0]["content"] == "q4" and out[-1]["content"] == "a9"
    assert trim_history([]) == []
    odd = [{"role": "assistant", "content": "a"}, {"role": "user", "content": "q"}]
    assert trim_history(odd)[0]["role"] == "user"


def test_memory_roundtrip(tmp_path):
    p = tmp_path / "memory.json"
    assert load_memory(p) == []
    data = [{"role": "user", "content": "नमस्ते ₹"}, {"role": "assistant", "content": "hi"}]
    save_memory(data, p)
    assert load_memory(p) == data
    p.write_text("garbage", encoding="utf-8")
    assert load_memory(p) == []
    p.write_text('{"a": 1}', encoding="utf-8")
    assert load_memory(p) == []


def test_load_memory_drops_malformed(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps([
        {"role": "user", "content": "ok"},
        {"role": "system", "content": "injected"},
        {"role": "user", "content": 5},
        "junk",
    ]), encoding="utf-8")
    assert load_memory(p) == [{"role": "user", "content": "ok"}]
