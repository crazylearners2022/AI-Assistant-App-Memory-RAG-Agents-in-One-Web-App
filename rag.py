"""Video 6, packaged as a module: load docs, chunk, embed (with a file cache), retrieve."""
import hashlib
import json
from pathlib import Path

import numpy as np

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCS_DIR,
    EMBED_CACHE_PATH,
    EMBEDDING_MODEL,
    TOP_K,
)


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into pieces of `size` characters; each piece repeats the last `overlap` characters."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start : start + size].strip()
        if chunk:
            chunks.append(chunk)
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def load_chunks(docs_dir=DOCS_DIR):
    """Read every .txt file and return a list of {"source": filename, "text": chunk}."""
    chunks = []
    for path in sorted(Path(docs_dir).glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for piece in chunk_text(text):
            chunks.append({"source": path.name, "text": piece})
    return chunks


def _key(text):
    # The cache key includes the model name, so changing the model never reuses old vectors.
    return hashlib.sha256(f"{EMBEDDING_MODEL}|{text}".encode("utf-8")).hexdigest()


def _embed(client, texts):
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def build_index(client, docs_dir=DOCS_DIR, cache_path=EMBED_CACHE_PATH):
    """Embed all chunks, reusing vectors saved in the cache file. Only new or edited chunks cost an API call."""
    chunks = load_chunks(docs_dir)
    if not chunks:
        raise FileNotFoundError(f"No .txt files found in '{docs_dir}/'")

    cache_file = Path(cache_path)
    cache = {}
    if cache_file.exists():
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cache = {}  # a damaged cache is not fatal: just rebuild it

    missing = [c["text"] for c in chunks if _key(c["text"]) not in cache]
    if missing:
        for text, vector in zip(missing, _embed(client, missing)):
            cache[_key(text)] = vector
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cache), encoding="utf-8")

    vectors = np.array([cache[_key(c["text"])] for c in chunks], dtype=float)
    # Normalise once, so cosine similarity later is just a dot product.
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return {"chunks": chunks, "vectors": vectors}


def retrieve(client, index, query, k=TOP_K):
    """Return the k most similar chunks as [{"source", "text", "score"}]."""
    query_vector = np.array(_embed(client, [query])[0], dtype=float)
    query_vector = query_vector / np.linalg.norm(query_vector)
    scores = index["vectors"] @ query_vector
    best = np.argsort(scores)[::-1][:k]
    return [
        {
            "source": index["chunks"][i]["source"],
            "text": index["chunks"][i]["text"],
            "score": round(float(scores[i]), 3),
        }
        for i in best
    ]
