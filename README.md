# StudyNest Assistant: Memory + RAG + Agent in one Streamlit app

Video 8 of the **Generative AI Masterclass 2026**. It combines:

- **Video 5**: chat memory (recent turns, optional `memory.json`)
- **Video 6**: RAG (chunk, embed, retrieve from the `docs/` folder, cite sources)
- **Video 7**: a tool-calling agent (`get_order_status`, `calculate`, `search_docs`)

The model only *requests* a tool. Our code runs it.

## Files

| File | What it does |
| --- | --- |
| `app.py` | Streamlit web UI (chat, sidebar, clear button) |
| `agent_core.py` | Tools, tool specs, `run_tool`, the agent loop |
| `rag.py` | `chunk_text`, embeddings with a file cache, `retrieve` |
| `memory.py` | `trim_history`, `load_memory`, `save_memory` |
| `config.py` | Every setting in one place, including `MODEL` |
| `docs/` | Three sample documents (policies, shipping, account) |
| `tests/` | Mocked tests (no API key needed) |

## Run it locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export OPENAI_API_KEY="sk-..."   # or copy .streamlit/secrets.toml.example to .streamlit/secrets.toml
streamlit run app.py
```

Try: "What is the refund window for annual plans?", "Where is order 1042?", "What is 18% GST on 4999?", and "Where is order 1042, and how many days until it arrives?"

## Pick a current model

`MODEL` in `config.py` is `gpt-4o-mini`, which OpenAI lists as **deprecated, shutting down 14 Jan 2027**. Check the OpenAI model docs for a current model before you record or deploy. Two things to watch:

- Some newer models only support tool calling through the Responses API. This app uses Chat Completions.
- At the time of writing, the docs say `gpt-6-luna` supports Chat Completions function calling only with `reasoning_effort="none"`. Set `REASONING_EFFORT = "none"` in `config.py` for that model, and set `TEMPERATURE = None` if the model rejects it. Always check the docs for your model.

## Embeddings cache

Embeddings are saved to `.cache/embeddings.json`, keyed by a hash of the model name and chunk text. Restart the app and nothing is re-embedded. Edit one document and only its new chunks are embedded. Delete `.cache/` to rebuild everything.

## Why no streaming?

The agent loop makes several model calls. Early calls are tool requests (not text), and their arguments arrive in small pieces. Streaming only the final answer means handling both kinds of streamed messages. To keep the code beginner friendly, the app shows a spinner and then the full answer.

## Tests (mocked, no API key, no cost)

```bash
pip install pytest
python -m pytest -q tests
```

The tests use a fake client that returns real `openai` SDK objects, deterministic fake embeddings, Streamlit's `AppTest`, and a tiny local fake OpenAI server for an HTTP-level check. They do **not** call the live OpenAI API.

## Deploy free on Streamlit Community Cloud

1. Push this folder to a GitHub repository. Check `.gitignore` is included. Never commit `secrets.toml`.
2. Go to <https://share.streamlit.io>, click **Create app**, choose **Yup, I have an app**.
3. Pick the repository, branch, and `app.py` as the main file.
4. Click **Advanced settings**, pick a Python version, and paste into **Secrets**:
   ```toml
   OPENAI_API_KEY = "sk-..."
   ```
5. Click **Save**, then **Deploy**.

## Security checklist for a public app

- Your OpenAI key stays in Secrets or environment variables, never in the code or the repo.
- Every visitor spends **your** API credit. Set a spending limit in your OpenAI project, and consider making the app private (invite viewers by email).
- The app limits message length and questions per session. That is a speed bump, not real rate limiting: refreshing the page resets it.
- Leave "Save chat to memory.json" off on a public app. All visitors would share one file.
- `calculate` uses a restricted `eval`. It is fine for a demo; for production use a proper expression parser.
- Documents in `docs/` are sent to OpenAI for embeddings and answers. Don't put private data in them.
