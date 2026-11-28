"""StudyNest assistant: memory (V5) + RAG (V6) + agent (V7) in one Streamlit app."""
import os

import streamlit as st
from openai import OpenAI, OpenAIError

from agent_core import run_agent
from config import MAX_INPUT_CHARS, MAX_QUESTIONS_PER_SESSION
from memory import load_memory, save_memory, trim_history
from rag import build_index

st.set_page_config(page_title="StudyNest Assistant", page_icon="🤖")


def get_api_key():
    """Environment variable first, then Streamlit secrets. Never hard-coded."""
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    try:
        return st.secrets["OPENAI_API_KEY"]
    except (KeyError, FileNotFoundError):
        return None


@st.cache_resource(show_spinner="Reading the documents...")
def get_index(_client):
    # Cached for the whole server process; embeddings are also saved to .cache/embeddings.json
    return build_index(_client)


def clear_chat():
    st.session_state.messages = []
    st.session_state.tool_log = []
    st.session_state.question_count = 0
    if st.session_state.get("persist"):
        save_memory([])


# ---- Session state -----------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role", "content", "sources"?}]
    st.session_state.tool_log = []  # [{"name", "args"}]
    st.session_state.question_count = 0
    st.session_state.memory_loaded = False

# ---- Sidebar -----------------------------------------------------------------
st.sidebar.title("Controls")
persist = st.sidebar.checkbox(
    "Save chat to memory.json",
    key="persist",
    help="Off by default. On a public app, everyone would share one file.",
)
st.sidebar.button("Clear chat", on_click=clear_chat)
st.sidebar.subheader("Tools called")
tool_box = st.sidebar.container()  # we fill this at the END, after the agent has run

if persist and not st.session_state.memory_loaded:
    st.session_state.memory_loaded = True
    if not st.session_state.messages:  # never overwrite a chat that is already on screen
        st.session_state.messages = load_memory()

# ---- Main page ---------------------------------------------------------------
st.title("🤖 StudyNest Assistant")
st.caption("Ask about refunds, shipping, accounts, or an order (try 1042). Memory + RAG + tools in one app.")

api_key = get_api_key()
if not api_key:
    st.error("No API key found. Set OPENAI_API_KEY as an environment variable or in .streamlit/secrets.toml.")
    st.stop()

client = OpenAI(api_key=api_key)
try:
    index = get_index(client)
except (OpenAIError, FileNotFoundError) as exc:
    st.error(f"Could not prepare the documents: {exc}")
    st.stop()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption("Retrieved from: " + ", ".join(message["sources"]))

limit_reached = st.session_state.question_count >= MAX_QUESTIONS_PER_SESSION
if limit_reached:
    st.info("Question limit reached for this session. Click 'Clear chat' to start again.")

question = st.chat_input("Ask a question...", max_chars=MAX_INPUT_CHARS, disabled=limit_reached)

if question:
    st.session_state.question_count += 1
    with st.chat_message("user"):
        st.markdown(question)

    # Memory: send only the last few turns, as plain role/content pairs.
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    history = trim_history(history)

    with st.chat_message("assistant"):
        # No streaming here: see the note in README / the video for why.
        with st.spinner("Thinking..."):
            try:
                reply = run_agent(client, index, history, question)
            except OpenAIError as exc:
                reply = None
                st.error(f"The AI service returned an error: {exc}")
        if reply:
            st.markdown(reply["answer"])
            if reply["sources"]:
                st.caption("Retrieved from: " + ", ".join(reply["sources"]))

    if reply:
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append(
            {"role": "assistant", "content": reply["answer"], "sources": reply["sources"]}
        )
        st.session_state.tool_log += reply["tool_calls"]
        if persist:
            save_memory(st.session_state.messages)

# ---- Fill the sidebar tool list (last, so it includes the newest turn) --------
with tool_box:
    if not st.session_state.tool_log:
        st.caption("No tools called yet.")
    for call in reversed(st.session_state.tool_log[-10:]):
        st.code(f"{call['name']}({call['args']})", language="python", wrap_lines=True)
