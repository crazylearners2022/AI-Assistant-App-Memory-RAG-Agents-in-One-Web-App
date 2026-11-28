"""All the settings in one place."""

# Chat model. Must support tool calling.
# gpt-4o-mini is deprecated (shutdown 14 Jan 2027): check the OpenAI docs for a current tool-calling model.
MODEL = "gpt-4o-mini"

# Optional settings. None means "do not send this parameter".
# Some newer models need different settings with Chat Completions tool calling. At the time of writing,
# the docs say gpt-6-luna supports it only with reasoning_effort="none". Check the docs for YOUR model.
REASONING_EFFORT = None  # for example "none" for gpt-6-luna; older models like gpt-4o-mini reject it
TEMPERATURE = 0.2  # set to None if your model rejects temperature

EMBEDDING_MODEL = "text-embedding-3-small"

# RAG settings (from Video 6)
DOCS_DIR = "docs"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 3
EMBED_CACHE_PATH = ".cache/embeddings.json"

# Memory settings (from Video 5)
MAX_TURNS = 6  # one turn = one user message + one assistant reply
MEMORY_PATH = "memory.json"

# Agent settings (from Video 7)
MAX_STEPS = 5

# Cost guards for a public app
MAX_INPUT_CHARS = 500
MAX_QUESTIONS_PER_SESSION = 25
