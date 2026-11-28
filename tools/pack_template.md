# GENERATIVE AI MASTERCLASS 2026 — VIDEO 8

## Video Title
**Build a Full AI Assistant App: Memory + RAG + Agents in One Web App | Generative AI Masterclass 2026**

### Playlist
Generative AI Masterclass 2026 (Video 8)

### Target Duration
18–19 minutes (hard cap 20:00). The script below runs to about 18:45.

### Tone and look
Same calm teacher voice: accurate, no hype, beginner friendly. Dark visuals with blue and purple accents. Language is en-IN, and examples use ₹. About 20% diagrams, 80% code, browser and terminal.

### What we build
A StudyNest support assistant, as a Streamlit web app. It remembers recent turns (Video 5), answers policy questions from real documents with sources (Video 6), and uses tools the model can request: `get_order_status`, `calculate` and `search_docs` (Video 7). A sidebar shows which tools were called. We finish by deploying it free on Streamlit Community Cloud, and the security rules for a public app.

### Spine
**Question → Memory (last 6 turns) → Agent decides → Tool call → Our code runs it (search_docs = real retrieval) → Answer + sources → Shown in the chat UI**

### Code in this video
Everything on screen is the tested code in the `video8-app` folder (GitHub link in the description). The folder holds `app.py`, `agent_core.py`, `rag.py`, `memory.py`, `config.py`, three sample files in `docs/`, `requirements.txt`, `.gitignore` and a README.

---

# CHAPTERS
```text
00:00 Hook: One App, Three Skills
00:45 Quick Recap: Videos 5, 6 and 7
01:45 The Plan and Project Setup
02:45 Settings and Sample Documents
03:45 Step 1: rag.py (Chunks, Cached Embeddings, Retrieve)
06:00 Step 2: memory.py
06:50 Step 3: The Tools and Real search_docs
09:00 Step 4: The Agent Loop
10:30 Step 5: The Streamlit App (Key, State, Sidebar)
12:00 Step 6: Chat Flow and Why No Streaming
13:45 Run It and Test It
15:00 Deploy Free on Streamlit Community Cloud
16:30 Security for a Public App
17:45 Recap and What's Next
```

---

# SCENE 1 — HOOK (00:00–00:45)

### VISUAL
Screen recording of the finished app in a dark theme. The user types "What is the refund window for annual plans?" A spinner shows, then the answer appears with a small line "Retrieved from: policies.txt". In the sidebar, a code box appears: `search_docs({'query': 'refund window annual plans'})`.

Then the user types "Where is order 1042, and how many days until it arrives?" The sidebar adds `get_order_status(...)`.

Title card: **ONE APP · MEMORY + RAG + AGENTS**

### VOICEOVER
Over the last three videos we built three separate things: a chatbot with memory, a chatbot that reads your documents, and an agent that can use tools.

Today we put all three into one real web app. You type a question. The app remembers the conversation, searches your documents, calls tools when it needs them, and shows you which tools it used.

And at the end, we'll put it online for free, so you can share a link. This is Video 8.

> **Production note:** Record this demo last, with your real API key, and use the real answers on screen. The wording will differ from run to run.

---

# SCENE 2 — QUICK RECAP: VIDEOS 5, 6 AND 7 (00:45–01:45)

### VISUAL
Three cards sliding in, left to right:
```text
VIDEO 5  Memory       keep the last few turns, save to memory.json
VIDEO 6  RAG          chunk → embed → retrieve → answer from context
VIDEO 7  Agent        the model requests a tool, our code runs it, loop
```
Then one arrow joining them into a single box: **ONE APP**

### VOICEOVER
Quick recap, so everyone is on the same page.

In Video 5, memory meant sending the recent messages back to the model each time, and trimming the old ones.

In Video 6, RAG meant splitting documents into chunks, turning them into embeddings, finding the closest chunks to a question, and answering from those. RAG reduces made-up answers. It doesn't remove them completely.

In Video 7, we learned that the model never runs a tool. It requests one, and our code runs it. An agent is just that, in a loop.

Today's one new idea is connecting them. The search tool in our agent will do real retrieval from Video 6, and the whole thing sits behind a chat window.

---

# SCENE 3 — THE PLAN AND PROJECT SETUP (01:45–02:45)

### VISUAL
Folder tree, appearing line by line:
```text
video8-app/
├── app.py            the Streamlit web page
├── agent_core.py     tools + agent loop   (Video 7)
├── rag.py            chunk, embed, retrieve (Video 6)
├── memory.py         trim + save history  (Video 5)
├── config.py         every setting in one place
├── docs/             policies.txt, shipping.txt, account.txt
├── requirements.txt
└── .gitignore
```
Then the terminal:
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."   # blur this on screen
```
@@FILE requirements.txt@@

### VOICEOVER
We'll split the code into small files, so each file matches one earlier video. That keeps every file short, and easy to follow.

Make a virtual environment and install three libraries: Streamlit for the web page, the OpenAI library, and numpy for the vector maths.

Set your API key as an environment variable. Never type it into your code. Later, we'll store it in Streamlit's secrets instead.

> **Production note:** Blur the API key on screen, and say once that it must never be pasted into code or pushed to GitHub.

---

# SCENE 4 — SETTINGS AND SAMPLE DOCUMENTS (02:45–03:45)

### VISUAL
@@FILE config.py@@
Then `docs/policies.txt` on screen, with the refund lines highlighted:
@@FILE docs/policies.txt 1 6@@

### VOICEOVER
First, config.py. Every setting lives here, so you change things in one place.

Look at the MODEL line. It says gpt-4o-mini, which OpenAI has marked as deprecated, with a shutdown date of 14 January 2027. So before you build this for real, check the OpenAI docs for a current model that supports tool calling. A newer model may need different settings. For example, some need the Responses API for tools, and the comments here explain the two optional settings you might need to change.

Below that are the RAG settings from Video 6, the memory settings from Video 5, and the agent's maximum of five steps from Video 7.

Our documents are three small text files for a made-up company called StudyNest. Notice the refund rule: thirty days for monthly plans, forty-five for annual plans. Hold on to that, because we'll test with it.

> **Production note:** Keep the model discussion short and calm. Do not name a specific replacement model on camera unless you have just checked the docs, because model names change.

---

# SCENE 5 — STEP 1: RAG.PY (03:45–06:00)

### VISUAL
Chunking first, with a diagram of two overlapping boxes labelled "500 characters" and "100 overlap":
@@FILE rag.py 18 42@@
Then the cache and the index:
@@FILE rag.py 45 79@@
Then retrieval:
@@FILE rag.py 82 95@@

### VOICEOVER
Step one is rag.py, which is Video 6 packaged as a module.

chunk_text cuts a document into pieces of five hundred characters, and each piece repeats the last hundred characters of the one before. That way a sentence cut at the edge still appears whole in one chunk. load_chunks reads every text file and remembers which file each chunk came from. We need that for sources.

Now the new part. Embedding every chunk costs an API call, and we don't want to repeat that every time the app restarts. So build_index saves each vector in a cache file. The key is a hash of the model name and the chunk text. If the text hasn't changed, we reuse the saved vector. If you edit one document, only the new chunks get embedded. If the cache file is damaged, we just rebuild it.

Then we normalise every vector once. That means cosine similarity later is just a dot product.

retrieve embeds the question, scores every chunk, and returns the top three, each with its file name and score.

> **Production note:** Show the diagram of overlapping chunks for about 5 seconds, then go to the code. When you reach the cache, run the app twice later and show that the second start is instant (Scene 11).

---

# SCENE 6 — STEP 2: MEMORY.PY (06:00–06:50)

### VISUAL
@@FILE memory.py@@

### VOICEOVER
Step two is memory.py, which is Video 5.

trim_history keeps only the last six turns. A turn is one question and one answer, so that's twelve messages. It also makes sure the history never starts halfway through a turn.

load_memory and save_memory read and write a JSON file. When we load, we only keep well-formed user and assistant messages, in case someone edited the file by hand.

Why only six turns? Every message you send costs tokens, and the context window is limited. This is a simple, cheap kind of memory. It forgets older things on purpose.

---

# SCENE 7 — STEP 3: THE TOOLS AND REAL SEARCH_DOCS (06:50–09:00)

### VISUAL
Imports, the fake orders, and the calculator:
@@FILE agent_core.py 1 38@@
Then the one tool that changed since Video 7:
@@FILE agent_core.py 40 45@@
Then the spec for search_docs:
@@FILE agent_core.py 83 99@@
Callout: **calculate: new in this video, `**` is blocked**

### VOICEOVER
Step three is agent_core.py. The orders and the calculator are the same as Video 7, with one fix I'll explain in a moment.

The big change is search_docs. In Video 7 it returned a hard-coded sentence. Now it calls retrieve from Video 6, and returns the top chunks with their file names. When the model asks for search_docs, our code runs real retrieval, and the model gets real text to answer from.

Notice that search_docs takes a client and an index. The model never sees those, and it can't choose them. Only the query comes from the model. Our code adds the rest.

Now the fix. While testing this, I found that the calculator could freeze the app. If the model sends two stars, which is Python's power operator, and a huge number, Python tries to compute an enormous result. So we reject powers. This is why we test tools even when they look simple.

The calculator still uses a restricted eval, which is fine for a demo. For a real product, use a proper expression parser.

> **Production note:** If you reuse the Video 7 code on camera, add the same `**` check there too. If you already published Video 7, mention this fix in a pinned comment on that video.

---

# SCENE 8 — STEP 4: THE AGENT LOOP (09:00–10:30)

### VISUAL
Spine diagram highlights step by step as the voiceover goes. Then the code:
@@FILE agent_core.py 102 110@@
@@FILE agent_core.py 113 137@@
@@FILE agent_core.py 140 189@@

### VOICEOVER
The system prompt now carries the RAG rules from Video 6. For policy questions, call search_docs and answer only from what it returns. Cite the file name in square brackets. If the documents don't have the answer, say you don't know.

run_tool is where our code runs the tool. It reads the name and arguments the model sent, and handles bad input safely. Bad JSON, an unknown tool, or wrong arguments all return an error message, not a crash. That error goes back to the model, and the prompt tells it to report the problem, not guess.

run_agent is the loop from Video 7, with two differences. First, it starts with the recent history from memory. Second, it collects a log of the tools called, and the source files that retrieval returned, so the web page can show them.

The loop runs at most five times. If the model keeps asking for tools, we stop with a polite message.

And one more thing: the optional settings. model_settings only sends temperature and reasoning effort if they're set. That makes it easy to change models later.

---

# SCENE 9 — STEP 5: THE STREAMLIT APP, PART 1 (10:30–12:00)

### VISUAL
Diagram first:
```text
Every click or message → Streamlit re-runs app.py from top to bottom
st.session_state       → the only thing that survives between runs
```
Then the code:
@@FILE app.py 1 62@@

### VOICEOVER
Now the web page. One idea about Streamlit makes everything else easy. Every time you interact with the page, Streamlit runs the whole script again from top to bottom. The only thing that survives between runs is session_state. So that's where our chat history lives.

At the top, get_api_key reads the key from the environment first, then from Streamlit secrets. If neither exists, we show an error and stop. The key is never in the code.

get_index is wrapped in cache_resource, which means Streamlit builds the index once and reuses it across reruns. And underneath, the embeddings are cached in a file too.

The sidebar has a checkbox to save the chat to memory.json, which is off by default, and I'll explain why in the security section. There's a Clear chat button, and a place for the tool list.

Notice that we create the tool box early, but fill it at the very end. That way, it includes the tools from the question we're handling right now.

> **Production note:** Keep the "script reruns" diagram on screen for a full 10 seconds. It is the idea beginners most often miss.

---

# SCENE 10 — STEP 6: CHAT FLOW AND WHY NO STREAMING (12:00–13:45)

### VISUAL
@@FILE app.py 63 127@@
Callout box, shown when the voiceover reaches the streaming point:
```text
Why a spinner and not streaming?
• Agent loop = several model calls
• Early calls are tool requests, not text
• Tool arguments arrive in small pieces
• Streaming ONLY the final answer = extra code
→ Kept simple: spinner now, streaming as an upgrade
```

### VOICEOVER
Here's the chat part. First we draw the earlier messages with chat_message. Then chat_input gives us the box at the bottom. We limit the message length, and we disable the box once a session reaches its question limit. That protects your API bill a little. I'll come back to that.

When a question arrives, we build the history, trimmed to six turns, and strip it down to just role and content. The model never sees our source lists. Then we call run_agent inside a spinner.

You may be asking: why not stream the answer word by word? With a plain chatbot, that's easy. With an agent, it's harder. The agent makes several calls. The early ones are tool requests, and their arguments arrive in small pieces. To stream, we'd have to handle both kinds of streamed message. That's a good upgrade, but it would bury today's main idea. So we show a spinner.

If the AI service returns an error, we show it, and we don't save that turn. On success, we save the messages, and add the tool calls to the log. And finally the sidebar shows the tools called, newest first.

---

# SCENE 11 — RUN IT AND TEST IT (13:45–15:00)

### VISUAL
Terminal:
```bash
streamlit run app.py
```
Browser opens. Run these questions live, one by one:
```text
1. What is the refund window for annual plans?
2. What about monthly plans?              ← tests memory
3. Where is order 1042?
4. Where is order 1042, and how many days until it arrives?
5. What is 18% GST on 4999?
6. What is the capital of France?         ← not in the documents
```
After each one, point at the sidebar tool list and the "Retrieved from" line. Then press **Clear chat**.

Finally, stop the app, start it again, and show the second start is fast, with the `.cache/embeddings.json` file visible in the folder.

### VOICEOVER
Let's run it with `streamlit run app.py`.

First, the refund window for annual plans. Look at the sidebar: the model asked for search_docs, and our code ran it. The answer cites policies.txt.

Now "what about monthly plans?" It doesn't say "annual" or "refund" at all, but it understands, because of memory.

Order 1042 uses get_order_status. Now a harder one: the order and the days until it arrives. The agent can use more than one tool, or loop, to answer.

For GST, it uses the calculator, so the maths is exact.

And now a question that isn't in the documents. A good answer says it doesn't know. RAG reduces made-up answers, but it doesn't remove them. So always test with questions your documents can't answer.

Clear chat resets everything. And if we restart the app, notice it starts fast, because the embeddings come from the cache file.

> **Production note:** These exact answers were not checked against the live API (only mocked tests were run). Record the real answers, and edit this voiceover to match. If the model gives a weak answer to question 6, show it honestly, and say why testing matters. That leads into Video 9.

---

# SCENE 12 — DEPLOY FREE ON STREAMLIT COMMUNITY CLOUD (15:00–16:30)

### VISUAL
Step list on screen, with each step shown in the real browser:
```text
1. Push the folder to a GitHub repo
2. share.streamlit.io → Create app → "Yup, I have an app"
3. Pick repo, branch, and file path: app.py
4. Advanced settings → choose Python version → paste Secrets
5. Save → Deploy
```
Secrets box (blur the real key):
```toml
OPENAI_API_KEY = "sk-..."
```
Then show `.gitignore` containing `.streamlit/secrets.toml`, `.cache/` and `memory.json`.

@@FILE .gitignore@@

### VOICEOVER
Now let's put it online. Streamlit Community Cloud can host the app free, straight from a GitHub repository.

First, push your folder to GitHub. Make sure your .gitignore is in place, so your secrets file never gets uploaded.

Then go to share.streamlit.io and click Create app. Choose "Yup, I have an app". Pick your repository, the branch, and the file path, which is app.py. Streamlit finds your requirements.txt in the repository root, and installs what's listed.

Now click Advanced settings. You can choose the Python version here. The default is 3.12. And there's a box called Secrets. Paste in one line: OPENAI_API_KEY equals your key, in quotes. That's the same format as a local secrets.toml file. Save, and deploy. It takes a few minutes the first time.

A good thing to know: your app takes its permissions from the repository. A public repository gives you a public app. You can also make it private, and invite specific people by email.

If you need to change the key later, you can edit the secrets in the app settings. You don't need to touch the code.

> **Production note:** Check the button labels in the live UI before recording, because the interface changes. Stream the deployment on a throwaway app, and blur or rotate the key afterwards. Streamlit's docs also say that each community workspace can only have one private app at a time.

---

# SCENE 13 — SECURITY FOR A PUBLIC APP (16:30–17:45)

### VISUAL
```text
Public app checklist
• Key lives in Secrets / env vars, never in code or GitHub
• Every visitor spends YOUR API credit
• Set a spending limit in your OpenAI project
• Limit message length + questions per session (a speed bump, not real rate limiting)
• Consider a private app or invite-only viewers
• memory.json off on public apps: everyone shares one file
• Don't put private documents in docs/
• calculate uses a restricted eval: fine for a demo, not for production
```
Highlight in `config.py`: `MAX_INPUT_CHARS = 500` and `MAX_QUESTIONS_PER_SESSION = 25`.

### VOICEOVER
A public app has risks that a local app doesn't. Let's go through them.

First, your key. It lives in Secrets or environment variables. If it ever lands in a GitHub repository, assume it's stolen, and replace it.

Second, cost. Every visitor spends your API credit. So set a spending limit in your OpenAI project settings. This is the most important protection.

Third, rate limiting. Our app limits the message length, and the number of questions per session. But be honest about what that is. A visitor can refresh the page and start again. Real rate limiting needs a server-side check, or a login. For a demo, the simplest protection is a spending limit, or making the app private.

Fourth, memory.json. If it's on, every visitor reads and writes the same file. So leave it off on a public app.

Fifth, your documents. They're sent to OpenAI to create embeddings and answers. Don't put anything private in there.

And the last one, the calculator's restricted eval. It's okay for this demo, but a real product should use a proper expression parser.

> **Production note:** Say "check your provider's current settings page" for the spending limit. Don't show exact dashboard clicks, since they change.

---

# SCENE 14 — RECAP AND WHAT'S NEXT (17:45–18:45)

### VISUAL
Spine diagram, then the roadmap with 01–08 ticked:
```text
VIDEO 8 ✓  Build a Full AI Assistant App
VIDEO 9 →  How to Test and Evaluate AI Apps
```
Teaser: a short clip of question 6 (the one not in the documents) with a question mark over it.

### VOICEOVER
Quick recap. One app, three skills: memory from Video 5, retrieval from Video 6, and tool calling from Video 7. The model requests tools, and our code runs them. RAG reduces made-up answers, but doesn't remove them. And a public app needs a spending limit, a safe key, and some honest limits.

Now, a question. How do you know your app is actually good? Trying six questions by hand isn't enough. A demo that works once is not the same as an app you can trust.

That's Video 9: how to test and evaluate AI apps. We'll build a small set of test questions, measure the answers, and catch hallucinations. Subscribe, and save the playlist. See you there.

### END SCREEN
**WATCH NEXT: VIDEO 9** · **PLAYLIST** · **SUBSCRIBE**

---

# THUMBNAIL
**ONE AI APP**
Small text: **MEMORY + RAG + AGENTS**
A glowing chat window in the centre, with three icons feeding into it: a clock or brain (memory), a document stack (RAG), a wrench (tools). A "LIVE" or globe badge to hint at deployment. Presenter on the right. Dark background, blue and purple glow.

---

# YOUTUBE DESCRIPTION (PASTE-READY)
Build a complete AI assistant web app in Python. In Video 8 of the Generative AI Masterclass 2026, we combine chat memory (Video 5), RAG over your own documents (Video 6), and a tool-calling agent (Video 7) into one Streamlit app. It shows which tools were called, cites its sources, caches embeddings, and we deploy it free on Streamlit Community Cloud. We finish with the security rules for a public AI app.

⏱ Chapters
00:00 Hook: One App, Three Skills
00:45 Quick Recap: Videos 5, 6 and 7
01:45 The Plan and Project Setup
02:45 Settings and Sample Documents
03:45 Step 1: rag.py (Chunks, Cached Embeddings, Retrieve)
06:00 Step 2: memory.py
06:50 Step 3: The Tools and Real search_docs
09:00 Step 4: The Agent Loop
10:30 Step 5: The Streamlit App (Key, State, Sidebar)
12:00 Step 6: Chat Flow and Why No Streaming
13:45 Run It and Test It
15:00 Deploy Free on Streamlit Community Cloud
16:30 Security for a Public App
17:45 Recap and What's Next

💻 Full code: [add GitHub link]
🌐 Live demo app: [add link]
📌 Playlist: Generative AI Masterclass 2026
📹 Video 5: Build a Chat App with Memory: [add link]
📹 Video 6: Build a RAG Chatbot: [add link]
📹 Video 7: AI Agents & Tool Calling: [add link]

⚠️ Note: the code uses gpt-4o-mini, which OpenAI lists as deprecated with a shutdown date of 14 Jan 2027. Check the OpenAI docs for a current model that supports tool calling, and change the MODEL line in config.py. The README explains the settings.

#StreamlitApp #AIAgents #RAG #GenerativeAI #Python #LLM #BuildWithAI

**Tags:** build ai app python, streamlit ai chatbot, streamlit openai tutorial, rag chatbot streamlit, ai agent web app, tool calling python, chatbot with memory python, deploy streamlit app free, streamlit community cloud, generative ai masterclass, ai app 2026

**Pinned comment:** Video 8 of the Generative AI Masterclass 2026. What would you put in your own docs/ folder: a FAQ, notes, or a product manual? Tell me below. Next up is Video 9: how to test and evaluate AI apps.

---

# PRODUCTION NOTES
- **Test status (be honest on camera and in the description if asked):** the code was tested with mocks only. There was no live OpenAI API run. Tests cover the tools, chunking, the embedding cache, retrieval (with deterministic fake embeddings), the agent loop (with real `openai` SDK objects), the Streamlit app (headless, with Streamlit's `AppTest`), the real SDK over HTTP against a small local fake server, and a real browser run of the live Streamlit server against that fake server. All 37 tests passed. These tests prove the code wiring works. They do not prove the answer quality from the real model or real embeddings.
- **Before recording:** run the app with your real key, try the six demo questions, and update the Scene 11 voiceover to match the real answers. Check that the refund question retrieves the right chunk. If it does not, tell me and we can adjust the chunk size or documents.
- **Model:** the provider's docs list `gpt-4o-mini` as deprecated, shutting down on 14 Jan 2027, with `gpt-6-luna` as the recommended replacement. Do not assume the code works unchanged with a newer model. At the time of checking, the docs say `gpt-6-luna` supports tool calling in Chat Completions only with `reasoning_effort` set to `none`, and that the newest GPT-6.2 models need the Responses API for tool calling. The code has `REASONING_EFFORT` and `TEMPERATURE` settings in `config.py` for this. Whether `gpt-6-luna` accepts `temperature` was not confirmed, so test it, and set `TEMPERATURE = None` if it is rejected. Re-check the docs on the day you record.
- **Deployment steps:** taken from the current Streamlit Community Cloud docs (Create app, "Yup, I have an app", Advanced settings for Python version and Secrets). The exact button labels in the live interface were not checked in a browser. The default Python version is 3.12 per the docs.
- **Security:** blur the API key, rotate any key that appears on screen, and set a spending limit before you share the live URL. The question limit is per session and can be bypassed by refreshing.
- **Streaming:** left out on purpose (spinner instead). If viewers ask, it is a good community-vote topic or a short follow-up.
- **Video 7 fix:** the `calculate` tool in Video 7's `agent.py` has the same `**` freeze bug (for example `9**9**9`). Add `or "**" in expression` to its length check before you publish, or mention the fix.
- **Accuracy language:** "the model requests a tool, your code runs it", "RAG reduces made-up answers, it doesn't eliminate them", "mocked tests prove wiring, not quality".
- **Trim option if over 20:00:** cut the Scene 13 voiceover to the first three points (key, cost, rate limiting), and leave the rest on the on-screen checklist.
