# BookBot — RAG + GPT + OpenAI Images

Book recommendation bot with:
- RAG via ChromaDB
- LLM: gpt-5-nano (fallback gpt-4o-mini)
- Function/tool: get_summary_by_title(title) (local dictionary)
- Images: OpenAI gpt-image-1
- UI TTS (built-in): browser Speech Synthesis (Speak toggle)
- Optional STT: client-side dictation (Web Speech)
- FastAPI backend + React (Vite) frontend

## Prerequisites
.env in project root: OPENAI_API_KEY=sk-***
- Docker (compose) or
- Python 3.11+ (backend local) and Node.js 20+ (UI local)

## Quick start
### A) Docker (UI + API)
- docker compose build
- docker compose up -d
- UI: http://localhost:5173

Ingest (one-time, or after editing book_summaries.md):
- docker compose exec backend python rag_ingest_and_search.py --ingest book_summaries.md

### B) Local dev (fast while editing UI)
#### Backend
- uvicorn backend_app:app --reload --port 8000
#### UI
- cd bookbot-ui
- npm install
- npm run dev
- open http://localhost:5173
#### Ingest
- python rag_ingest_and_search.py --ingest book_summaries.md

Tip: Don’t run Docker UI on 5173 while using Vite dev (they’ll clash). If needed, docker compose stop ui.

## How to use

In the UI, ask: “I want a book about friendship and magic”, “War stories?”, etc.
(Optional) Generate image → choose style (cover/scene/symbolic) & size (256/512/1024).
You’ll get an answer, optional image, and a compact Top matches table.

## Profanity filter 
- is enforced in the backend before any LLM/image call.

## Text-to-Speech (TTS)
- The UI has a Speak checkbox (uses browser Speech Synthesis).
- Check Speak → responses are read aloud. Click Stop to cancel.

## Speech-to-Text (STT)
- Works in Chrome/Edge via Web Speech API.
- Click 🎙️ Dictate, allow mic, speak, click again to stop. Transcribed text is appended into the text area.

## Useful commands
### Docker
- docker compose build
- docker compose up -d
- docker compose logs -f backend
- docker compose exec backend python rag_ingest_and_search.py --ingest book_summaries.md
- docker compose down

### Local
- python rag_ingest_and_search.py --ingest book_summaries.md
- uvicorn backend_app:app --reload --port 8000
- cd bookbot-ui && npm install && npm run dev

## Environment
- OPENAI_API_KEY=sk-***

## Development history
### rag_ingest_and_search.py
- Purpose: Utilities for the vector store.
- Main functions:
  - Ingest book_summaries.md → creates/updates a ChromaDB collection (./data/chroma) using OpenAI embeddings (text-embedding-3-small).
  - Search (debug) → quick semantic search to see top matches in the store.
  - When to use it: once at the start (and any time the book_summaries.md is updated).

### CLI bots (chatbot_rag_cli.py (older/simple CLI bot), chatbot_rag_with_tool.py)
- Replaced by FastAPI + React UI.
- can be used as a standalone terminal bot (after .env + ingest).
- The CLI had TTS/STT toys (:stt, pyttsx3)
- python chatbot_rag_with_tool.py
  - :tts off|play|save|both      # offline TTS via pyttsx3
  - :tts-voice                   # list local voices
  - :stt <seconds>               # record & transcribe via OpenAI audio
  - :img off|save|open           # image output mode
  - :img-provider openai|stability
  - :img-style cover|scene|symbolic
  - :img-size 1024|512|256
  - :env                         # show .env load + Stability key presence
  - exit                         # quit