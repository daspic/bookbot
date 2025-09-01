# backend_app.py
import os, re, json, base64, textwrap, logging
from typing import List, Tuple, Dict, Any, Optional, Literal
from datetime import datetime
from pathlib import Path

import chromadb
from chromadb.config import Settings
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import OpenAI

# ---------- .env loader (same robust pattern) ----------
_ENV_PATHS = [Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"]
_loaded = False
for _p in _ENV_PATHS:
    if _p.exists():
        load_dotenv(dotenv_path=_p, override=True)
        _loaded = True
        break
if not _loaded:
    load_dotenv(override=True)

# ---------- Config ----------
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL_PRIMARY = "gpt-5-nano"
CHAT_MODEL_FALLBACK = "gpt-4o-mini"
TOP_K_DEFAULT = 3
MAX_OUTPUT_TOKENS = 220

IMG_MODEL = "gpt-image-1"
IMG_PROVIDER_DEFAULT = (os.getenv("IMG_PROVIDER") or "openai").lower()  # 'openai'
IMAGE_DIR = os.getenv("IMAGE_DIR", "./images")

logging.getLogger("chromadb").setLevel(logging.ERROR)
client = OpenAI()

# ---------- Profanity filter ----------
import unicodedata, re
_BAD_STEMS = ["pula","muie","pizd","coaie","cacat","rahat","dracului","fuck","shit","bitch","asshole","bastard","dick","pussy","cunt"]
_BAD_REGEX = re.compile(r"\b(?:" + "|".join(map(re.escape, _BAD_STEMS)) + r")\w*\b", re.IGNORECASE)
def _normalize_ascii(t: str) -> str:
    return unicodedata.normalize("NFKD", t).encode("ascii","ignore").decode("ascii")
def is_inappropriate(t: str) -> bool:
    return bool(_BAD_REGEX.search(_normalize_ascii(t)))

# ---------- Book summaries tool store ----------
BOOKS: Dict[str, str] = {
    "1984": "A dystopian society ruled by relentless surveillance, propaganda, and fear under Big Brother.\nWinston Smith secretly rebels, searching for truth and freedom against an oppressive regime.\nThemes: freedom, truth, propaganda, fear.",
    "The Hobbit": "Bilbo Baggins is swept into an unexpected quest with dwarves and Gandalf to reclaim their treasure from Smaug.\nOn the road he discovers courage and cleverness he never knew he had.\nThemes: friendship, adventure, coming of age, greed.",
    "Harry Potter and the Sorcerer's Stone": "An orphan learns he is a wizard and enters the magical world of Hogwarts.\nWith new friends he uncovers a dangerous plot surrounding the Philosopher’s Stone.\nThemes: friendship, magic, courage, identity.",
    "The Lord of the Rings: The Fellowship of the Ring": "A perilous quest begins to destroy a ring of absolute power that threatens Middle-earth.\nA diverse fellowship faces temptation, betrayal, and sacrifice at every step.\nThemes: sacrifice, friendship, temptation, good vs. evil.",
    "The Book Thief": "In Nazi Germany, a girl finds solace in books and in the people who love her.\nA moving tale about the power of words amid the darkness of war.\nThemes: war, courage, friendship, power of words.",
    "All the Light We Cannot See": "The lives of a blind French girl and a German boy converge during World War II.\nA lyrical story about survival, morality, and fragile hope.\nThemes: war, empathy, fate, hope.",
    "The Little Prince": "A pilot meets a little prince and learns gentle truths about love, friendship, and meaning.\nA poetic fable that questions what truly matters.\nThemes: love, friendship, innocence, purpose.",
    "The Alchemist": "A young shepherd journeys to find a treasure and discovers his personal legend instead.\nFollowing omens and his heart, he learns that the real treasure is transformation.\nThemes: destiny, self-discovery, signs, spirituality.",
    "Dune": "On the desert planet Arrakis, rival powers vie for control of the spice.\nPaul Atreides embraces a prophetic destiny among the Fremen.\nThemes: ecology, power, destiny, religion.",
    "To Kill a Mockingbird": "In the American South, Atticus Finch defends an innocent Black man, seen through Scout’s eyes.\nA powerful lesson in empathy, courage, and justice.\nThemes: racism, morality, empathy, justice.",
    "The Catcher in the Rye": "Holden Caulfield wanders New York grappling with alienation and the need for authenticity.\nA candid portrait of adolescent confusion and longing.\nThemes: alienation, identity, coming of age, authenticity.",
    "The Name of the Wind": "Kvothe recounts his life: prodigy, performer, and student at a university of magic.\nA rich blend of adventure, mystery, and music.\nThemes: knowledge, fame, magic, memory.",
    "The War of the Worlds": "A Martian invasion shatters Victorian England, exposing human vulnerability.\nA formative work of modern science fiction about survival and fear.\nThemes: invasion, survival, science, fear of the unknown.",
    "Pride and Prejudice": "Elizabeth Bennet and Mr. Darcy overcome social prejudice and personal pride.\nA witty comedy of manners about love and class.\nThemes: love, social class, prejudice, family.",
}
def get_summary_by_title(title: str) -> str:
    return BOOKS.get(title, "")

# ---------- Chroma (RAG) ----------
def ensure_chroma(path: str = "./data/chroma"):
    os.makedirs(path, exist_ok=True)
    c = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
    return c.get_or_create_collection(name="books", metadata={"hnsw:space": "cosine"})

def embed(texts: List[str]) -> List[List[float]]:
    r = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in r.data]

def retrieve(query: str, top_k: int):
    coll = ensure_chroma()
    q_emb = embed([query])[0]
    res = coll.query(query_embeddings=[q_emb], n_results=top_k, include=["documents","metadatas","distances"])
    items = []
    if res and res.get("ids"):
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res.get("distances",[[]])[0] or []
        for doc, meta, dist in zip(docs, metas, dists):
            title = meta.get("title","Unknown")
            snippet = doc.split("\n",1)[-1].strip()
            items.append({"title": title, "snippet": snippet, "distance": float(dist)})
    return items

SYSTEM_PROMPT = (
    "You are a book recommendation assistant that uses provided context (RAG). "
    "1) Read the context (list of titles and short snippets). "
    "2) Recommend ONE primary book from the context and justify in 3–5 sentences. "
    "3) Then CALL the tool get_summary_by_title with the EXACT recommended title, "
    "and append a new paragraph starting with 'Full summary:'. "
    "Optionally mention 1–2 alternatives in one short sentence at the end. "
    "Do not invent titles not present in the context."
)

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_summary_by_title",
        "description": "Return the full summary for an exact book title from the local store.",
        "parameters": {
            "type": "object",
            "properties": {"title": {"type":"string","description":"Exact book title."}},
            "required": ["title"],
            "additionalProperties": False
        }
    }
}]

def _style_desc(style: str) -> str:
    style = (style or "cover").lower()
    if style == "scene":
        return "cinematic scene illustration from the story (no recognizable copyrighted characters; no logos)."
    if style == "symbolic":
        return "abstract, symbolic poster using motifs and themes; minimalist shapes; no text or logos."
    return "clean cover concept / minimalist poster with a central emblematic object; no text or logos; not an exact copy of any published cover."

def _size_str(size_short: str) -> str:
    return {"256":"256x256","512":"512x512","1024":"1024x1024"}.get(str(size_short),"1024x1024")

def generate_img_openai(title: str, style: str, size: str) -> Optional[str]:
    prompt = (f'Create an original illustration representing the book "{title}". '
              f"Style: {_style_desc(style)} "
              "Focus on themes and mood. Avoid any text/logos or copying a published cover.")
    size_full = _size_str(size)
    result = client.images.generate(model=IMG_MODEL, prompt=prompt, size=size_full)
    b64 = result.data[0].b64_json
    img_bytes = base64.b64decode(b64)
    os.makedirs(IMAGE_DIR, exist_ok=True)
    fname = datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{title.replace(' ','_')}.png"
    path = os.path.join(IMAGE_DIR, fname)
    with open(path,"wb") as f: f.write(img_bytes)
    return path

def chat_with_tool(user_q: str, hits: List[Dict[str, Any]]) -> Tuple[str, Optional[str]]:
    ctx = "\n".join(f"- {h['title']}: {textwrap.shorten(h['snippet'], width=240, placeholder='...')}" for h in hits)
    user_msg = (f"Context (top matches from the local collection):\n{ctx}\n\n"
                f"User question: {user_q}\n"
                "Pick ONE book from the context and justify. Then call the tool with the exact recommended title.")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    def _run(model_name: str):
        return client.chat.completions.create(
            model=model_name, messages=messages, tools=TOOLS, tool_choice="auto",
            temperature=0.3, max_tokens=MAX_OUTPUT_TOKENS,
        )
    try:
        resp = _run(CHAT_MODEL_PRIMARY)
    except Exception:
        resp = _run(CHAT_MODEL_FALLBACK)

    msg = resp.choices[0].message
    tool_calls = getattr(msg, "tool_calls", None)
    chosen = None
    if tool_calls:
        for call in tool_calls:
            if call.function.name == "get_summary_by_title":
                args = json.loads(call.function.arguments or "{}")
                chosen = args.get("title","")
                summary = get_summary_by_title(chosen) or "(Full summary not found for the given title.)"
                messages.append({"role":"assistant","content": msg.content or "", "tool_calls":[call]})
                messages.append({"role":"tool","tool_call_id": call.id, "name":"get_summary_by_title", "content": summary})
        resp2 = client.chat.completions.create(
            model=(CHAT_MODEL_PRIMARY if resp.model == CHAT_MODEL_PRIMARY else CHAT_MODEL_FALLBACK),
            messages=messages, temperature=0.2, max_tokens=MAX_OUTPUT_TOKENS,
        )
        final_text = (resp2.choices[0].message.content or "").strip()
        return final_text, chosen
    return (msg.content or "").strip(), chosen

# ---------- FastAPI app ----------
app = FastAPI(title="BookBot API", version="1.0")

# CORS for Vite dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# serve images folder
os.makedirs(IMAGE_DIR, exist_ok=True)
app.mount("/images", StaticFiles(directory=IMAGE_DIR), name="images")

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=TOP_K_DEFAULT, ge=1, le=10)
    gen_image: bool = False
    img_style: Literal["cover","scene","symbolic"] = "cover"
    img_size: Literal["256","512","1024"] = "1024"
    img_provider: Literal["openai"] = IMG_PROVIDER_DEFAULT

class ChatResponse(BaseModel):
    answer: str
    title: Optional[str] = None
    image_url: Optional[str] = None
    hits: List[Dict[str, Any]] = []

@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if is_inappropriate(req.query):
        return ChatResponse(answer="Let's keep the conversation civil. Please rephrase without offensive language.", hits=[])

    hits = retrieve(req.query, top_k=req.top_k)
    answer, title = chat_with_tool(req.query, hits)

    image_url = None
    if req.gen_image and title:
        try:
            p = generate_img_openai(title, req.img_style, req.img_size)
            if p:
                image_url = f"/images/{os.path.basename(p)}"
        except Exception as e:
            # Log and continue without image
            print("[IMG] generation error:", str(e))

    return ChatResponse(answer=answer, title=title, image_url=image_url, hits=hits)
