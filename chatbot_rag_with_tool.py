#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import re
import sys
import json
import base64
import textwrap
import logging
import requests
import chromadb
import unicodedata

from datetime import datetime
from typing import List, Tuple, Dict, Any, Optional
from chromadb.config import Settings
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# ---------- Robust .env loader (CWD first, then script dir) ----------
_ENV_PATHS = [Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"]
_loaded = False
for _p in _ENV_PATHS:
    if _p.exists():
        load_dotenv(dotenv_path=_p, override=True)
        _loaded = True
        break
if not _loaded:
    load_dotenv(override=True)

# ---------- Cost-conscious config ----------
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL_PRIMARY = "gpt-5-nano"
CHAT_MODEL_FALLBACK = "gpt-4o-mini"
MAX_OUTPUT_TOKENS = 220
TOP_K = 3

# Image provider defaults (read AFTER .env is loaded)
IMG_PROVIDER = (os.getenv("IMG_PROVIDER") or "openai").lower()  # 'openai'

# STT models
STT_MODEL_PRIMARY = "gpt-4o-mini-transcribe"
STT_MODEL_FALLBACK = "whisper-1"

# ---------- Reduce Chroma noise ----------
logging.getLogger("chromadb").setLevel(logging.ERROR)

# ---------- OpenAI client ----------
client = OpenAI()

# ---------- Profanity filter (RO/EN stems; tweak as needed) ----------
_BAD_STEMS = [
    "fuck", "shit", "bitch", "asshole", "bastard",
]
_BAD_REGEX = re.compile(r"\b(?:" + "|".join(map(re.escape, _BAD_STEMS)) + r")\w*\b", re.IGNORECASE)

def _normalize_ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")

def is_inappropriate(text: str) -> bool:
    return bool(_BAD_REGEX.search(_normalize_ascii(text)))

# ---------- TTS (pyttsx3) ----------
try:
    import pyttsx3
    _TTS_AVAILABLE = True
except Exception:
    _TTS_AVAILABLE = False

def list_tts_voices():
    if not _TTS_AVAILABLE:
        print("[TTS] pyttsx3 not installed.")
        return
    eng = pyttsx3.init()
    for v in eng.getProperty("voices"):
        print(f"- id={v.id} | name={getattr(v,'name','')} | langs={getattr(v,'languages',[])}")

def _pick_tts_voice_id(engine, prefer_lang: str = "en") -> Optional[str]:
    try:
        for v in engine.getProperty("voices"):
            name = (getattr(v, "name", "") or "").lower()
            langs = [str(x).lower() for x in (getattr(v, "languages", []) or [])]
            if prefer_lang == "en" and ("english" in name or any("en" in l or "409" in l for l in langs)):
                return v.id
            if prefer_lang == "ro" and ("romanian" in name or any("ro" in l or "0418" in l for l in langs) or "roman" in name):
                return v.id
    except Exception:
        pass
    return None

def tts_say(text: str, mode: str = "off", out_dir: str = "./audio", prefer_lang: str = "en") -> Optional[str]:
    if mode == "off" or not text:
        return None
    if not _TTS_AVAILABLE:
        print("[TTS] pyttsx3 is not installed. Run: py -m pip install pyttsx3")
        return None

    engine = pyttsx3.init()
    vid = _pick_tts_voice_id(engine, prefer_lang=prefer_lang)
    if vid:
        engine.setProperty("voice", vid)
    try:
        rate = engine.getProperty("rate")
        engine.setProperty("rate", int(rate * 0.95))
    except Exception:
        pass

    saved_path = None
    if mode in ("save", "both"):
        os.makedirs(out_dir, exist_ok=True)
        fname = datetime.now().strftime("%Y%m%d-%H%M%S") + ".wav"
        saved_path = os.path.join(out_dir, fname)
        engine.save_to_file(text, saved_path)

    if mode in ("play", "both"):
        engine.say(text)

    engine.runAndWait()
    return saved_path

# ---------- STT (mic record + transcription) ----------
try:
    import sounddevice as sd
    import soundfile as sf
    _STT_REC_AVAILABLE = True
except Exception:
    _STT_REC_AVAILABLE = False

def record_wav(path: str, seconds: float = 6.0, samplerate: int = 16000):
    if not _STT_REC_AVAILABLE:
        raise RuntimeError("Recording libs missing. Install: pip install sounddevice soundfile")
    print(f"[STT] Recording {seconds:.1f}s... (speak now)")
    audio = sd.rec(int(seconds * samplerate), samplerate=samplerate, channels=1, dtype="float32")
    sd.wait()
    sf.write(path, audio, samplerate)
    print(f"[STT] Saved temp audio: {path}")

def transcribe_file(path: str, prefer_model: str = STT_MODEL_PRIMARY) -> str:
    last_err = None
    for model_name in (prefer_model, STT_MODEL_FALLBACK):
        try:
            with open(path, "rb") as f:
                tr = client.audio.transcriptions.create(
                    model=model_name,
                    file=f,
                    response_format="text",
                )
            text = getattr(tr, "text", None) or str(tr)
            if text:
                if model_name != prefer_model:
                    print(f"[STT] Fallback model used: {model_name}")
                return text.strip()
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Transcription failed: {last_err}")

# ---------- Image Generation (OpenAI or Stability) ----------
IMG_MODEL = "gpt-image-1"  # OpenAI Images API

def _style_desc(style: str) -> str:
    style = (style or "cover").lower()
    if style == "scene":
        return "cinematic scene illustration from the story (no recognizable copyrighted characters; no logos)."
    if style == "symbolic":
        return "abstract, symbolic poster using motifs and themes; minimalist shapes; no text or logos."
    return "clean cover concept / minimalist poster with a central emblematic object; no text or logos; not an exact copy of any published cover."

def _size_str(size_short: str) -> str:
    m = {"256": "256x256", "512": "512x512", "1024": "1024x1024"}
    return m.get(str(size_short), "1024x1024")

def generate_book_image_openai(title: str, style: str, size: str) -> str:
    """Generate with OpenAI Images API (requires Verified Org for gpt-image-1)."""
    prompt = (
        f'Create an original illustration representing the book "{title}". '
        f"Style: {_style_desc(style)} "
        "Focus on themes and mood. Avoid any text/logos or copying a published cover."
    )
    size_full = _size_str(size)
    result = client.images.generate(model=IMG_MODEL, prompt=prompt, size=size_full)
    b64 = result.data[0].b64_json
    img_bytes = base64.b64decode(b64)
    os.makedirs("./images", exist_ok=True)
    fname = datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{title.replace(' ', '_')}.png"
    path = os.path.join("./images", fname)
    with open(path, "wb") as f:
        f.write(img_bytes)
    return path


def generate_book_image(title: str, style: str = "cover", size: str = "1024") -> Optional[str]:
    try:
        return generate_book_image_openai(title, style, size)
    except Exception as e:
        print(f"[IMG] Generation failed (openai): {e}")
        return None

def _try_open_image(path: str):
    try:
        if os.name == "nt":
            os.startfile(path)  # Windows
        elif sys.platform == "darwin":
            os.system(f'open "{path}"')
        else:
            os.system(f'xdg-open "{path}" >/dev/null 2>&1 &')
    except Exception:
        pass

# ---------- Full book summaries (tool store) ----------
book_summaries_dict: Dict[str, str] = {
    "1984": """A dystopian society ruled by relentless surveillance, propaganda, and fear under Big Brother.
Winston Smith secretly rebels, searching for truth and freedom against an oppressive regime.
Themes: freedom, truth, propaganda, fear.""",

    "The Hobbit": """Bilbo Baggins is swept into an unexpected quest with dwarves and Gandalf to reclaim their treasure from Smaug.
On the road he discovers courage and cleverness he never knew he had.
Themes: friendship, adventure, coming of age, greed.""",

    "Harry Potter and the Sorcerer's Stone": """An orphan learns he is a wizard and enters the magical world of Hogwarts.
With new friends he uncovers a dangerous plot surrounding the Philosopher’s Stone.
Themes: friendship, magic, courage, identity.""",

    "The Lord of the Rings: The Fellowship of the Ring": """A perilous quest begins to destroy a ring of absolute power that threatens Middle-earth.
A diverse fellowship faces temptation, betrayal, and sacrifice at every step.
Themes: sacrifice, friendship, temptation, good vs. evil.""",

    "The Book Thief": """In Nazi Germany, a girl finds solace in books and in the people who love her.
A moving tale about the power of words amid the darkness of war.
Themes: war, courage, friendship, power of words.""",

    "All the Light We Cannot See": """The lives of a blind French girl and a German boy converge during World War II.
A lyrical story about survival, morality, and fragile hope.
Themes: war, empathy, fate, hope.""",

    "The Little Prince": """A pilot meets a little prince and learns gentle truths about love, friendship, and meaning.
A poetic fable that questions what truly matters.
Themes: love, friendship, innocence, purpose.""",

    "The Alchemist": """A young shepherd journeys to find a treasure and discovers his personal legend instead.
Following omens and his heart, he learns that the real treasure is transformation.
Themes: destiny, self-discovery, signs, spirituality.""",

    "Dune": """On the desert planet Arrakis, rival powers vie for control of the spice.
Paul Atreides embraces a prophetic destiny among the Fremen.
Themes: ecology, power, destiny, religion.""",

    "To Kill a Mockingbird": """In the American South, Atticus Finch defends an innocent Black man, seen through Scout’s eyes.
A powerful lesson in empathy, courage, and justice.
Themes: racism, morality, empathy, justice.""",

    "The Catcher in the Rye": """Holden Caulfield wanders New York grappling with alienation and the need for authenticity.
A candid portrait of adolescent confusion and longing.
Themes: alienation, identity, coming of age, authenticity.""",

    "The Name of the Wind": """Kvothe recounts his life: prodigy, performer, and student at a university of magic.
A rich blend of adventure, mystery, and music.
Themes: knowledge, fame, magic, memory.""",

    "The War of the Worlds": """A Martian invasion shatters Victorian England, exposing human vulnerability.
A formative work of modern science fiction about survival and fear.
Themes: invasion, survival, science, fear of the unknown.""",

    "Pride and Prejudice": """Elizabeth Bennet and Mr. Darcy overcome social prejudice and personal pride.
A witty comedy of manners about love and class.
Themes: love, social class, prejudice, family.""",
}

def get_summary_by_title(title: str) -> str:
    return book_summaries_dict.get(title, "")

# Register tool (Chat Completions function-calling)
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_summary_by_title",
        "description": "Return the full summary for an exact book title from the local store.",
        "parameters": {
            "type": "object",
            "properties": {"title": {"type": "string", "description": "Exact book title."}},
            "required": ["title"],
            "additionalProperties": False,
        },
    },
}]

SYSTEM_PROMPT = (
    "You are a book recommendation assistant that uses provided context (RAG). "
    "1) Read the context (list of titles and short snippets). "
    "2) Recommend ONE primary book from the context and justify in 3–5 sentences. "
    "3) Then CALL the tool get_summary_by_title with the EXACT recommended title, "
    "and append a new paragraph starting with 'Full summary:'. "
    "Optionally mention 1–2 alternatives in one short sentence at the end. "
    "Do not invent titles not present in the context."
)

# ---------- Chroma (retriever) ----------
def ensure_chroma(path: str = "./data/chroma"):
    os.makedirs(path, exist_ok=True)
    c = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
    return c.get_or_create_collection(name="books", metadata={"hnsw:space": "cosine"})

def embed(texts: List[str]) -> List[List[float]]:
    r = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in r.data]

def retrieve(query: str, top_k: int = TOP_K) -> List[Tuple[str, str]]:
    coll = ensure_chroma()
    q_emb = embed([query])[0]
    res = coll.query(query_embeddings=[q_emb], n_results=top_k, include=["documents", "metadatas", "distances"])
    out: List[Tuple[str, str]] = []
    if res and res.get("ids"):
        for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
            title = meta.get("title", "Unknown")
            snippet = doc.split("\n", 1)[-1].strip()
            out.append((title, snippet))
    return out

def build_user_prompt(user_q: str, hits: List[Tuple[str, str]]) -> str:
    if not hits:
        return (
            "No matches were found in the local collection.\n\n"
            f"User question: {user_q}\n"
            "Provide a general recommendation and mention the local base is limited."
        )
    bullets = "\n".join(f"- {t}: {textwrap.shorten(s, width=240, placeholder='...')}" for t, s in hits)
    return (
        f"Context (top matches from the local collection):\n{bullets}\n\n"
        f"User question: {user_q}\n"
        "Pick ONE book from the context and justify. Then call the tool with the exact recommended title."
    )

# ---------- Chat + tool loop ----------
def chat_with_tool(user_q: str, hits: List[Tuple[str, str]]) -> Tuple[str, Optional[str]]:
    """
    Returns (final_answer_text, chosen_title) where chosen_title is the exact title the model
    used when calling the tool. If no tool call happened, chosen_title is None.
    """
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(user_q, hits)},
    ]

    def _run_once(model_name: str):
        return client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.3,
            max_tokens=MAX_OUTPUT_TOKENS,
        )

    try:
        resp = _run_once(CHAT_MODEL_PRIMARY)
    except Exception:
        resp = _run_once(CHAT_MODEL_FALLBACK)

    msg = resp.choices[0].message
    tool_calls = getattr(msg, "tool_calls", None)
    chosen_title: Optional[str] = None

    if tool_calls:
        for call in tool_calls:
            fn_name = call.function.name
            args = json.loads(call.function.arguments or "{}")
            if fn_name == "get_summary_by_title":
                chosen_title = args.get("title", "")
                summary = get_summary_by_title(chosen_title) or "(Full summary not found for the given title.)"
                messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [call]})
                messages.append({"role": "tool", "tool_call_id": call.id, "name": fn_name, "content": summary})

        resp2 = client.chat.completions.create(
            model=(CHAT_MODEL_PRIMARY if resp.model == CHAT_MODEL_PRIMARY else CHAT_MODEL_FALLBACK),
            messages=messages,
            temperature=0.2,
            max_tokens=MAX_OUTPUT_TOKENS,
        )
        final_text = (resp2.choices[0].message.content or "").strip()
        return final_text, chosen_title

    return (msg.content or "").strip() or "I couldn't generate a response.", None

# ---------- CLI ----------
def main():
    print("Chatbot RAG + Tool + TTS + STT + IMG. Commands: ':tts off|play|save|both', ':tts-voice', ':stt <s>', ':img off|save|open', ':img-style cover|scene|symbolic', ':img-size 1024|512|256'. Type 'exit' to quit.")
    tts_mode = "off"       # off|play|save|both
    tts_lang = "en"        # preferred voice language for TTS selection

    img_mode = "off"       # off|save|open
    img_style = "cover"    # cover|scene|symbolic
    img_size = "1024"      # 1024|512|256

    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        # --- CLI commands ---
        if q.lower().startswith(":tts"):
            parts = q.split()
            if len(parts) == 2 and parts[1].lower() in {"off", "play", "save", "both"}:
                tts_mode = parts[1].lower()
                print(f"[TTS] mode: {tts_mode}")
            else:
                print("[TTS] usage: :tts off|play|save|both")
            continue

        if q.lower().startswith(":tts-voice"):
            list_tts_voices()
            continue

        if q.lower().startswith(":stt"):
            parts = q.split()
            seconds = 6.0
            if len(parts) == 2:
                try:
                    seconds = float(parts[1])
                except ValueError:
                    print("[STT] usage: :stt <seconds>")
                    continue
            try:
                record_wav("./_tmp_voice.wav", seconds=seconds, samplerate=16000)
                transcribed = transcribe_file("./_tmp_voice.wav", prefer_model=STT_MODEL_PRIMARY)
                print(f"[STT] You said: {transcribed}")
                q = transcribed  # fall through as normal user text
            finally:
                try:
                    if os.path.exists("./_tmp_voice.wav"):
                        os.remove("./_tmp_voice.wav")
                except Exception:
                    pass
            # do not continue; process as normal text

        if q.lower().startswith(":img "):
            parts = q.split()
            if len(parts) == 2 and parts[1].lower() in {"off", "save", "open"}:
                img_mode = parts[1].lower()
                print(f"[IMG] mode: {img_mode}")
            else:
                print("[IMG] usage: :img off|save|open")
            continue

        if q.lower().startswith(":img-style"):
            parts = q.split()
            if len(parts) == 2 and parts[1].lower() in {"cover", "scene", "symbolic"}:
                img_style = parts[1].lower()
                print(f"[IMG] style: {img_style}")
            else:
                print("[IMG] usage: :img-style cover|scene|symbolic")
            continue

        if q.lower().startswith(":img-size"):
            parts = q.split()
            if len(parts) == 2 and parts[1] in {"1024", "512", "256"}:
                img_size = parts[1]
                print(f"[IMG] size: {img_size}")
            else:
                print("[IMG] usage: :img-size 1024|512|256")
            continue

        # Profanity filter: block before RAG/LLM
        if is_inappropriate(q):
            print("\nAssistant: Let's keep the conversation civil. Please rephrase without offensive language.")
            continue

        hits = retrieve(q, top_k=TOP_K)
        answer_text, chosen_title = chat_with_tool(q, hits)
        print("\nAssistant:\n", answer_text)

        # TTS
        saved_audio = tts_say(answer_text, mode=tts_mode, prefer_lang=tts_lang)
        if saved_audio:
            print(f"[TTS] Audio saved: {saved_audio}")

        # Image Generation (only if we know the exact title from the tool call)
        if img_mode != "off" and chosen_title:
            # OpenAI-only image generation
            img_path = generate_book_image(chosen_title, style=img_style, size=img_size)
            if img_path:
                print(f"[IMG] Image saved: {img_path}")
                if img_mode == "open":
                    _try_open_image(img_path)


if __name__ == "__main__":
    main()
