#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import textwrap
from typing import List, Tuple

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from openai import OpenAI
import logging

# ascunde zgomotul de la Chroma
logging.getLogger("chromadb").setLevel(logging.ERROR)

# ---------- Config ----------
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL  = "gpt-5-nano"      # fallback: "gpt-4o-mini"
MAX_OUTPUT_TOKENS = 220
TOP_K = 3

# ---------- Setup ----------
load_dotenv(override=True)
client = OpenAI()

def ensure_chroma(path: str = "./data/chroma"):
    os.makedirs(path, exist_ok=True)
    c = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
    coll = c.get_or_create_collection(name="books", metadata={"hnsw:space": "cosine"})
    return coll

def embed(texts: List[str]) -> List[List[float]]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]

def retrieve(query: str, top_k: int = TOP_K) -> List[Tuple[str, str]]:
    coll = ensure_chroma()
    q_emb = embed([query])[0]
    res = coll.query(query_embeddings=[q_emb], n_results=top_k,
                     include=["documents", "metadatas", "distances"])
    out: List[Tuple[str, str]] = []
    if res and res.get("ids"):
        for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
            title = meta.get("title", "Unknown")
            snippet = doc.split("\n", 1)[-1].strip()
            out.append((title, snippet))
    return out

SYSTEM_PROMPT = (
    "Ești un asistent care recomandă cărți pe baza contextului (RAG). "
    "Răspunde în română, scurt (4–6 fraze). "
    "Indică titlul clar și de ce se potrivește. "
    "Dacă ai 1–2 alternative bune, menționează-le într-o frază."
)

def answer(user_q: str, hits: List[Tuple[str, str]]) -> str:
    if not hits:
        ctx = "Nu am găsit potriviri în colecția locală."
    else:
        bullets = "\n".join(f"- {t}: {textwrap.shorten(s, width=240, placeholder='...')}" for t, s in hits)
        ctx = f"Context:\n{bullets}"

    prompt = (
        f"{ctx}\n\n"
        f"Întrebare: {user_q}\n\n"
        "Instrucțiune: Alege o carte din context și justifică succint. "
        "Nu inventa titluri care nu apar în context."
    )
    try:
        resp = client.responses.create(
            model=CHAT_MODEL,
            input=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_output_tokens=MAX_OUTPUT_TOKENS,
            temperature=0.3,
        )
        return getattr(resp, "output_text", "").strip() or str(resp)
    except Exception as e:
        # fallback rapid la gpt-4o-mini dacă 'gpt-5-nano' nu e disponibil
        if "gpt-5-nano" in CHAT_MODEL:
            try:
                resp = client.responses.create(
                    model="gpt-4o-mini",
                    input=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                    temperature=0.3,
                )
                return getattr(resp, "output_text", "").strip() or str(resp)
            except Exception as e2:
                return f"[Eroare LLM] {e2}"
        return f"[Eroare LLM] {e}"

def main():
    print("Chatbot RAG (OpenAI + Chroma). Scrie 'exit' ca să închizi.")
    while True:
        try:
            q = input("\nTu: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nLa revedere!")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            print("La revedere!")
            break

        hits = retrieve(q, top_k=TOP_K)
        txt = answer(q, hits)
        print("\nAsistent:", txt)

if __name__ == "__main__":
    main()
