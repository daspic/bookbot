#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import re
import argparse
from typing import List, Dict, Tuple

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv

from openai import OpenAI

# --------------------------
# Helpers
# --------------------------
def parse_markdown_summaries(md_text: str):
    pattern = r"^##\s*Title:\s*(.+?)\s*\n(.*?)(?=\n##\s*Title:|\Z)"
    matches = re.findall(pattern, md_text.strip(), flags=re.DOTALL | re.MULTILINE)
    results = []
    for title, summary in matches:
        title = title.strip()
        summary = summary.strip()
        if title and summary:
            results.append({"title": title, "summary": summary})
    return results

def embed_texts(texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
    """
    Uses OpenAI to embed a list of texts. Returns a list of embedding vectors.
    """
    client = OpenAI()
    resp = client.embeddings.create(model=model, input=texts)
    return [d.embedding for d in resp.data]

def ensure_chroma(path: str = "./data/chroma"):
    os.makedirs(path, exist_ok=True)
    client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
    coll = client.get_or_create_collection(
        name="books",
        metadata={"hnsw:space": "cosine"}  # cosine similarity works well for OpenAI embeddings
    )
    return client, coll

def ingest_markdown(md_path: str, model: str = "text-embedding-3-small") -> int:
    with open(md_path, "r", encoding="utf-8") as f:
        md_text = f.read()
    items = parse_markdown_summaries(md_text)
    if not items:
        raise ValueError("Nu am găsit niciun bloc '## Title: ...' în fișier.")

    # Prepare payloads
    ids = []
    docs = []
    metas = []
    for i, it in enumerate(items):
        ids.append(f"book-{i+1}")
        docs.append(f"{it['title']}\n\n{it['summary']}")
        metas.append({"title": it["title"]})

    # Compute embeddings once at ingest
    embs = embed_texts(docs, model=model)

    # Store in Chroma
    _, coll = ensure_chroma()
    # Clear any existing docs with the same IDs to keep it idempotent-ish
    try:
        coll.delete(ids=ids)
    except Exception:
        pass

    coll.add(ids=ids, documents=docs, embeddings=embs, metadatas=metas)
    return len(items)

def search_books(query: str, top_k: int = 3, model: str = "text-embedding-3-small") -> List[Tuple[str, str, float]]:
    """
    Semantic search over titles+summaries.
    Returns list of (title, snippet, distance) sorted by similarity (lower distance = closer).
    """
    _, coll = ensure_chroma()
    q_emb = embed_texts([query], model=model)[0]
    res = coll.query(query_embeddings=[q_emb], n_results=top_k, include=["documents", "metadatas", "distances"])

    matches = []
    if res and res.get("ids"):
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            title = meta.get("title", "Unknown")
            snippet = doc.split("\n", 1)[-1][:300] + ("..." if len(doc) > 300 else "")
            matches.append((title, snippet, float(dist)))
    return matches

def main():
    load_dotenv()  # allows OPENAI_API_KEY in .env
    parser = argparse.ArgumentParser(description="Book RAG: ingest & semantic search")
    parser.add_argument("--ingest", type=str, help="Path la book_summaries.md")
    parser.add_argument("--query", type=str, help="Întrebare (temă/context) pentru căutare semantică")
    parser.add_argument("--top_k", type=int, default=3, help="Număr de rezultate")
    args = parser.parse_args()

    if args.ingest:
        count = ingest_markdown(args.ingest)
        print(f"Ingestate {count} cărți în ChromaDB.")
    if args.query:
        results = search_books(args.query, top_k=args.top_k)
        if not results:
            print("N-am găsit potriviri.")
        else:
            for rank, (title, snippet, dist) in enumerate(results, start=1):
                print(f"{rank}. {title}  (dist={dist:.4f})")
                print(f"   {snippet}\n")

if __name__ == "__main__":
    main()
