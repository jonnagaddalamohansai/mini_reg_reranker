# backend/server.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional

from .faiss_index import query_vector
from backend.fts_sqlite import fts_query
from backend.reranker import hybrid_rerank
from backend.embeddings import embed_query

import sqlite3

app = FastAPI(title="Mini RAG + Reranker")
DB = "data/chunks.db"

# Input model
class AskRequest(BaseModel):
    q: str
    k: int = 5
    mode: str = "baseline"  # "baseline" or "reranker"

# Output models
class Context(BaseModel):
    text: str
    score: float
    source: str

class AskResponse(BaseModel):
    answer: Optional[str]
    contexts: List[Context]
    reranker_used: bool

def fetch_chunk(chunk_id):
    conn = sqlite3.connect(DB)
    cur = conn.cursor()
    cur.execute("SELECT chunk_text, source FROM chunks WHERE id = ?", (chunk_id,))
    row = cur.fetchone()
    conn.close()
    return {"text": row[0] if row else "", "source": row[1] if row else ""}

@app.get("/")
def root():
    return {"msg": "Mini RAG + Reranker running 🚀"}

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    query = req.q
    k = req.k
    mode = req.mode

    # Step 1: Vector search
    vector_results = query_vector(query, topk=30, embed_func=embed_query)

    # Step 2: Optionally rerank
    if mode == "baseline":
        results = vector_results[:k]
        reranker_used = False
        results = [
            {"id": r[0], "score": r[1], **fetch_chunk(r[0])} for r in results
        ]
    else:
        results = hybrid_rerank(query, topk=k, candidate_pool=30, alpha=0.6)
        reranker_used = True

    # Step 3: Build Context objects
    contexts = [
        Context(text=r["text"], score=r["score"], source=r["source"])
        for r in results
    ]

    # Step 4: Extractive answer
    answer = contexts[0].text if contexts else None

    return AskResponse(answer=answer, contexts=contexts, reranker_used=reranker_used)
