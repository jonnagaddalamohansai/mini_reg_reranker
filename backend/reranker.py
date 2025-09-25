# backend/reranker.py
import numpy as np
import sqlite3
from .faiss_index import query_vector
from .fts_sqlite import fts_query
from .embeddings import embed_query

DB = "data/chunks.db"

def normalize_scores(scores):
    arr = np.array(scores, dtype=float)
    if len(arr) == 0:
        return []
    minv, maxv = arr.min(), arr.max()
    if maxv - minv < 1e-8:
        return [0.5] * len(arr)
    return ((arr - minv) / (maxv - minv)).tolist()

def fetch_chunk(cid):
    conn = sqlite3.connect(DB)
    cur = conn.cursor()
    cur.execute("SELECT chunk_text, source FROM chunks WHERE id = ?", (cid,))
    row = cur.fetchone()
    conn.close()
    return {"id": cid, "text": row[0] if row else "", "source": row[1] if row else ""}

def hybrid_rerank(query, topk=10, candidate_pool=30, alpha=0.6):
    vec = query_vector(query, topk=candidate_pool, embed_func=embed_query)
    vec_ids, vec_scores = zip(*vec) if vec else ([], [])
    fts = fts_query(query, topk=candidate_pool)
    fts_ids, fts_scores = zip(*fts) if fts else ([], [])

    # unify id set
    id_set = list(dict.fromkeys(list(vec_ids) + list(fts_ids)))
    vec_map = dict(vec)
    fts_map = dict(fts)

    # normalize
    vec_score_list = [vec_map.get(i, 0.0) for i in id_set]
    fts_score_list = [-fts_map.get(i, 0.0) for i in id_set]  # invert BM25
    norm_vec = normalize_scores(vec_score_list)
    norm_fts = normalize_scores(fts_score_list)

    # fusion
    scored = []
    for cid, v, f in zip(id_set, norm_vec, norm_fts):
        score = alpha * v + (1 - alpha) * f
        chunk = fetch_chunk(cid)
        scored.append({
            "id": cid,
            "text": chunk["text"],
            "source": chunk["source"],
            "score": score,
            "vec_score": v,
            "fts_score": f
        })

    scored.sort(key=lambda x: -x["score"])
    return scored[:topk]
