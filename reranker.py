# reranker.py
import numpy as np
from faiss_index import query_vector
from fts_sqlite import fts_query
import sqlite3

def normalize_scores(scores):
    arr = np.array(scores, dtype=float)
    if len(arr)==0: return []
    minv = arr.min(); maxv = arr.max()
    if maxv - minv < 1e-8:
        return [0.5]*len(arr)
    return ((arr - minv) / (maxv - minv)).tolist()

def hybrid_rerank(query, topk=10, candidate_pool=30, alpha=0.6):
    # get vector candidates and fts candidates (union)
    vec = query_vector(query, topk=candidate_pool)
    vec_ids = [i for i,s in vec]; vec_scores=[s for i,s in vec]
    fts = fts_query(query, topk=candidate_pool)
    fts_ids = [i for i,s in fts]; fts_scores=[s for i,s in fts]

    # unify id set
    id_set = list(dict.fromkeys(vec_ids + fts_ids))
    # map scores (default 0)
    vec_map = {i:s for i,s in vec}
    fts_map = {i:s for i,s in fts}
    vec_score_list = [vec_map.get(i, 0.0) for i in id_set]
    fts_score_list = [fts_map.get(i, 0.0) for i in id_set]
    # normalize: vec higher better; fts lower better for bm25 => invert (use -score)
    fts_score_list = [-x for x in fts_score_list]  # invert so higher=better
    norm_vec = normalize_scores(vec_score_list)
    norm_fts = normalize_scores(fts_score_list)
    final = []
    for cid, v, f in zip(id_set, norm_vec, norm_fts):
        score = alpha * v + (1-alpha) * f
        final.append((cid, score, v, f))
    final.sort(key=lambda x: -x[1])
    return final[:topk]  # return topk (id,final_score,vec_norm,fts_norm)
