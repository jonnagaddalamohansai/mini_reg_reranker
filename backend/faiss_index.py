# backend/faiss_index.py
import faiss
import numpy as np
from .embeddings import IDX_FILE, MAPPING_FILE

# Load FAISS index and mapping
index = faiss.read_index(IDX_FILE)
id_map = np.load(MAPPING_FILE)

def query_vector(query, topk=10, embed_func=None):
    """Return topk results from FAISS index."""
    if embed_func is None:
        raise ValueError("embed_func (embedding function) required")

    q_vec = embed_func(query)  # shape (1, dim)
    D, I = index.search(q_vec, topk)
    results = []
    for idx, score in zip(I[0], D[0]):
        if idx < len(id_map):
            results.append((int(id_map[idx]), float(score)))
    return results
