# backend/embeddings.py
from sentence_transformers import SentenceTransformer
import sqlite3
import numpy as np
import faiss

MODEL_NAME = "all-MiniLM-L6-v2"
DB = "data/chunks.db"
IDX_FILE = "data/faiss_index.bin"
MAPPING_FILE = "data/id_map.npy"

# Load model once globally
_model = SentenceTransformer(MODEL_NAME)

def build_embeddings():
    """Build FAISS index from all chunks in SQLite."""
    conn = sqlite3.connect(DB)
    cur = conn.cursor()
    cur.execute("SELECT id, chunk_text FROM chunks")
    rows = cur.fetchall()
    ids = [r[0] for r in rows]
    texts = [r[1] for r in rows]

    embeddings = _model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    faiss.normalize_L2(embeddings)

    # Build FAISS index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype("float32"))

    # Save index + mapping
    faiss.write_index(index, IDX_FILE)
    np.save(MAPPING_FILE, np.array(ids))

    conn.close()
    print(f"FAISS index saved to {IDX_FILE}, {len(ids)} vectors added.")

def embed_query(text: str):
    """Embed a single query for search."""
    vec = _model.encode([text], convert_to_numpy=True)
    faiss.normalize_L2(vec)
    return vec.astype("float32")

if __name__ == "__main__":
    build_embeddings()
