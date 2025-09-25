# insert_sample_chunks.py
import sqlite3

DB = "data/chunks.db"

sample_texts = [
    "Artificial intelligence is transforming industries.",
    "FastAPI is a modern web framework for Python.",
    "FAISS enables efficient similarity search on embeddings."
]

conn = sqlite3.connect(DB)
cur = conn.cursor()

for text in sample_texts:
    cur.execute("INSERT INTO chunks (chunk_text, source) VALUES (?, ?)", (text, "sample"))

conn.commit()
conn.close()
print("✅ Inserted sample chunks into data/chunks.db")
