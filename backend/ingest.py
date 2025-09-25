# ingest.py — extract text and chunk
import os, json, math
from pdfminer.high_level import extract_text
import sqlite3
import re
import numpy as np

np.random.seed(42)

DATA_DIR = "data/pdfs"
DB = "data/chunks.db"
CHUNK_SIZE_WORDS = 250
OVERLAP = 50

def normalize_whitespace(s):
    return re.sub(r'\s+', ' ', s).strip()

def chunk_text(text, n=CHUNK_SIZE_WORDS, overlap=OVERLAP):
    words = text.split()
    chunks=[]
    i=0
    while i < len(words):
        chunk = words[i:i+n]
        chunks.append(' '.join(chunk))
        i += n - overlap
    return [normalize_whitespace(c) for c in chunks if len(c.strip())>50]

def main():
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB)
    c=conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS chunks (
        id INTEGER PRIMARY KEY,
        doc_id TEXT,
        title TEXT,
        chunk_text TEXT,
        chunk_len INTEGER
    )""")
    conn.commit()

    for fname in sorted(os.listdir(DATA_DIR)):
        if not fname.lower().endswith(".pdf"): continue
        path=os.path.join(DATA_DIR, fname)
        title=fname
        print("Extracting", path)
        text = extract_text(path)
        text = normalize_whitespace(text)
        parts = chunk_text(text)
        for p in parts:
            c.execute("INSERT INTO chunks (doc_id, title, chunk_text, chunk_len) VALUES (?,?,?,?)",
                      (fname, title, p, len(p.split())))
    conn.commit()
    conn.close()

if __name__=="__main__":
    main()
