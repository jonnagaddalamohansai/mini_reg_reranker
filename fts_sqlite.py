# fts_sqlite.py — builds FTS5 table and lexical scores
import sqlite3, math
DB="data/chunks.db"
FTS_TABLE="chunks_fts"

def build_fts():
    conn=sqlite3.connect(DB)
    cur=conn.cursor()
    # create virtual fts table if not exists and populate (copy chunk_text + id)
    cur.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {FTS_TABLE} USING fts5(chunk_text, content='chunks', content_rowid='id')")
    # populate (simple approach: delete then insert)
    cur.execute(f"DELETE FROM {FTS_TABLE}")
    cur.execute("INSERT INTO chunks_fts(rowid, chunk_text) SELECT id, chunk_text FROM chunks")
    conn.commit()
    conn.close()

def fts_query(q, topk=20):
    conn=sqlite3.connect(DB)
    cur=conn.cursor()
    # Use match to get ranking by bm25 if available:
    cur.execute(f"SELECT rowid, snippet(chunks_fts, -1, '<b>','</b>','...', 10) AS snip, bm25(chunks_fts) as score FROM {FTS_TABLE} WHERE {FTS_TABLE} MATCH ? ORDER BY score LIMIT ?", (q, topk))
    rows = cur.fetchall()
    conn.close()
    # bm25 lower score = better (in sqlite-utils semantics), we will invert later
    results=[(int(r[0]), float(r[2]) if r[2] is not None else 0.0) for r in rows]
    return results
