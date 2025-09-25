import sqlite3

DB_PATH = "chunks.db"  # adjust if your DB has a different name

def fts_query(query: str):
    """Perform full-text search against the FTS5 table."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    try:
        cursor.execute("SELECT content FROM chunks_fts WHERE content MATCH ?", (query,))
        results = [row[0] for row in cursor.fetchall()]
    except sqlite3.Error as e:
        print(f"SQLite error in fts_query: {e}")
        results = []
    finally:
        conn.close()

    return results
