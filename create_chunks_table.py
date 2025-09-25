import sqlite3, os

DB = "data/chunks.db"
os.makedirs("data", exist_ok=True)

conn = sqlite3.connect(DB)
cur = conn.cursor()

# Create table for storing text chunks
cur.execute("""
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_text TEXT NOT NULL,
    source TEXT
)
""")

conn.commit()
conn.close()
print(f"{DB} created with 'chunks' table ✅")
