# Mini RAG + Reranker 🔍⚡

A minimal **Retrieval-Augmented Generation (RAG)** system with:
- **FAISS vector search**
- **SQLite Full-Text Search (FTS)**
- **Hybrid reranking (vector + keyword)**  
Built using **FastAPI**, **FAISS**, and **SQLite**.

---

## 📌 Features
- 📂 **Chunking** → Store documents as chunks in SQLite (`chunks.db`)
- 🔎 **Vector Search** → FAISS for semantic similarity search
- 📝 **Keyword Search** → SQLite FTS for keyword-based search
- 🧮 **Hybrid Reranker** → Combines vector + keyword signals
- ⚡ **API-first** → Query system via FastAPI REST endpoints
- 🧑‍💻 **Extensible** → Plug in ML rerankers (e.g., BERT) later
