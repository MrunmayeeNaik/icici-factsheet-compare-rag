# ICICI Factsheet Comparator

A Streamlit app that compares ICICI Prudential mutual fund schemes across two monthly
factsheets. Upload two PDFs, ask about any scheme, and get a side-by-side markdown table
(NAV, AUM, returns, expense ratio, exit load) with month-over-month change indicators
(▲ ▼ —) plus a short observation.

## How it works

1. **Extract** — `pdfplumber` pulls text page-by-page from each uploaded PDF.
2. **Chunk** — text is split into one chunk per scheme on the `ICICI Prudential` delimiter.
3. **Embed** — each chunk is embedded locally via Ollama `nomic-embed-text` (768-dim).
4. **Index** — embeddings are stored in a per-month FAISS index (`IndexFlatL2`).
5. **Retrieve** — a query is embedded and the closest chunk is pulled from each month's index.
6. **Generate** — both chunks are sent to Groq `llama-3.1-8b-instant`, which returns the
   comparison table. Retrieval is local; only generation is hosted (for speed).

## Tech stack

| Layer | Tool |
|-------|------|
| UI | Streamlit |
| PDF extraction | pdfplumber |
| Embeddings | Ollama — `nomic-embed-text` (local) |
| Vector search | FAISS (`faiss-cpu`) |
| Generation | Groq — `llama-3.1-8b-instant` (hosted) |
| Config | python-dotenv |

## Prerequisites

- Python 3.12+
- [Ollama](https://ollama.com) installed and running, with the embedding model pulled:
  ```bash
  ollama pull nomic-embed-text
  ```
- A free [Groq API key](https://console.groq.com) for generation.

## Setup

```powershell
# 1. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your Groq key to a .env file in the project root
#    GROQ_API_KEY=gsk_...
```

## Run

```powershell
streamlit run app.py
```

Then in the app:
1. Upload **Month 1** and **Month 2** PDFs in the sidebar and set their labels.
2. Click **Process PDFs** to extract, embed, and index both files.
3. Ask about any scheme (e.g. *"Compare Large Cap Fund"*) in the chat box.

## Project structure

```
app.py                  # Streamlit UI + pipeline wiring
ingestion/
  extract.py            # extract_text_by_page() — pdfplumber
  chunker.py            # chunk_by_scheme() — split on "ICICI Prudential"
rag/
  embedder.py           # embed_chunks() / embed_query() — Ollama nomic-embed-text
  session_rag.py        # build_faiss_index() / compare_schemes() — FAISS retrieval
  generator.py          # generate_comparison() — Groq llama-3.1-8b-instant
requirements.txt
```

## Notes

- **First run is slower** — Ollama cold-loads the embedding model on the first
  *Process PDFs* / first query. Subsequent calls are fast while the model stays warm.
- Embedding input is truncated to ~6000 chars per chunk to fit the model's 2048-token
  window; the full text is still used for the comparison prompt.
