import ollama

EMBEDDING_MODEL = "nomic-embed-text"

DOC_PREFIX = "search_document: "

QUERY_PREFIX = "search_query: "

MAX_EMBED_CHARS = 6000


def embed_chunks(chunks):
    """Embed each chunk's content locally via Ollama and attach the vector to the chunk.

    Args:
        chunks: List of chunk dicts, each with a "content" string; text is truncated
            to MAX_EMBED_CHARS to fit the model's context window.

    Returns:
        The same list, with a 768-dim "embedding" added to each chunk dict.
    """
    inputs = [DOC_PREFIX + chunk["content"][:MAX_EMBED_CHARS] for chunk in chunks]

    response = ollama.embed(model=EMBEDDING_MODEL, input=inputs)

    for chunk, embedding in zip(chunks, response["embeddings"]):
        chunk["embedding"] = embedding

    return chunks


def embed_query(query_text):
    """Embed a search query string locally via Ollama and return its vector.

    Args:
        query_text: The raw query text to embed for similarity search.

    Returns:
        A 768-dim list of floats representing the query embedding.
    """
    response = ollama.embed(model=EMBEDDING_MODEL, input=QUERY_PREFIX + query_text)

    return response["embeddings"][0]


if __name__ == "__main__":
    from ingestion.extract import extract_text_by_page
    from ingestion.chunker import chunk_by_scheme

    with open("data/april_2026.pdf", "rb") as f:
        pages = extract_text_by_page(f, "April 2026")

    chunks = chunk_by_scheme(pages, "April 2026")

    embedded = embed_chunks(chunks)

    print(f"Embedded {len(embedded)} chunks")

    print(len(embedded[0]["embedding"]))

    print(embedded[0]["embedding"][:5])
