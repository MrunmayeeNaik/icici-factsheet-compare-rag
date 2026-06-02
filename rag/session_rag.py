import numpy as np

import faiss

from rag.embedder import embed_query


def build_faiss_index(chunks_with_embeddings):
    """Build an L2 FAISS index from pre-embedded chunks and return it with the chunks.

    Args:
        chunks_with_embeddings: List of chunk dicts that each carry an "embedding".

    Returns:
        A tuple (faiss_index, chunks) where row order in the index matches the list.
    """
    embeddings = np.array(
        [chunk["embedding"] for chunk in chunks_with_embeddings],
        dtype="float32",
    )

    faiss_index = faiss.IndexFlatL2(768)

    faiss_index.add(embeddings)

    return faiss_index, chunks_with_embeddings


def retrieve_chunk(query_text, faiss_index, chunks, top_k=1):
    """Embed a query and return the closest chunk from the given FAISS index.

    Args:
        query_text: The search query to embed and look up.
        faiss_index: A FAISS index built from the chunks' embeddings.
        chunks: The chunk list whose order matches the index rows.
        top_k: How many nearest neighbors to search; the closest is returned.

    Returns:
        The single chunk dict nearest to the query.
    """
    query_vector = embed_query(query_text)

    query_array = np.array(query_vector, dtype="float32").reshape(1, -1)

    distances, indices = faiss_index.search(query_array, top_k)

    best_index = indices[0][0]

    return chunks[best_index]


def compare_schemes(query, index1, chunks1, index2, chunks2):
    """Retrieve the best-matching chunk for one query from two different month indexes.

    Args:
        query: The scheme query to match in both months.
        index1: FAISS index for the first month.
        chunks1: Chunk list for the first month.
        index2: FAISS index for the second month.
        chunks2: Chunk list for the second month.

    Returns:
        A tuple (chunk_from_month1, chunk_from_month2) for side-by-side comparison.
    """
    chunk_from_month1 = retrieve_chunk(query, index1, chunks1)

    chunk_from_month2 = retrieve_chunk(query, index2, chunks2)

    return chunk_from_month1, chunk_from_month2


if __name__ == "__main__":
    from ingestion.extract import extract_text_by_page
    from ingestion.chunker import chunk_by_scheme
    from rag.embedder import embed_chunks

    with open("data/april_2026.pdf", "rb") as f:
        april_chunks = embed_chunks(chunk_by_scheme(extract_text_by_page(f, "April 2026"), "April 2026"))

    with open("data/march_2026.pdf", "rb") as f:
        march_chunks = embed_chunks(chunk_by_scheme(extract_text_by_page(f, "March 2026"), "March 2026"))

    april_index, april_chunks = build_faiss_index(april_chunks)
    march_index, march_chunks = build_faiss_index(march_chunks)

    april_result, march_result = compare_schemes(
        "Large Cap Fund", april_index, april_chunks, march_index, march_chunks
    )

    print("APRIL:", april_result)

    print("MARCH:", march_result)
