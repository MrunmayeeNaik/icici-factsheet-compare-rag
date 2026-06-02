import re


def chunk_by_scheme(pages, month_label):
    """Split combined page text into one cleaned chunk per ICICI Prudential scheme.

    Args:
        pages: List of page dicts (each with a "text" key) from extract_text_by_page.
        month_label: Label such as "April 2026" stored on every chunk and its id.

    Returns:
        A list of chunk dicts with keys: scheme_name, content, month, chunk_id.
    """
    full_text = "\n".join(page["text"] for page in pages)

    month_slug = month_label.strip().lower().replace(" ", "-")

    pieces = re.split(r"ICICI Prudential", full_text)

    chunks = []

    for index, piece in enumerate(pieces):
        if not piece.strip():
            continue

        cleaned_content = re.sub(r"\s+", " ", piece).strip()

        if len(cleaned_content) < 100:
            continue

        scheme_name = piece.strip().splitlines()[0].strip()

        chunks.append({
            "scheme_name": scheme_name,
            "content": cleaned_content,
            "month": month_label,
            "chunk_id": f"{month_slug}-{index}",
        })

    return chunks


if __name__ == "__main__":
    from ingestion.extract import extract_text_by_page

    with open("data/april_2026.pdf", "rb") as f:
        pages = extract_text_by_page(f, "April 2026")

    chunks = chunk_by_scheme(pages, "April 2026")

    print(f"Total chunks found: {len(chunks)}")

    for chunk in chunks[:2]:
        print(chunk)
