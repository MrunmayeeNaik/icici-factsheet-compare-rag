import pdfplumber


def extract_text_by_page(pdf_file, month_label):
    """Extract text from every non-empty page of a PDF, tagging each with its month.

    Args:
        pdf_file: A file-like object (or path) for the PDF to read.
        month_label: Label such as "April 2026" attached to every extracted page.

    Returns:
        A list of dicts, one per page, with keys: page_num, text, month.
    """
    pages = []

    with pdfplumber.open(pdf_file) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()

            if not text:
                continue

            pages.append({"page_num": page_num, "text": text, "month": month_label})

    return pages


if __name__ == "__main__":
    with open("data/april_2026.pdf", "rb") as f:
        results = extract_text_by_page(f, "April 2026")

    for page in results[:3]:
        print(f"Page {page['page_num']}: {page['text'][:200]}")
