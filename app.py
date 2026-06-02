import streamlit as st

from ingestion.extract import extract_text_by_page
from ingestion.chunker import chunk_by_scheme
from rag.embedder import embed_chunks
from rag.session_rag import build_faiss_index, compare_schemes
from rag.generator import generate_comparison


def process_pdf(uploaded_file, label):
    """Run extract -> chunk -> embed -> index for one uploaded PDF.

    Args:
        uploaded_file: The Streamlit-uploaded PDF file object.
        label: Month label (e.g. "March 2026") tagged onto every page and chunk.

    Returns:
        A tuple (faiss_index, chunks) ready to store in session state for querying.
    """
    pages = extract_text_by_page(uploaded_file, label)

    chunks = chunk_by_scheme(pages, label)

    chunks = embed_chunks(chunks)

    index, chunks = build_faiss_index(chunks)

    return index, chunks


def run_query(query):
    """Retrieve the best chunk from each month and ask Groq for the comparison markdown.

    Args:
        query: The user's scheme question; reused from cache if asked before.

    Returns:
        The generated markdown comparison string for the query.
    """
    if query in st.session_state["answers"]:
        return st.session_state["answers"][query]

    chunk1, chunk2 = compare_schemes(
        query,
        st.session_state["index1"],
        st.session_state["chunks1"],
        st.session_state["index2"],
        st.session_state["chunks2"],
    )

    result = generate_comparison(chunk1, chunk2, query)

    st.session_state["answers"][query] = result

    return result


st.set_page_config(page_title="ICICI Factsheet Comparator", page_icon="📊", layout="wide")

if "history" not in st.session_state:
    st.session_state["history"] = []

if "answers" not in st.session_state:
    st.session_state["answers"] = {}


with st.sidebar:
    st.title("⬆ Upload factsheets")

    uploaded_file_1 = st.file_uploader("Month 1", type="pdf")

    label1 = st.text_input("Month 1 Label", value="March 2026", label_visibility="collapsed")

    uploaded_file_2 = st.file_uploader("Month 2", type="pdf")

    label2 = st.text_input("Month 2 Label", value="April 2026", label_visibility="collapsed")

    process_clicked = st.button("🔄 Process PDFs", use_container_width=True)

    if process_clicked and uploaded_file_1 and uploaded_file_2:
        with st.spinner("Extracting and indexing..."):
            index1, chunks1 = process_pdf(uploaded_file_1, label1)
            index2, chunks2 = process_pdf(uploaded_file_2, label2)

            st.session_state["index1"] = index1
            st.session_state["chunks1"] = chunks1
            st.session_state["index2"] = index2
            st.session_state["chunks2"] = chunks2
            st.session_state["label1"] = label1
            st.session_state["label2"] = label2

            st.session_state["history"] = []
            st.session_state["answers"] = {}

    if "index1" in st.session_state:
        total = len(st.session_state["chunks1"]) + len(st.session_state["chunks2"])

        st.success(f"✓ {total} schemes indexed · ready")
    elif process_clicked:
        st.warning("Please upload both PDFs first.")


st.title("ICICI Factsheet Comparator")

if "label1" in st.session_state:
    st.caption(f"Ask about any scheme to compare {st.session_state['label1']} vs {st.session_state['label2']}")
else:
    st.caption("Ask about any scheme to compare two monthly factsheets")

if "index1" in st.session_state and "index2" in st.session_state:
    for turn in st.session_state["history"]:
        with st.chat_message("user"):
            st.markdown(turn["query"])

        with st.chat_message("assistant"):
            st.markdown(turn["result"])

    query = st.chat_input("Ask about any scheme... e.g. Compare Midcap Fund")

    if query:
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Comparing..."):
                result = run_query(query)

            st.markdown(result)

        st.session_state["history"].append({"query": query, "result": result})

else:
    st.info("Upload two factsheets in the sidebar and click **Process PDFs** to begin.")
