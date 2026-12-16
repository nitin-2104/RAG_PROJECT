import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models
import streamlit as st

load_dotenv()

st.set_page_config(
    page_title="PDF RAG Assistant | Demo",
    page_icon="📄",
    layout="wide",
)


def load_css(css_path: Path) -> None:
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


load_css(Path(__file__).parent / "style.css")


DEFAULT_PDF_PATH = Path(__file__).parent / "RAG_TESTING.pdf"
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "learning_rag")
EMBEDDING_MODEL = "text-embedding-3-large"
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")


def read_config_value(key: str, default: str | None = None) -> str | None:
    env_val = os.getenv(key)
    if env_val and env_val.strip():
        return env_val.strip()
    try:
        if key in st.secrets:
            val = st.secrets[key]
            return str(val).strip() if val is not None else default
    except Exception:
        pass
    return default


def get_qdrant_config() -> tuple[str, str | None]:
    url = read_config_value("QDRANT_URL", "http://localhost:6333") or "http://localhost:6333"
    api_key = read_config_value("QDRANT_API_KEY", None)
    return url, api_key


def get_openai_key() -> str | None:
    return read_config_value("OPENAI_API_KEY", None)


@st.cache_resource
def get_embeddings() -> OpenAIEmbeddings:
    api_key = get_openai_key()
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)


@st.cache_resource
def get_vector_store() -> QdrantVectorStore:
    url, api_key = get_qdrant_config()
    client = QdrantClient(url=url, api_key=api_key, timeout=120)
    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=get_embeddings(),
    )

def ensure_source_payload_index(url: str, api_key: str | None) -> None:
    qdrant_client = QdrantClient(url=url, api_key=api_key)
    try:
        qdrant_client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="metadata.source",
            field_schema=qdrant_models.PayloadSchemaType.KEYWORD,
        )
    except Exception as exc:
        err_text = str(exc).lower()
        if "already exists" not in err_text:
            raise


def index_pdf(pdf_file_path: Path, source_label: str | None = None) -> int:
    url, api_key = get_qdrant_config()
    loader = PyPDFLoader(file_path=str(pdf_file_path))
    docs = loader.load()

    if source_label:
        for doc in docs:
            doc.metadata["source"] = source_label

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=400,
    )
    chunks = splitter.split_documents(documents=docs)
    if not chunks:
        return 0

    qdrant_client = QdrantClient(url=url, api_key=api_key, timeout=120)
    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=COLLECTION_NAME,
        embedding=get_embeddings(),
    )

    batch_size = 20
    progress_bar = st.progress(0, text="Indexing chunks to Qdrant...")
    total_batches = (len(chunks) + batch_size - 1) // batch_size

    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        end = start + batch_size
        vector_store.add_documents(chunks[start:end])
        progress_bar.progress(
            (batch_idx + 1) / total_batches,
            text=f"Indexed batch {batch_idx + 1}/{total_batches}...",
        )

    progress_bar.empty()
    ensure_source_payload_index(url=url, api_key=api_key)
    get_vector_store.clear()
    return len(chunks)


def ask_rag(query: str, source_filter: str | None = None) -> tuple[str, list]:
    api_key = get_openai_key()
    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing in .env or Streamlit Secrets.")

    client = OpenAI(api_key=api_key)

    qdrant_filter = None
    if source_filter and source_filter != "All Indexed PDFs":
        qdrant_filter = qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="metadata.source",
                    match=qdrant_models.MatchValue(value=source_filter),
                )
            ]
        )

    try:
        vector_db = get_vector_store()
        search_results = vector_db.similarity_search(
            query=query,
            k=4,
            filter=qdrant_filter,
        )
    except Exception as exc:
        if "doesn't exist" in str(exc) or "404" in str(exc):
            raise ValueError(
                f"Collection '{COLLECTION_NAME}' is not indexed yet. "
                "Please upload/select a PDF in the sidebar and click 'Index' before asking questions."
            ) from exc
        raise

    if not search_results and source_filter and source_filter != "All Indexed PDFs":
        return (
            f"No chunks found for **{source_filter}** in collection `{COLLECTION_NAME}`. "
            "Please make sure you clicked **Index** for this PDF first.",
            [],
        )

    context = "\n\n\n".join(
        [
            f"Page Content: {res.page_content}\n"
            f"Page Number: {res.metadata.get('page_label', 'N/A')}\n"
            f"File Location: {res.metadata.get('source', 'RAG_TESTING.pdf')}"
            for res in search_results
        ]
    )

    system_prompt = f"""
You are a helpful AI assistant who answers user queries based strictly on the
available context retrieved from a PDF file along with page content and page number.

Answer only from the provided context, keep responses clear and concise, and guide
the user to check the relevant page number(s) to know more. If the answer is not
in the context, say clearly that it is not covered in the document.

Context:
{context}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
    )
    answer = response.choices[0].message.content or "No response generated."
    return answer, search_results


if "indexed_sources" not in st.session_state:
    st.session_state.indexed_sources = []

if "active_source" not in st.session_state:
    st.session_state.active_source = "All Indexed PDFs"


def register_indexed_source(source_name: str) -> None:
    if source_name not in st.session_state.indexed_sources:
        st.session_state.indexed_sources.append(source_name)
    st.session_state.active_source = source_name


# --- Sidebar: Document Indexing ---
with st.sidebar:
    st.header("Document & Index Setup")
    st.caption(f"Collection: `{COLLECTION_NAME}` · Embeddings: `{EMBEDDING_MODEL}`")
    st.info("Step 1: Select or upload a PDF")
    st.info("Step 2: Click **Index**")
    st.info("Step 3: Ask questions.")

    if DEFAULT_PDF_PATH.exists() and st.button("Index Default PDF (RAG_TESTING.pdf)"):
        with st.spinner("Chunking & indexing RAG_TESTING.pdf..."):
            count = index_pdf(DEFAULT_PDF_PATH, source_label="RAG_TESTING.pdf")
        register_indexed_source("RAG_TESTING.pdf")
        st.success(f"Indexed {count} chunks! Active document set to RAG_TESTING.pdf.")

    uploaded_pdf = st.file_uploader("Or upload another PDF", type=["pdf"])
    if uploaded_pdf is not None:
        if uploaded_pdf.name not in st.session_state.indexed_sources:
            st.warning(
                f"`{uploaded_pdf.name}` uploaded. Please click **Index Uploaded PDF** before asking questions."
            )
        else:
            st.success(f"`{uploaded_pdf.name}` is indexed and active.")

        if st.button("Index Uploaded PDF"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_pdf.getbuffer())
                tmp_path = Path(tmp.name)
            try:
                with st.spinner(f"Indexing {uploaded_pdf.name}..."):
                    count = index_pdf(tmp_path, source_label=uploaded_pdf.name)
                register_indexed_source(uploaded_pdf.name)
                st.success(
                    f"Indexed {count} chunks from {uploaded_pdf.name}! Active document set to `{uploaded_pdf.name}`."
                )
            finally:
                tmp_path.unlink(missing_ok=True)

    st.divider()
    source_options = ["All Indexed PDFs"] + st.session_state.indexed_sources
    if st.session_state.active_source not in source_options:
        st.session_state.active_source = "All Indexed PDFs"

    selected_source = st.selectbox(
        "Search Scope (Active Document)",
        options=source_options,
        index=source_options.index(st.session_state.active_source),
    )
    st.session_state.active_source = selected_source


# --- Main Chat Area ---
st.title("📄 Document RAG Q&A Assistant")
st.write(
    f"Currently querying: **`{st.session_state.active_source}`** · Each answer cites retrieved page numbers."
)

sample_questions = [
    "Summarize the main topic of this document.",
    "What key details, steps, or information are covered?",
    "List the important points or sections in this file.",
]

cols = st.columns(len(sample_questions))
selected_sample = None
for idx, q in enumerate(sample_questions):
    if cols[idx].button(q, use_container_width=True):
        selected_sample = q

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask a question from the document...") or selected_sample

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving context & generating answer..."):
            try:
                answer, sources = ask_rag(prompt, source_filter=st.session_state.active_source)
                st.markdown(answer)

                if sources:
                    with st.expander("Retrieved Sources & Page Numbers"):
                        for doc in sources:
                            page = doc.metadata.get("page_label", "N/A")
                            src = doc.metadata.get("source", "PDF")
                            st.markdown(f"**{src}** — *Page {page}*")
                            st.caption(doc.page_content[:350] + "...")

                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as exc:
                err_msg = f"Error: {exc}"
                st.error(err_msg)