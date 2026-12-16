# Document-Scoped RAG Web Application

A Retrieval-Augmented Generation (RAG) web application built with **Streamlit**, **LangChain**, **OpenAI**, and **Qdrant Cloud**. Users can upload PDFs, index them into a remote vector collection with source metadata, filter retrieval by active document (`metadata.source`), and ask grounded questions with page-level citations.

## Key Features
- **Upload-Then-Index Workflow:** Upload PDF files, index them on demand with clear step-by-step user guidance, and track indexed sources across the session.
- **Document-Scoped Retrieval:** Tags chunks with `metadata.source`, creates a Qdrant keyword payload index on `metadata.source`, and filters search results to the selected document scope.
- **Timeout-Resilient Cloud Indexing:** Uses `PyPDFLoader` and `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=400`) with batched upserts (`batch_size=20`, `120s` client timeout) and progress updates to avoid `httpx.ReadTimeout` issues on remote Qdrant Cloud upserts.
- **Cited Answers & Custom UI:** Generates responses using OpenAI chat models with page number and source references, styled with a custom navy/gold CSS theme (`style.css`).

## Tech Stack
- **Frontend & Styling:** Streamlit, Custom CSS (`style.css`)
- **RAG Pipeline:** LangChain (`PyPDFLoader`, `RecursiveCharacterTextSplitter`, `QdrantVectorStore`)
- **Vector Store:** Qdrant Cloud (`qdrant-client`)
- **Embeddings & LLM:** OpenAI (`text-embedding-3-large` & configurable chat model)

## Environment Variables (`.env`)
```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_CHAT_MODEL=your_chat_model
QDRANT_URL=your_qdrant_cloud_url
QDRANT_API_KEY=your_qdrant_api_key
QDRANT_COLLECTION=learning_rag

```

## Running Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

