# FastAPI RAG PDF Q&A

A production-ready **Retrieval-Augmented Generation (RAG)** application that lets you upload PDF documents, index them into a local persistent vector database, and ask grounded questions through a **FastAPI** backend and **Streamlit** chat interface.

---

## Features

- **PDF Ingestion Pipeline:** Upload PDFs via API or Streamlit UI; extracts text with `PyPDFLoader`, splits it into overlapping chunks, and stores embeddings locally in **ChromaDB**.
- **Grounded Q&A with Sources:** Uses **LangChain** (`RetrievalQA`) and **Groq** (`openai/gpt-oss-120b`) with low temperature (`0.1`) to reduce hallucinations and return exact source PDF filenames.
- **Modular FastAPI Backend:** Clean separation of configuration (`config.py`), request/response validation (`schemas.py`), singleton RAG engine (`rag_service.py`), and HTTP routes (`main.py`).
- **Fast Startup & Shared Resources:** Preloads Hugging Face embeddings and ChromaDB once at startup using FastAPI's `lifespan` hook and a singleton `RAGService`.
- **Secure Configuration:** Manages secrets and paths via `.env` and `pydantic-settings`.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Backend API** | FastAPI, Uvicorn, Pydantic (`pydantic-settings`) |
| **Frontend UI** | Streamlit |
| **Orchestration** | LangChain (`RetrievalQA`, `RecursiveCharacterTextSplitter`) |
| **Vector Database** | ChromaDB (local persistent storage) |
| **Embeddings** | Hugging Face (`HuggingFaceEmbeddings`) |
| **LLM Inference** | Groq API (`openai/gpt-oss-120b`) |

---

## Project Structure

```text
fastapi-rag-pdf-qa/
├── app/
│   ├── __init__.py
│   ├── config.py          # Environment & settings management
│   ├── main.py            # FastAPI routes & startup lifespan
│   ├── rag_service.py     # Core RAG pipeline & singleton service
│   └── schemas.py         # Pydantic request/response models
├── streamlit_app.py       # Streamlit frontend UI
├── requirements.txt       # Python dependencies
├── .gitignore
└── README.md