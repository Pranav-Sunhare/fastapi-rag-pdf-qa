import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile

from app.config import settings
from app.rag_service import RAGService, get_rag_service
from app.schemas import QueryRequest, QueryResponse, UploadResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Preload embeddings, ChromaDB, and Groq client on startup
    get_rag_service()
    yield


app = FastAPI(
    title="RAG PDF Q&A API",
    description="FastAPI backend for uploading PDFs and querying them with LangChain, ChromaDB, and Groq.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(
    file: UploadFile = File(...),
    service: RAGService = Depends(get_rag_service),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    safe_filename = Path(file.filename).name
    destination = Path(settings.docs_dir) / safe_filename

    try:
        with destination.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {exc}")
    finally:
        await file.close()

    chunks_added = service.ingest_pdf(destination)
    if chunks_added == 0:
        raise HTTPException(
            status_code=422,
            detail="No readable text found in the PDF. If it is scanned, switch to OCR/UnstructuredFileLoader.",
        )

    return UploadResponse(
        filename=safe_filename,
        chunks_added=chunks_added,
        message="PDF uploaded and indexed successfully.",
    )


@app.post("/ask", response_model=QueryResponse)
def ask_question(
    payload: QueryRequest,
    service: RAGService = Depends(get_rag_service),
):
    try:
        answer, sources = service.ask(payload.query)
        return QueryResponse(answer=answer, sources=sources)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error generating answer: {exc}")