import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

class RAGService:
    def __init__(self):
        os.environ["GROQ_API_KEY"] = settings.groq_api_key

        self.embeddings = HuggingFaceEmbeddings()
        self.llm = ChatGroq(
            model=settings.llm_model,
            temperature=0.1,
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self.vector_store = Chroma(
            embedding_function=self.embeddings,
            persist_directory=settings.vector_db_dir,
            collection_name=settings.collection_name,
        )
    def ingest_pdf(self, file_path: Path) -> int:
        loader = PyPDFLoader(str(file_path))
        documents = loader.load()

        if not documents:
            return 0

        text_chunks = self.text_splitter.split_documents(documents)
        if not text_chunks:
            return 0

        self.vector_store.add_documents(text_chunks)
        return len(text_chunks)

    
    def ask(self, query: str) -> tuple[str, list[str]]:
        retriever = self.vector_store.as_retriever()
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
        )

        response = qa_chain.invoke({"query": query})
        answer = response["result"]

        sources = sorted(
            {
                Path(doc.metadata.get("source", "")).name
                for doc in response.get("source_documents", [])
                if doc.metadata.get("source")
            }
        )
        return answer, sources    
rag_service: RAGService | None = None

def get_rag_service() -> RAGService:
    global rag_service
    if rag_service is None:
      rag_service = RAGService()
    return rag_service