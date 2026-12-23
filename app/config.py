from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    groq_api_key: str
    docs_dir: str = "docs_dir"
    vector_db_dir: str = "docs_vector_db"
    collection_name: str = "document_collection"
    llm_model: str = "openai/gpt-oss-120b"
    chunk_size: int = 2000
    chunk_overlap: int = 500
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()

Path(settings.docs_dir).mkdir(parents=True, exist_ok=True)
Path(settings.vector_db_dir).mkdir(parents=True, exist_ok=True)