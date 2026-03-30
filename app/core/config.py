import os
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()

from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

class Settings(BaseSettings):
    # .env loading is handled by SettingsConfigDict
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    AZURE_OPENAI_API_KEY: str = ""
    AZURE_OPENAI_ENDPOINT: str = ""
    AZURE_OPENAI_DEPLOYMENT_NAME: str = "gpt-4"
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT: str = "text-embedding-ada-002"
    AZURE_OPENAI_API_VERSION: str = "2023-05-15"
    
    # Provider Selection
    USE_LOCAL_MODELS: bool = True
    OLLAMA_BASE_URL: str = "http://host.docker.internal:11434"
    OLLAMA_MODEL: str = "llama3"
    LOCAL_EMBEDDING_MODEL: str = "nomic-embed-text"  # Common Ollama embedding model

    FAISS_INDEX_PATH: str = "data/faiss_index"
    UPLOAD_DIR: str = "data/uploads"
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 100

settings = Settings()
