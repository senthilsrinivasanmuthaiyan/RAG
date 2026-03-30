from langchain_community.vectorstores import FAISS
from langchain_openai import AzureOpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings
from app.core.config import settings
import os

class VectorStoreManager:
    def __init__(self):
        if settings.USE_LOCAL_MODELS:
            self.embeddings = OllamaEmbeddings(
                base_url=settings.OLLAMA_BASE_URL,
                model=settings.LOCAL_EMBEDDING_MODEL
            )
        else:
            self.embeddings = AzureOpenAIEmbeddings(
                azure_deployment=settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
                openai_api_version=settings.AZURE_OPENAI_API_VERSION,
                azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
                api_key=settings.AZURE_OPENAI_API_KEY,
            )
        self.vector_store = None

    def _load_or_init_store(self, documents=None):
        if os.path.exists(settings.FAISS_INDEX_PATH):
            try:
                self.vector_store = FAISS.load_local(
                    settings.FAISS_INDEX_PATH, 
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                if documents:
                    self.vector_store.add_documents(documents)
            except Exception as e:
                if documents:
                    self.vector_store = FAISS.from_documents(documents, self.embeddings)
                else:
                    raise e
        elif documents:
            self.vector_store = FAISS.from_documents(documents, self.embeddings)
        else:
            return None
        
        # Ensure directory exists before saving
        os.makedirs(settings.FAISS_INDEX_PATH, exist_ok=True)
        self.vector_store.save_local(settings.FAISS_INDEX_PATH)

    def add_documents(self, documents):
        self._load_or_init_store(documents)

    def search(self, query: str, k: int = 3):
        if not self.vector_store:
            self._load_or_init_store()
        
        if not self.vector_store:
            return []
        
        return self.vector_store.similarity_search(query, k=k)

vector_store_manager = VectorStoreManager()
