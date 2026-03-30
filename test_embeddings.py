from app.core.config import settings
from langchain_huggingface import HuggingFaceEmbeddings
import sys

print(f"USE_LOCAL_MODELS: {settings.USE_LOCAL_MODELS}")
print(f"LOCAL_EMBEDDING_MODEL: {settings.LOCAL_EMBEDDING_MODEL}")

try:
    print("Attempting to initialize HuggingFaceEmbeddings...")
    embeddings = HuggingFaceEmbeddings(model_name=settings.LOCAL_EMBEDDING_MODEL)
    print("Successfully initialized!")
except Exception as e:
    print(f"Initialization failed: {type(e).__name__}: {str(e)}")
    sys.exit(1)
