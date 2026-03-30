import uvicorn
from fastapi import FastAPI
from app.api.endpoints import router

app = FastAPI(
    title="Strict RAG Assistant",
    description="A document-based AI assistant using Azure OpenAI and FAISS.",
    version="1.0.0"
)

# Include API endpoints
app.include_router(router, prefix="/api/v1")

@app.get("/")
async def root():
    return {"message": "RAG System is running. Use /api/v1 to interact."}

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
