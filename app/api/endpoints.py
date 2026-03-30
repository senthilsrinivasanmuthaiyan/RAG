from fastapi import APIRouter, UploadFile, File, HTTPException
from app.models.schemas import QuestionRequest, AnswerResponse, UploadResponse
from app.services.document_loader import load_and_split
from app.services.faiss_service import vector_store_manager
from app.services.rag_pipeline import rag_pipeline
from app.core.config import settings
import shutil
import os

router = APIRouter()

@router.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """
    Upload a document (.pdf or .txt) to the RAG system.
    """
    if not file.filename.endswith(('.pdf', '.txt')):
        raise HTTPException(status_code=400, detail="Invalid file format. Use .pdf or .txt")

    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(settings.UPLOAD_DIR, file.filename)
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # Load and Split
        chunks = load_and_split(file_path)
        
        # Add to vector store
        vector_store_manager.add_documents(chunks)
        
        return UploadResponse(
            filename=file.filename,
            message="File uploaded and indexed successfully",
            status="success"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"System error indexing file: {str(e)}")

@router.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """
    Ask a question based on uploaded documents.
    """
    try:
        answer = rag_pipeline.answer(request.question)
        return AnswerResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"System error: {str(e)}")
