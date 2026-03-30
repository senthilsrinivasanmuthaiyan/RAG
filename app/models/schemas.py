from pydantic import BaseModel
from typing import List, Optional

class QuestionRequest(BaseModel):
    question: str

class AnswerResponse(BaseModel):
    answer: str
    context_chunks: Optional[List[str]] = None

class UploadResponse(BaseModel):
    filename: str
    message: str
    status: str
