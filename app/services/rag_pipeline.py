from langchain_openai import AzureChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from app.core.config import settings
from app.core.prompts import RISE_RAG_PROMPT
from app.services.faiss_service import vector_store_manager

class RAGPipeline:
    def __init__(self):
        if settings.USE_LOCAL_MODELS:
            self.llm = ChatOllama(
                base_url=settings.OLLAMA_BASE_URL,
                model=settings.OLLAMA_MODEL,
                temperature=0,
            )
        else:
            self.llm = AzureChatOpenAI(
                azure_deployment=settings.AZURE_OPENAI_DEPLOYMENT_NAME,
                openai_api_version=settings.AZURE_OPENAI_API_VERSION,
                azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
                api_key=settings.AZURE_OPENAI_API_KEY,
                temperature=0,  # Strict deterministic output
            )
        self.prompt = PromptTemplate(
            template=RISE_RAG_PROMPT,
            input_variables=["context", "question"]
        )

    def answer(self, question: str):
        # 1. Retrieve relevant contexts
        docs = vector_store_manager.search(question)
        
        if not docs:
            return "I don't have enough information from the document."

        context_text = "\n\n".join([doc.page_content for doc in docs])

        # 2. Format Prompt
        formatted_prompt = self.prompt.format(context=context_text, question=question)

        # 3. Generate response
        response = self.llm.invoke(formatted_prompt)
        
        return response.content

rag_pipeline = RAGPipeline()
