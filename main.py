import os

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.ingestion import load_documents, chunk_documents
from app.vector_store import EmbeddingModel, VectorStore
from app.rag import answer_question


retriever = None


# Build the RAG system once, when the application starts
@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever

    try:
        # Load policy documents
        documents = load_documents()

        # Split documents into chunks
        chunks = chunk_documents(documents)

        if not chunks:
            raise RuntimeError("No policy document chunks were loaded.")

        # Load the embedding model
        embedding_model = EmbeddingModel()

        # Create the in-memory vector store and add the chunks
        vector_store = VectorStore(embedding_model)
        vector_store.add_documents(chunks)

        # Create the retriever (returns the 5 most relevant chunks)
        retriever = vector_store.get_retriever(k=5)

    except Exception as error:
        raise RuntimeError(
            f"Failed to initialize the RAG system: {error}"
        ) from error

    yield

    retriever = None


# Create the FastAPI application
app = FastAPI(
    title="Kestrel Nova Ltd - Company Policy Assistant",
    description="Answers employee questions using company policy documents with citations.",
    version="1.0.0",
    lifespan=lifespan
)


# Request format: {"question": "..."} with 1 to 1000 characters
class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=1000
    )


# Missing, empty or too-long question -> 422 with {"error": "..."}
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content={
            "error": "Question must be between 1 and 1000 characters."
        }
    )


# Any HTTPException -> {"error": "..."} instead of FastAPI's {"detail": "..."}
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": str(exc.detail)
        }
    )


# Health endpoint
@app.get("/health")
def health():
    return {"status": "ok"}


# Question-answering endpoint
@app.post("/ask")
def ask(request: AskRequest):

    # Reject questions that are only spaces
    if not request.question.strip():
        raise HTTPException(
            status_code=422,
            detail="Question must not be empty."
        )

    if retriever is None:
        raise HTTPException(
            status_code=500,
            detail="RAG system is not ready."
        )

    try:
        # Run the RAG pipeline
        result = answer_question(
            request.question,
            retriever
        )

        # Return the exact response structure from the contract
        return {
            "question": request.question,
            "answered": result["answered"],
            "answer": result["answer"],
            "citations": result["citations"]
        }

    except Exception as error:
        print(f"Error while answering: {error}")  # shows the real cause in your terminal
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the question."
        )


# Run the application with: python main.py
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000"))
    )
