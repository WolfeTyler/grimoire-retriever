"""FastAPI application for querying lore with natural language."""

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from typing import Optional
import logging

from .schemas import QueryRequest, QueryResponse, Citation, HealthResponse
from .retriever import LoreRetriever
from .config import settings

logger = logging.getLogger(__name__)

# Global retriever instance
_retriever: Optional[LoreRetriever] = None


def get_retriever() -> LoreRetriever:
    """Dependency to get the retriever instance."""
    if _retriever is None:
        raise HTTPException(
            status_code=503,
            detail="Retriever not initialized. Please try again later."
        )
    return _retriever


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup and shutdown."""
    global _retriever
    
    # Startup
    logger.info("Initializing Grimoire Retriever...")
    try:
        _retriever = LoreRetriever(
            collection_name=settings.collection_name,
            persist_directory=settings.chroma_persist_dir,
            model_name=settings.embedding_model
        )
        logger.info("Retriever initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize retriever: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down Grimoire Retriever...")
    _retriever = None


app = FastAPI(
    title="Grimoire Retriever",
    description="A RAG-powered lore notes search utility for fantasy world-building content",
    version="0.1.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check if the service is healthy and ready."""
    retriever_ready = _retriever is not None
    
    collection_size = 0
    if retriever_ready:
        try:
            collection_size = _retriever.get_collection_size()
        except Exception:
            retriever_ready = False
    
    return HealthResponse(
        status="healthy" if retriever_ready else "unhealthy",
        retriever_ready=retriever_ready,
        collection_size=collection_size
    )


@app.post("/query", response_model=QueryResponse)
async def query_lore(
    request: QueryRequest,
    retriever: LoreRetriever = Depends(get_retriever)
):
    """
    Query the lore database with a natural language question.
    
    Returns relevant passages with citations to source documents.
    """
    try:
        results = retriever.query(
            query_text=request.query,
            n_results=request.n_results,
            min_relevance=request.min_relevance
        )
        
        citations = []
        for result in results:
            citation = Citation(
                content=result.content,
                source_file=result.source_file,
                chunk_index=result.chunk_index,
                relevance_score=result.relevance_score,
                metadata=result.metadata
            )
            citations.append(citation)
        
        # Generate a simple answer summary
        if citations:
            answer = f"Found {len(citations)} relevant passage(s) from your lore collection."
        else:
            answer = "No relevant passages found for your query."
        
        return QueryResponse(
            query=request.query,
            answer=answer,
            citations=citations
        )
        
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process query: {str(e)}"
        )


@app.get("/collections/stats")
async def get_collection_stats(
    retriever: LoreRetriever = Depends(get_retriever)
):
    """Get statistics about the current lore collection."""
    try:
        size = retriever.get_collection_size()
        return {
            "collection_name": settings.collection_name,
            "total_chunks": size,
            "embedding_model": settings.embedding_model
        }
    except Exception as e:
        logger.error(f"Failed to get collection stats: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get collection stats: {str(e)}"
        )
