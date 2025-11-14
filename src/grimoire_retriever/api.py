"""FastAPI application for lore retrieval."""

import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .retriever import LoreRetriever
from .schemas import (
    QueryRequest,
    QueryResponse,
    HealthResponse,
    CollectionStats,
    SourceSnippet,
)


retriever: Optional[LoreRetriever] = None
start_time: float = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    global retriever, start_time
    start_time = time.time()
    retriever = LoreRetriever(
        collection_name=settings.collection_name,
        persist_directory=settings.chroma_persist_directory,
    )
    yield
    retriever = None


app = FastAPI(
    title="Grimoire Retriever",
    description="A RAG-powered lore notes search utility for fantasy world-building content",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check API health status."""
    global start_time
    uptime = time.time() - start_time if start_time > 0 else 0
    
    chroma_connected = False
    if retriever is not None:
        try:
            retriever.collection.count()
            chroma_connected = True
        except Exception:
            chroma_connected = False
    
    return HealthResponse(
        status="healthy" if chroma_connected else "degraded",
        version="0.1.0",
        uptime_seconds=uptime,
        chroma_connected=chroma_connected,
    )


@app.get("/stats", response_model=CollectionStats)
async def get_collection_stats() -> CollectionStats:
    """Get statistics about the lore collection."""
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever not initialized")
    
    try:
        count = retriever.collection.count()
        
        # Get sample of documents to extract unique sources
        unique_sources = set()
        if count > 0:
            results = retriever.collection.get(
                limit=min(count, 1000),
                include=["metadatas"]
            )
            if results and results.get("metadatas"):
                for metadata in results["metadatas"]:
                    if metadata and "source" in metadata:
                        unique_sources.add(metadata["source"])
        
        return CollectionStats(
            collection_name=settings.collection_name,
            total_chunks=count,
            unique_sources=len(unique_sources),
            embedding_model=settings.embedding_model,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")


@app.post("/query", response_model=QueryResponse)
async def query_lore(
    request: QueryRequest,
) -> QueryResponse:
    """Query the lore database with a natural language question."""
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever not initialized")
    
    try:
        results = retriever.query(
            query_text=request.query,
            n_results=request.n_results,
            min_relevance=request.min_relevance,
        )
        
        snippets = [
            SourceSnippet(
                content=r["content"],
                source=r["source"],
                chunk_index=r["chunk_index"],
                relevance_score=r["relevance_score"],
            )
            for r in results
        ]
        
        return QueryResponse(
            query=request.query,
            snippets=snippets,
            total_results=len(snippets),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.get("/search", response_model=QueryResponse)
async def search_lore(
    q: str = Query(..., description="Search query"),
    n: int = Query(default=5, ge=1, le=20, description="Number of results"),
    min_relevance: float = Query(default=0.0, ge=0.0, le=1.0, description="Minimum relevance score"),
) -> QueryResponse:
    """Search lore using GET request with query parameters."""
    request = QueryRequest(query=q, n_results=n, min_relevance=min_relevance)
    return await query_lore(request)
