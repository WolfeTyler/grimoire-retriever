"""FastAPI endpoint for querying lore with natural language questions."""

import os
from typing import List, Optional

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

load_dotenv()

# Configuration
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
COLLECTION_NAME = "grimoire_lore"
DEFAULT_TOP_K = 5

app = FastAPI(
    title="Grimoire Retriever API",
    description="RAG-powered lore notes search with cited source snippets",
    version="0.1.0"
)

# Global instances (initialized on startup)
model: Optional[SentenceTransformer] = None
collection: Optional[chromadb.Collection] = None


class QueryRequest(BaseModel):
    """Request model for lore queries."""
    question: str = Field(..., description="Natural language question about your lore")
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20, description="Number of results to return")


class SourceCitation(BaseModel):
    """A cited source passage from the lore documents."""
    source_file: str
    title: str
    chunk_index: int
    snippet: str
    relevance_score: float


class QueryResponse(BaseModel):
    """Response model with cited sources."""
    question: str
    citations: List[SourceCitation]
    answer_context: str = Field(description="Combined context from top sources for answering")


@app.on_event("startup")
async def startup_event():
    """Initialize embedding model and ChromaDB connection on startup."""
    global model, collection
    
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    
    print(f"Connecting to ChromaDB at: {CHROMA_PERSIST_DIR}")
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
        print(f"Loaded collection with {collection.count()} documents")
    except Exception as e:
        print(f"Warning: Collection not found. Run ingestion first. Error: {e}")
        collection = None


@app.get("/health")
async def health_check():
    """Check API health and collection status."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "collection_loaded": collection is not None,
        "document_count": collection.count() if collection else 0
    }


@app.post("/query", response_model=QueryResponse)
async def query_lore(request: QueryRequest):
    """Query lore documents and return cited source snippets."""
    if collection is None:
        raise HTTPException(
            status_code=503,
            detail="Lore collection not initialized. Run ingestion first."
        )
    
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Embedding model not loaded."
        )
    
    # Generate query embedding
    query_embedding = model.encode(request.question).tolist()
    
    # Search ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=request.top_k,
        include=["documents", "metadatas", "distances"]
    )
    
    # Build citations from results
    citations = []
    for i in range(len(results["ids"][0])):
        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        # Convert distance to similarity score (assuming cosine distance)
        relevance_score = 1 - (distance / 2)  # Normalize to 0-1 range
        
        citations.append(SourceCitation(
            source_file=metadata.get("source_file", "unknown"),
            title=metadata.get("title", "Untitled"),
            chunk_index=metadata.get("chunk_index", 0),
            snippet=results["documents"][0][i],
            relevance_score=round(relevance_score, 4)
        ))
    
    # Combine top snippets for answer context
    answer_context = "\n\n---\n\n".join(
        f"[From: {c.title}]\n{c.snippet}" 
        for c in citations[:3]  # Top 3 for context
    )
    
    return QueryResponse(
        question=request.question,
        citations=citations,
        answer_context=answer_context
    )


@app.get("/stats")
async def get_stats():
    """Get statistics about the lore collection."""
    if collection is None:
        raise HTTPException(status_code=503, detail="Collection not initialized")
    
    return {
        "collection_name": COLLECTION_NAME,
        "total_chunks": collection.count(),
        "embedding_model": EMBEDDING_MODEL
    }
