"""Pydantic schemas for API request/response models."""

from typing import List, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request model for lore queries."""
    
    query: str = Field(..., description="Natural language query about the lore")
    n_results: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of results to return",
    )
    min_relevance: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum relevance score threshold",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "query": "What is the history of the Elven kingdoms?",
                    "n_results": 5,
                    "min_relevance": 0.3,
                }
            ]
        }
    }


class SourceSnippet(BaseModel):
    """A snippet from a source document with relevance information."""
    
    content: str = Field(..., description="The text content of the snippet")
    source: str = Field(..., description="Source file path")
    chunk_index: int = Field(..., description="Index of this chunk within the source")
    relevance_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Relevance score (higher is more relevant)",
    )


class QueryResponse(BaseModel):
    """Response model for lore queries."""
    
    query: str = Field(..., description="The original query")
    snippets: List[SourceSnippet] = Field(
        default_factory=list,
        description="Relevant snippets from the lore",
    )
    total_results: int = Field(..., description="Number of results returned")


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""
    
    status: str = Field(..., description="Health status: healthy, degraded, or unhealthy")
    version: str = Field(..., description="API version")
    uptime_seconds: float = Field(..., description="Server uptime in seconds")
    chroma_connected: bool = Field(..., description="Whether ChromaDB connection is active")


class CollectionStats(BaseModel):
    """Statistics about the lore collection."""
    
    collection_name: str = Field(..., description="Name of the ChromaDB collection")
    total_chunks: int = Field(..., description="Total number of text chunks")
    unique_sources: int = Field(..., description="Number of unique source documents")
    embedding_model: str = Field(..., description="Name of the embedding model used")


class IngestRequest(BaseModel):
    """Request model for ingesting new lore documents."""
    
    directory: str = Field(..., description="Path to directory containing markdown files")
    recursive: bool = Field(
        default=True,
        description="Whether to search subdirectories",
    )


class IngestResponse(BaseModel):
    """Response model for ingestion operations."""
    
    files_processed: int = Field(..., description="Number of files processed")
    chunks_created: int = Field(..., description="Number of chunks created")
    errors: List[str] = Field(
        default_factory=list,
        description="List of error messages if any",
    )
