"""Pydantic schemas for API request/response validation."""

from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List


class QueryRequest(BaseModel):
    """Request schema for lore queries."""
    
    query: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Natural language query to search the lore"
    )
    n_results: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of results to return"
    )
    min_relevance: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum relevance score threshold"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "What is the history of the elven kingdom?",
                "n_results": 5,
                "min_relevance": 0.3
            }
        }


class Citation(BaseModel):
    """A citation from a source document."""
    
    content: str = Field(
        ...,
        description="The text content of the cited passage"
    )
    source_file: str = Field(
        ...,
        description="Path to the source markdown file"
    )
    chunk_index: int = Field(
        ...,
        description="Index of the chunk within the source file"
    )
    relevance_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Semantic similarity score"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional metadata from the source document"
    )


class QueryResponse(BaseModel):
    """Response schema for lore queries."""
    
    query: str = Field(
        ...,
        description="The original query"
    )
    answer: str = Field(
        ...,
        description="Summary answer based on retrieved content"
    )
    citations: List[Citation] = Field(
        default_factory=list,
        description="List of cited passages with source information"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "What is the history of the elven kingdom?",
                "answer": "Found 3 relevant passage(s) from your lore collection.",
                "citations": [
                    {
                        "content": "The Elven Kingdom of Sylvaneth was founded in the Third Age...",
                        "source_file": "lore/elves/history.md",
                        "chunk_index": 0,
                        "relevance_score": 0.89,
                        "metadata": {"title": "History of Sylvaneth"}
                    }
                ]
            }
        }


class HealthResponse(BaseModel):
    """Response schema for health check endpoint."""
    
    status: str = Field(
        ...,
        description="Health status: 'healthy' or 'unhealthy'"
    )
    retriever_ready: bool = Field(
        ...,
        description="Whether the retriever is initialized and ready"
    )
    collection_size: int = Field(
        default=0,
        description="Number of chunks in the collection"
    )


class IngestRequest(BaseModel):
    """Request schema for ingesting lore documents."""
    
    directory: str = Field(
        ...,
        description="Path to directory containing markdown files"
    )
    recursive: bool = Field(
        default=True,
        description="Whether to search subdirectories"
    )
    clear_existing: bool = Field(
        default=False,
        description="Whether to clear existing documents before ingesting"
    )


class IngestResponse(BaseModel):
    """Response schema for ingest operations."""
    
    files_processed: int = Field(
        ...,
        description="Number of files successfully processed"
    )
    chunks_created: int = Field(
        ...,
        description="Total number of chunks created"
    )
    errors: List[str] = Field(
        default_factory=list,
        description="List of any errors encountered"
    )
