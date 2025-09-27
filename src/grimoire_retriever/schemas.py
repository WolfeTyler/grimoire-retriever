"""Pydantic schemas for API request/response validation."""

from pydantic import BaseModel, Field
from typing import Optional


class QueryRequest(BaseModel):
    """Request schema for lore queries."""
    
    question: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="Natural language question about the lore",
        examples=["What are the origins of the Shadowfell?"]
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of source snippets to retrieve"
    )
    min_relevance: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum relevance score for sources"
    )


class SourceSnippetResponse(BaseModel):
    """Response schema for a source snippet."""
    
    content: str = Field(..., description="The source text snippet")
    source_file: str = Field(..., description="Original file containing this snippet")
    heading: Optional[str] = Field(None, description="Section heading if available")
    relevance_score: float = Field(..., description="Relevance score from 0 to 1")
    citation: str = Field(..., description="Formatted citation string")


class QueryResponse(BaseModel):
    """Response schema for lore queries."""
    
    query: str = Field(..., description="The original query")
    answer: str = Field(..., description="Generated answer based on sources")
    sources: list[SourceSnippetResponse] = Field(
        default_factory=list,
        description="Source snippets supporting the answer"
    )
    processing_time_ms: float = Field(..., description="Query processing time in milliseconds")
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "What are the origins of the Shadowfell?",
                "answer": "The Shadowfell was created when...",
                "sources": [
                    {
                        "content": "The Shadowfell emerged from the echoes of death...",
                        "source_file": "planes/shadowfell.md",
                        "heading": "Origins",
                        "relevance_score": 0.92,
                        "citation": "[planes/shadowfell.md > Origins]"
                    }
                ],
                "processing_time_ms": 145.3
            }
        }


class IngestRequest(BaseModel):
    """Request schema for ingesting lore files."""
    
    directory: str = Field(
        ...,
        description="Path to directory containing markdown lore files"
    )
    recursive: bool = Field(
        default=True,
        description="Whether to recursively scan subdirectories"
    )
    clear_existing: bool = Field(
        default=False,
        description="Whether to clear existing data before ingesting"
    )


class IngestResponse(BaseModel):
    """Response schema for ingest operations."""
    
    files_processed: int = Field(..., description="Number of files processed")
    chunks_created: int = Field(..., description="Total chunks created")
    errors: list[str] = Field(default_factory=list, description="Any errors encountered")
    processing_time_ms: float = Field(..., description="Total processing time in milliseconds")


class HealthResponse(BaseModel):
    """Response schema for health check endpoint."""
    
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    collection_count: int = Field(..., description="Number of documents in collection")
