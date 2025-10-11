"""Pydantic schemas for API requests and responses."""

from typing import Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request schema for lore queries."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Natural language query about the lore",
    )
    n_results: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of results to return",
    )
    min_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score threshold",
    )


class CitedSnippet(BaseModel):
    """A retrieved lore snippet with source citation."""

    chunk_id: str = Field(..., description="Unique identifier for this chunk")
    content: str = Field(..., description="The text content of the snippet")
    source_file: str = Field(..., description="Source markdown file name")
    heading: Optional[str] = Field(
        None, description="Section heading if available"
    )
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Similarity score (0-1)",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "chunk_id": "elven_kingdoms_chunk_3",
                "content": "The Silverwood Elves have maintained their ancient traditions...",
                "source_file": "elven_kingdoms.md",
                "heading": "Silverwood Culture",
                "score": 0.8542,
            }
        }


class SearchResult(BaseModel):
    """Response schema for lore search results."""

    query: str = Field(..., description="The original search query")
    snippets: list[CitedSnippet] = Field(
        default_factory=list,
        description="List of matching lore snippets with citations",
    )
    total_results: int = Field(..., description="Total number of results found")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What are the customs of the forest elves?",
                "snippets": [
                    {
                        "chunk_id": "elven_kingdoms_chunk_3",
                        "content": "The Silverwood Elves have maintained their ancient traditions...",
                        "source_file": "elven_kingdoms.md",
                        "heading": "Silverwood Culture",
                        "score": 0.8542,
                    }
                ],
                "total_results": 1,
            }
        }


class IngestRequest(BaseModel):
    """Request schema for ingesting lore documents."""

    directory: str = Field(
        ...,
        description="Path to directory containing markdown lore files",
    )
    recursive: bool = Field(
        default=True,
        description="Whether to search subdirectories",
    )


class IngestResult(BaseModel):
    """Response schema for ingest operations."""

    files_processed: int = Field(..., description="Number of files processed")
    chunks_created: int = Field(..., description="Number of chunks created")
    errors: list[str] = Field(
        default_factory=list,
        description="List of any errors encountered",
    )


class HealthResponse(BaseModel):
    """Response schema for health check endpoint."""

    status: str = Field(..., description="Service status")
    collection_name: str = Field(..., description="Active collection name")
    document_count: int = Field(..., description="Number of indexed documents")
