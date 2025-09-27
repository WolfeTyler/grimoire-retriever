"""Data models for the Grimoire Retriever."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from uuid import uuid4


@dataclass
class LoreChunk:
    """Represents a chunk of lore content with metadata."""
    
    content: str
    source_file: str
    chunk_index: int
    id: str = field(default_factory=lambda: str(uuid4()))
    heading: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    
    def to_metadata(self) -> dict:
        """Convert chunk metadata to a dictionary for ChromaDB storage."""
        return {
            "source_file": self.source_file,
            "chunk_index": self.chunk_index,
            "heading": self.heading or "",
            "created_at": self.created_at.isoformat(),
        }


@dataclass
class SourceSnippet:
    """A source snippet with citation information."""
    
    content: str
    source_file: str
    heading: Optional[str] = None
    relevance_score: float = 0.0
    
    def format_citation(self) -> str:
        """Format the citation for display."""
        if self.heading:
            return f"[{self.source_file} > {self.heading}]"
        return f"[{self.source_file}]"


@dataclass
class QueryResult:
    """Result of a lore query with answer and sources."""
    
    query: str
    answer: str
    sources: list[SourceSnippet] = field(default_factory=list)
    processing_time_ms: float = 0.0
    
    def has_sources(self) -> bool:
        """Check if the result has any sources."""
        return len(self.sources) > 0
