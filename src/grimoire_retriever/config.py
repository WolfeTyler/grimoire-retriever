"""Configuration management for Grimoire Retriever."""

from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="GRIMOIRE_",
        case_sensitive=False,
    )

    # Embedding model configuration
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence transformer model for embeddings",
    )

    # ChromaDB configuration
    chroma_persist_dir: Path = Field(
        default=Path("./data/chroma"),
        description="Directory for ChromaDB persistence",
    )
    chroma_collection_name: str = Field(
        default="grimoire_lore",
        description="Name of the ChromaDB collection",
    )

    # Chunking configuration
    chunk_size: int = Field(
        default=512,
        description="Maximum size of text chunks in characters",
    )
    chunk_overlap: int = Field(
        default=50,
        description="Overlap between consecutive chunks",
    )

    # API configuration
    api_host: str = Field(
        default="0.0.0.0",
        description="Host to bind the API server",
    )
    api_port: int = Field(
        default=8000,
        description="Port for the API server",
    )

    # Retrieval configuration
    default_top_k: int = Field(
        default=5,
        description="Default number of results to return",
    )
    max_top_k: int = Field(
        default=20,
        description="Maximum allowed top_k value",
    )

    # Lore notes directory
    lore_notes_dir: Optional[Path] = Field(
        default=None,
        description="Directory containing markdown lore notes",
    )


def get_settings() -> Settings:
    """Get application settings singleton."""
    return Settings()


# Global settings instance
settings = get_settings()
