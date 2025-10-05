"""Configuration management for Grimoire Retriever."""

import os
import logging
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # ChromaDB settings
    chroma_persist_directory: str = "./data/chroma_db"
    chroma_collection_name: str = "grimoire_lore"
    
    # Embedding settings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    
    # Chunking settings
    chunk_size: int = 512
    chunk_overlap: int = 50
    
    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_debug: bool = False
    
    # Retrieval settings
    default_top_k: int = 5
    similarity_threshold: float = 0.3
    
    # Logging settings
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_file: Optional[str] = None
    
    # Data paths
    lore_notes_directory: str = "./data/lore_notes"
    
    class Config:
        env_file = ".env"
        env_prefix = "GRIMOIRE_"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


def setup_logging(settings: Optional[Settings] = None) -> logging.Logger:
    """Configure application logging.
    
    Args:
        settings: Optional settings instance. Uses default if not provided.
        
    Returns:
        Configured logger instance.
    """
    if settings is None:
        settings = get_settings()
    
    # Create logger
    logger = logging.getLogger("grimoire_retriever")
    logger.setLevel(getattr(logging, settings.log_level.upper()))
    
    # Remove existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(settings.log_format)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, settings.log_level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if settings.log_file:
        log_path = Path(settings.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(settings.log_file)
        file_handler.setLevel(getattr(logging, settings.log_level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def ensure_directories(settings: Optional[Settings] = None) -> None:
    """Ensure required directories exist.
    
    Args:
        settings: Optional settings instance. Uses default if not provided.
    """
    if settings is None:
        settings = get_settings()
    
    directories = [
        settings.chroma_persist_directory,
        settings.lore_notes_directory,
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


# Initialize logger on module import
logger = setup_logging()
