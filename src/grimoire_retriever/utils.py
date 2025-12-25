"""Common utilities for grimoire-retriever."""

import logging
import time
from functools import wraps
from typing import Any, Callable, TypeVar, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

T = TypeVar("T")


class GrimoireError(Exception):
    """Base exception for grimoire-retriever."""
    pass


class IngestionError(GrimoireError):
    """Error during document ingestion."""
    pass


class RetrievalError(GrimoireError):
    """Error during document retrieval."""
    pass


class EmbeddingError(GrimoireError):
    """Error during embedding generation."""
    pass


class SynthesisError(GrimoireError):
    """Error during answer synthesis."""
    pass


def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    exceptions: tuple = (Exception,),
) -> Callable:
    """Decorator for retrying functions with exponential backoff.
    
    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay between retries in seconds
        max_delay: Maximum delay between retries in seconds
        exceptions: Tuple of exceptions to catch and retry
        
    Returns:
        Decorated function with retry logic
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            last_exception: Optional[Exception] = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        delay = min(base_delay * (2 ** attempt), max_delay)
                        logger.warning(
                            f"{func.__name__} failed (attempt {attempt + 1}/{max_retries + 1}): {e}. "
                            f"Retrying in {delay:.1f}s..."
                        )
                        time.sleep(delay)
                    else:
                        logger.error(
                            f"{func.__name__} failed after {max_retries + 1} attempts: {e}"
                        )
            
            raise last_exception  # type: ignore
        
        return wrapper
    return decorator


def timing_decorator(func: Callable[..., T]) -> Callable[..., T]:
    """Decorator to log function execution time."""
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> T:
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start_time
        logger.debug(f"{func.__name__} completed in {elapsed:.3f}s")
        return result
    return wrapper


def validate_markdown_path(path: Path) -> Path:
    """Validate that a path points to a valid markdown file.
    
    Args:
        path: Path to validate
        
    Returns:
        Validated Path object
        
    Raises:
        IngestionError: If path is invalid
    """
    if not path.exists():
        raise IngestionError(f"File not found: {path}")
    
    if not path.is_file():
        raise IngestionError(f"Not a file: {path}")
    
    if path.suffix.lower() not in (".md", ".markdown"):
        raise IngestionError(f"Not a markdown file: {path}")
    
    return path


def truncate_text(text: str, max_length: int = 500, suffix: str = "...") -> str:
    """Truncate text to a maximum length.
    
    Args:
        text: Text to truncate
        max_length: Maximum length including suffix
        suffix: String to append if truncated
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    
    return text[:max_length - len(suffix)].rsplit(" ", 1)[0] + suffix


def normalize_query(query: str) -> str:
    """Normalize a search query.
    
    Args:
        query: Raw query string
        
    Returns:
        Normalized query string
    """
    # Strip whitespace and normalize spaces
    query = " ".join(query.split())
    
    # Remove leading/trailing punctuation that might affect search
    query = query.strip("?!.")
    
    return query


def format_source_citation(source: str, chunk_index: int) -> str:
    """Format a source citation string.
    
    Args:
        source: Source document name
        chunk_index: Index of the chunk within the document
        
    Returns:
        Formatted citation string
    """
    return f"[{source}#{chunk_index}]"
