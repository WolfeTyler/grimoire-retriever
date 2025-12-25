"""Embedding generation service."""

import logging
from typing import Optional

from sentence_transformers import SentenceTransformer

from .config import settings
from .utils import EmbeddingError, retry_with_backoff, timing_decorator

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating text embeddings."""
    
    _instance: Optional["EmbeddingService"] = None
    _model: Optional[SentenceTransformer] = None
    
    def __new__(cls, model_name: Optional[str] = None) -> "EmbeddingService":
        """Implement singleton pattern for model efficiency."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, model_name: Optional[str] = None):
        """Initialize the embedding service.
        
        Args:
            model_name: Name of the sentence-transformers model to use
        """
        self.model_name = model_name or settings.embedding_model
        
        if EmbeddingService._model is None:
            self._load_model()
    
    @timing_decorator
    def _load_model(self) -> None:
        """Load the embedding model."""
        logger.info(f"Loading embedding model: {self.model_name}")
        try:
            EmbeddingService._model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded successfully")
        except Exception as e:
            raise EmbeddingError(f"Failed to load embedding model: {e}") from e
    
    @property
    def model(self) -> SentenceTransformer:
        """Get the loaded model."""
        if EmbeddingService._model is None:
            self._load_model()
        return EmbeddingService._model  # type: ignore
    
    @retry_with_backoff(max_retries=2, exceptions=(Exception,))
    def embed_query(self, text: str) -> list[float]:
        """Generate embedding for a query text.
        
        Args:
            text: Query text to embed
            
        Returns:
            List of floats representing the embedding
            
        Raises:
            EmbeddingError: If embedding generation fails
        """
        if not text or not text.strip():
            raise EmbeddingError("Cannot embed empty text")
        
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        except Exception as e:
            raise EmbeddingError(f"Failed to generate embedding: {e}") from e
    
    @timing_decorator
    @retry_with_backoff(max_retries=2, exceptions=(Exception,))
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple documents.
        
        Args:
            texts: List of document texts to embed
            
        Returns:
            List of embeddings, one per document
            
        Raises:
            EmbeddingError: If embedding generation fails
        """
        if not texts:
            return []
        
        # Filter out empty texts
        valid_texts = [t for t in texts if t and t.strip()]
        if len(valid_texts) != len(texts):
            logger.warning(
                f"Filtered out {len(texts) - len(valid_texts)} empty texts from batch"
            )
        
        if not valid_texts:
            raise EmbeddingError("No valid texts to embed")
        
        try:
            logger.debug(f"Generating embeddings for {len(valid_texts)} documents")
            embeddings = self.model.encode(
                valid_texts,
                convert_to_numpy=True,
                show_progress_bar=len(valid_texts) > 10,
                batch_size=settings.embedding_batch_size,
            )
            return embeddings.tolist()
        except Exception as e:
            raise EmbeddingError(f"Failed to generate embeddings: {e}") from e
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by the model.
        
        Returns:
            Integer dimension of embedding vectors
        """
        return self.model.get_sentence_embedding_dimension()
