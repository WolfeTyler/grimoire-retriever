"""Document retrieval from ChromaDB."""

import logging
from typing import Optional

import chromadb

from .config import settings
from .embeddings import EmbeddingService
from .schemas import RetrievalResult, SourceSnippet
from .utils import (
    RetrievalError,
    retry_with_backoff,
    timing_decorator,
    normalize_query,
    truncate_text,
)

logger = logging.getLogger(__name__)


class LoreRetriever:
    """Retrieves relevant lore snippets from ChromaDB."""
    
    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        collection_name: Optional[str] = None,
    ):
        """Initialize the retriever.
        
        Args:
            embedding_service: Service for generating embeddings
            collection_name: Name of the ChromaDB collection
        """
        self.embedding_service = embedding_service or EmbeddingService()
        self.collection_name = collection_name or settings.collection_name
        
        self._client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
        self._collection = self._get_or_create_collection()
        
        logger.info(f"LoreRetriever initialized with collection '{self.collection_name}'")
    
    def _get_or_create_collection(self) -> chromadb.Collection:
        """Get or create the ChromaDB collection."""
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
    
    @timing_decorator
    @retry_with_backoff(max_retries=2, exceptions=(Exception,))
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> RetrievalResult:
        """Retrieve relevant lore snippets for a query.
        
        Args:
            query: Natural language query
            top_k: Maximum number of results to return
            min_score: Minimum similarity score threshold
            
        Returns:
            RetrievalResult containing matching snippets
            
        Raises:
            RetrievalError: If retrieval fails
        """
        top_k = top_k or settings.top_k
        min_score = min_score if min_score is not None else settings.min_similarity_score
        
        # Normalize the query
        normalized_query = normalize_query(query)
        if not normalized_query:
            raise RetrievalError("Query cannot be empty")
        
        logger.debug(f"Retrieving top {top_k} results for query: {truncate_text(normalized_query, 100)}")
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_service.embed_query(normalized_query)
            
            # Query ChromaDB
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
            
            # Process results
            snippets = self._process_results(results, min_score)
            
            logger.info(f"Retrieved {len(snippets)} relevant snippets for query")
            
            return RetrievalResult(
                query=query,
                snippets=snippets,
                total_results=len(snippets),
            )
            
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            raise RetrievalError(f"Failed to retrieve documents: {e}") from e
    
    def _process_results(
        self,
        results: dict,
        min_score: float,
    ) -> list[SourceSnippet]:
        """Process raw ChromaDB results into SourceSnippets.
        
        Args:
            results: Raw results from ChromaDB query
            min_score: Minimum similarity score threshold
            
        Returns:
            List of SourceSnippet objects
        """
        snippets = []
        
        if not results["documents"] or not results["documents"][0]:
            return snippets
        
        documents = results["documents"][0]
        metadatas = results["metadatas"][0] if results["metadatas"] else [{}] * len(documents)
        distances = results["distances"][0] if results["distances"] else [0.0] * len(documents)
        
        for doc, metadata, distance in zip(documents, metadatas, distances):
            # Convert distance to similarity score (ChromaDB uses L2/cosine distance)
            score = 1.0 - distance
            
            if score < min_score:
                continue
            
            snippet = SourceSnippet(
                content=doc,
                source=metadata.get("source", "unknown"),
                chunk_index=metadata.get("chunk_index", 0),
                score=score,
                metadata=metadata,
            )
            snippets.append(snippet)
        
        return snippets
    
    def get_collection_stats(self) -> dict:
        """Get statistics about the collection.
        
        Returns:
            Dictionary containing collection statistics
        """
        return {
            "name": self.collection_name,
            "count": self._collection.count(),
        }
    
    def clear_collection(self) -> None:
        """Clear all documents from the collection."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._get_or_create_collection()
        logger.info(f"Cleared collection '{self.collection_name}'")
