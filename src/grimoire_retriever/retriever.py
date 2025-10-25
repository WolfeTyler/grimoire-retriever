"""Retriever module for querying lore from ChromaDB."""

from typing import List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from .config import settings
from .schemas import QueryResult, SourceSnippet
from .embeddings import get_embedding_service


class LoreRetriever:
    """Retrieves relevant lore snippets from the vector database."""
    
    def __init__(self, collection_name: Optional[str] = None):
        """Initialize the retriever with ChromaDB connection.
        
        Args:
            collection_name: Name of the collection to query. Defaults to settings value.
        """
        self.collection_name = collection_name or settings.collection_name
        self._client: Optional[chromadb.Client] = None
        self._collection = None
        self._embedding_service = get_embedding_service()
    
    @property
    def client(self) -> chromadb.Client:
        """Get or create the ChromaDB client."""
        if self._client is None:
            self._client = chromadb.PersistentClient(
                path=settings.chroma_persist_directory,
                settings=ChromaSettings(anonymized_telemetry=False)
            )
        return self._client
    
    @property
    def collection(self):
        """Get the ChromaDB collection."""
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        return self._collection
    
    def query(
        self,
        question: str,
        n_results: int = 5,
        min_relevance: float = 0.0
    ) -> QueryResult:
        """Query the lore database with a natural language question.
        
        Args:
            question: The question to search for.
            n_results: Maximum number of results to return.
            min_relevance: Minimum relevance score (0-1) to include results.
            
        Returns:
            QueryResult containing the question and relevant source snippets.
        """
        query_embedding = self._embedding_service.embed_text(question)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        snippets = []
        
        if results["documents"] and results["documents"][0]:
            for idx, doc in enumerate(results["documents"][0]):
                distance = results["distances"][0][idx] if results["distances"] else 0
                relevance = 1 - distance
                
                if relevance < min_relevance:
                    continue
                
                metadata = results["metadatas"][0][idx] if results["metadatas"] else {}
                
                snippet = SourceSnippet(
                    content=doc,
                    source_file=metadata.get("source_file", "unknown"),
                    chunk_index=metadata.get("chunk_index", 0),
                    relevance_score=relevance,
                    metadata=metadata
                )
                snippets.append(snippet)
        
        snippets.sort(key=lambda x: x.relevance_score, reverse=True)
        
        return QueryResult(
            question=question,
            snippets=snippets,
            total_results=len(snippets)
        )
    
    def get_similar_chunks(
        self,
        text: str,
        n_results: int = 5,
        exclude_source: Optional[str] = None
    ) -> List[SourceSnippet]:
        """Find chunks similar to the given text.
        
        Args:
            text: Text to find similar chunks for.
            n_results: Number of results to return.
            exclude_source: Source file to exclude from results.
            
        Returns:
            List of similar source snippets.
        """
        result = self.query(text, n_results=n_results * 2)
        
        snippets = result.snippets
        if exclude_source:
            snippets = [s for s in snippets if s.source_file != exclude_source]
        
        return snippets[:n_results]
    
    def collection_stats(self) -> dict:
        """Get statistics about the collection.
        
        Returns:
            Dictionary with collection statistics.
        """
        count = self.collection.count()
        return {
            "collection_name": self.collection_name,
            "total_chunks": count,
            "embedding_model": settings.embedding_model,
            "embedding_dimension": self._embedding_service.dimension
        }
