"""Retriever module for semantic search over lore documents."""

from typing import Optional

import chromadb
from sentence_transformers import SentenceTransformer

from grimoire_retriever.config import settings
from grimoire_retriever.models import LoreChunk
from grimoire_retriever.schemas import SearchResult, CitedSnippet


class LoreRetriever:
    """Retrieves relevant lore chunks using semantic similarity search."""

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        """Initialize the retriever with ChromaDB and embedding model.

        Args:
            persist_directory: Directory for ChromaDB persistence.
            collection_name: Name of the ChromaDB collection.
            model_name: Name of the sentence-transformer model.
        """
        self.persist_directory = persist_directory or settings.chroma_persist_directory
        self.collection_name = collection_name or settings.collection_name
        self.model_name = model_name or settings.embedding_model

        self._client: Optional[chromadb.PersistentClient] = None
        self._collection: Optional[chromadb.Collection] = None
        self._embedding_model: Optional[SentenceTransformer] = None

    @property
    def client(self) -> chromadb.PersistentClient:
        """Lazy-load ChromaDB client."""
        if self._client is None:
            self._client = chromadb.PersistentClient(path=self.persist_directory)
        return self._client

    @property
    def collection(self) -> chromadb.Collection:
        """Lazy-load ChromaDB collection."""
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    @property
    def embedding_model(self) -> SentenceTransformer:
        """Lazy-load embedding model."""
        if self._embedding_model is None:
            self._embedding_model = SentenceTransformer(self.model_name)
        return self._embedding_model

    def embed_query(self, query: str) -> list[float]:
        """Generate embedding for a query string.

        Args:
            query: The search query.

        Returns:
            Embedding vector as list of floats.
        """
        embedding = self.embedding_model.encode(query, convert_to_numpy=True)
        return embedding.tolist()

    def search(
        self,
        query: str,
        n_results: int = 5,
        min_score: float = 0.0,
    ) -> SearchResult:
        """Search for relevant lore chunks.

        Args:
            query: Natural language search query.
            n_results: Maximum number of results to return.
            min_score: Minimum similarity score threshold (0-1).

        Returns:
            SearchResult containing query and matching snippets.
        """
        query_embedding = self.embed_query(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        snippets = []
        if results["ids"] and results["ids"][0]:
            for idx, chunk_id in enumerate(results["ids"][0]):
                # ChromaDB returns distances, convert to similarity score
                # For cosine distance: similarity = 1 - distance
                distance = results["distances"][0][idx] if results["distances"] else 0
                score = 1.0 - distance

                if score < min_score:
                    continue

                document = results["documents"][0][idx] if results["documents"] else ""
                metadata = results["metadatas"][0][idx] if results["metadatas"] else {}

                snippet = CitedSnippet(
                    chunk_id=chunk_id,
                    content=document,
                    source_file=metadata.get("source_file", "unknown"),
                    heading=metadata.get("heading"),
                    score=round(score, 4),
                )
                snippets.append(snippet)

        return SearchResult(
            query=query,
            snippets=snippets,
            total_results=len(snippets),
        )

    def get_chunk_by_id(self, chunk_id: str) -> Optional[LoreChunk]:
        """Retrieve a specific chunk by its ID.

        Args:
            chunk_id: The unique identifier of the chunk.

        Returns:
            LoreChunk if found, None otherwise.
        """
        result = self.collection.get(
            ids=[chunk_id],
            include=["documents", "metadatas", "embeddings"],
        )

        if not result["ids"]:
            return None

        metadata = result["metadatas"][0] if result["metadatas"] else {}
        document = result["documents"][0] if result["documents"] else ""
        embedding = result["embeddings"][0] if result["embeddings"] else None

        return LoreChunk(
            chunk_id=chunk_id,
            content=document,
            source_file=metadata.get("source_file", "unknown"),
            heading=metadata.get("heading"),
            chunk_index=metadata.get("chunk_index", 0),
            embedding=embedding,
        )

    def get_collection_stats(self) -> dict:
        """Get statistics about the indexed collection.

        Returns:
            Dictionary with collection statistics.
        """
        count = self.collection.count()
        return {
            "collection_name": self.collection_name,
            "document_count": count,
            "embedding_model": self.model_name,
        }


# Global retriever instance for convenience
_retriever: Optional[LoreRetriever] = None


def get_retriever() -> LoreRetriever:
    """Get or create the global retriever instance."""
    global _retriever
    if _retriever is None:
        _retriever = LoreRetriever()
    return _retriever
