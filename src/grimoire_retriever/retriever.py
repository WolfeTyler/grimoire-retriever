"""Retriever module for querying lore from ChromaDB."""

import logging
from typing import Optional

import chromadb
from chromadb.config import Settings

from .config import settings
from .embeddings import EmbeddingGenerator
from .schemas import RetrievalResult, SourceSnippet

logger = logging.getLogger(__name__)


class LoreRetriever:
    """Retrieves relevant lore snippets from ChromaDB."""

    def __init__(
        self,
        collection_name: str = "grimoire_lore",
        persist_directory: Optional[str] = None,
    ):
        """Initialize the retriever.

        Args:
            collection_name: Name of the ChromaDB collection.
            persist_directory: Directory for ChromaDB persistence.
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory or settings.chroma_persist_directory

        try:
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(anonymized_telemetry=False),
            )
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB client: {e}")
            raise RuntimeError(f"Could not connect to ChromaDB: {e}") from e

        self.embedding_generator = EmbeddingGenerator()
        self._collection = None

    @property
    def collection(self):
        """Get or create the ChromaDB collection."""
        if self._collection is None:
            try:
                self._collection = self.client.get_collection(name=self.collection_name)
            except Exception as e:
                logger.warning(f"Collection '{self.collection_name}' not found: {e}")
                raise ValueError(
                    f"Collection '{self.collection_name}' does not exist. "
                    "Please run ingestion first."
                ) from e
        return self._collection

    def retrieve(
        self,
        query: str,
        n_results: int = 5,
        min_score: float = 0.0,
    ) -> RetrievalResult:
        """Retrieve relevant lore snippets for a query.

        Args:
            query: Natural language query.
            n_results: Maximum number of results to return.
            min_score: Minimum similarity score threshold (0-1).

        Returns:
            RetrievalResult containing matched snippets.
        """
        if not query or not query.strip():
            logger.warning("Empty query received")
            return RetrievalResult(
                query=query,
                snippets=[],
                total_results=0,
            )

        query = query.strip()
        logger.info(f"Retrieving lore for query: {query[:50]}...")

        try:
            query_embedding = self.embedding_generator.generate(query)
        except Exception as e:
            logger.error(f"Failed to generate query embedding: {e}")
            raise RuntimeError(f"Embedding generation failed: {e}") from e

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.error(f"ChromaDB query failed: {e}")
            raise RuntimeError(f"Database query failed: {e}") from e

        snippets = []

        # Handle empty results
        if not results or not results.get("ids") or not results["ids"][0]:
            logger.info(f"No results found for query: {query[:50]}...")
            return RetrievalResult(
                query=query,
                snippets=[],
                total_results=0,
            )

        ids = results["ids"][0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for i, doc_id in enumerate(ids):
            # Convert distance to similarity score (ChromaDB uses L2 distance)
            # Lower distance = higher similarity
            distance = distances[i] if i < len(distances) else 0
            score = 1.0 / (1.0 + distance)

            if score < min_score:
                continue

            document = documents[i] if i < len(documents) else ""
            metadata = metadatas[i] if i < len(metadatas) else {}

            if not document:
                logger.warning(f"Empty document for id {doc_id}, skipping")
                continue

            snippet = SourceSnippet(
                id=doc_id,
                content=document,
                source_file=metadata.get("source_file", "unknown"),
                chunk_index=metadata.get("chunk_index", 0),
                score=score,
                metadata=metadata,
            )
            snippets.append(snippet)

        logger.info(f"Retrieved {len(snippets)} snippets for query")

        return RetrievalResult(
            query=query,
            snippets=snippets,
            total_results=len(snippets),
        )

    def get_collection_stats(self) -> dict:
        """Get statistics about the collection.

        Returns:
            Dictionary with collection statistics.
        """
        try:
            count = self.collection.count()
            return {
                "collection_name": self.collection_name,
                "document_count": count,
                "persist_directory": self.persist_directory,
            }
        except ValueError:
            return {
                "collection_name": self.collection_name,
                "document_count": 0,
                "persist_directory": self.persist_directory,
                "error": "Collection not found",
            }
        except Exception as e:
            logger.error(f"Failed to get collection stats: {e}")
            return {
                "collection_name": self.collection_name,
                "error": str(e),
            }
