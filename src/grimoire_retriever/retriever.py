"""Retriever module for querying lore from ChromaDB."""

import logging
from typing import Optional

import chromadb
from chromadb.config import Settings

from .config import settings
from .embeddings import EmbeddingModel
from .schemas import RetrievalResult, SourceSnippet

logger = logging.getLogger(__name__)


class LoreRetriever:
    """Retrieves relevant lore snippets from ChromaDB."""

    def __init__(
        self,
        collection_name: Optional[str] = None,
        persist_directory: Optional[str] = None,
    ):
        """Initialize the retriever with ChromaDB connection.

        Args:
            collection_name: Name of the ChromaDB collection.
            persist_directory: Directory where ChromaDB data is stored.
        """
        self.collection_name = collection_name or settings.collection_name
        self.persist_directory = persist_directory or settings.chroma_persist_directory

        self._client: Optional[chromadb.Client] = None
        self._collection: Optional[chromadb.Collection] = None
        self._embedding_model: Optional[EmbeddingModel] = None

    @property
    def client(self) -> chromadb.Client:
        """Lazy-load ChromaDB client."""
        if self._client is None:
            self._client = chromadb.Client(
                Settings(
                    chroma_db_impl="duckdb+parquet",
                    persist_directory=self.persist_directory,
                    anonymized_telemetry=False,
                )
            )
        return self._client

    @property
    def collection(self) -> chromadb.Collection:
        """Lazy-load ChromaDB collection."""
        if self._collection is None:
            try:
                self._collection = self.client.get_collection(name=self.collection_name)
            except Exception as e:
                logger.error(f"Failed to get collection '{self.collection_name}': {e}")
                raise ValueError(
                    f"Collection '{self.collection_name}' not found. "
                    "Please ingest some lore documents first."
                ) from e
        return self._collection

    @property
    def embedding_model(self) -> EmbeddingModel:
        """Lazy-load embedding model."""
        if self._embedding_model is None:
            self._embedding_model = EmbeddingModel()
        return self._embedding_model

    def retrieve(
        self,
        query: str,
        n_results: int = 5,
        min_relevance_score: float = 0.0,
    ) -> RetrievalResult:
        """Retrieve relevant lore snippets for a query.

        Args:
            query: Natural language query about lore.
            n_results: Maximum number of results to return.
            min_relevance_score: Minimum relevance score threshold (0-1).

        Returns:
            RetrievalResult containing matched snippets with sources.
        """
        if not query or not query.strip():
            logger.warning("Empty query received")
            return RetrievalResult(
                query=query,
                snippets=[],
                total_found=0,
            )

        query = query.strip()
        logger.info(f"Retrieving lore for query: {query[:50]}...")

        try:
            query_embedding = self.embedding_model.embed_query(query)
        except Exception as e:
            logger.error(f"Failed to generate query embedding: {e}")
            raise RuntimeError("Failed to process query") from e

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.error(f"ChromaDB query failed: {e}")
            raise RuntimeError("Failed to search lore database") from e

        snippets = self._process_results(results, min_relevance_score)

        logger.info(f"Found {len(snippets)} relevant snippets")

        return RetrievalResult(
            query=query,
            snippets=snippets,
            total_found=len(snippets),
        )

    def _process_results(
        self,
        results: dict,
        min_relevance_score: float,
    ) -> list[SourceSnippet]:
        """Process ChromaDB results into SourceSnippet objects.

        Args:
            results: Raw results from ChromaDB query.
            min_relevance_score: Minimum relevance score threshold.

        Returns:
            List of SourceSnippet objects.
        """
        snippets = []

        # Handle empty results
        if not results or not results.get("documents"):
            logger.debug("No documents found in results")
            return snippets

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        # Validate result arrays have matching lengths
        if not (len(documents) == len(metadatas) == len(distances)):
            logger.warning("Mismatched result array lengths, processing available data")
            min_len = min(len(documents), len(metadatas), len(distances))
            documents = documents[:min_len]
            metadatas = metadatas[:min_len]
            distances = distances[:min_len]

        for doc, metadata, distance in zip(documents, metadatas, distances):
            # Handle None or empty documents
            if not doc:
                logger.debug("Skipping empty document")
                continue

            # Convert distance to relevance score (assuming cosine distance)
            # Cosine distance ranges from 0 (identical) to 2 (opposite)
            relevance_score = max(0.0, 1.0 - (distance / 2.0))

            if relevance_score < min_relevance_score:
                logger.debug(
                    f"Skipping result with score {relevance_score:.3f} "
                    f"(threshold: {min_relevance_score})"
                )
                continue

            # Safely extract metadata with defaults
            metadata = metadata or {}
            snippet = SourceSnippet(
                content=doc,
                source_file=metadata.get("source_file", "unknown"),
                chunk_index=metadata.get("chunk_index", 0),
                relevance_score=relevance_score,
                metadata={
                    k: v for k, v in metadata.items()
                    if k not in ("source_file", "chunk_index")
                },
            )
            snippets.append(snippet)

        return snippets

    def get_collection_stats(self) -> dict:
        """Get statistics about the current collection.

        Returns:
            Dictionary containing collection statistics.
        """
        try:
            count = self.collection.count()
            return {
                "collection_name": self.collection_name,
                "document_count": count,
                "persist_directory": self.persist_directory,
            }
        except ValueError as e:
            # Collection doesn't exist
            return {
                "collection_name": self.collection_name,
                "document_count": 0,
                "persist_directory": self.persist_directory,
                "error": str(e),
            }
        except Exception as e:
            logger.error(f"Failed to get collection stats: {e}")
            return {
                "collection_name": self.collection_name,
                "error": str(e),
            }
