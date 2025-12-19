"""Tests for the retriever module."""

import pytest
from unittest.mock import Mock, patch, MagicMock

from grimoire_retriever.retriever import LoreRetriever
from grimoire_retriever.schemas import RetrievalResult


class TestLoreRetriever:
    """Tests for LoreRetriever class."""

    @pytest.fixture
    def mock_chroma_client(self):
        """Create a mock ChromaDB client."""
        with patch("grimoire_retriever.retriever.chromadb.PersistentClient") as mock:
            yield mock

    @pytest.fixture
    def mock_embedding_generator(self):
        """Create a mock embedding generator."""
        with patch("grimoire_retriever.retriever.EmbeddingGenerator") as mock:
            mock_instance = Mock()
            mock_instance.generate.return_value = [0.1] * 384
            mock.return_value = mock_instance
            yield mock_instance

    def test_retrieve_empty_query(self, mock_chroma_client, mock_embedding_generator):
        """Test that empty queries return empty results."""
        retriever = LoreRetriever()

        result = retriever.retrieve("")

        assert isinstance(result, RetrievalResult)
        assert result.snippets == []
        assert result.total_results == 0

    def test_retrieve_whitespace_query(self, mock_chroma_client, mock_embedding_generator):
        """Test that whitespace-only queries return empty results."""
        retriever = LoreRetriever()

        result = retriever.retrieve("   ")

        assert isinstance(result, RetrievalResult)
        assert result.snippets == []
        assert result.total_results == 0

    def test_retrieve_no_results(self, mock_chroma_client, mock_embedding_generator):
        """Test handling of queries that return no results."""
        mock_collection = Mock()
        mock_collection.query.return_value = {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }
        mock_chroma_client.return_value.get_collection.return_value = mock_collection

        retriever = LoreRetriever()
        result = retriever.retrieve("some query about dragons")

        assert isinstance(result, RetrievalResult)
        assert result.snippets == []
        assert result.total_results == 0

    def test_retrieve_with_results(self, mock_chroma_client, mock_embedding_generator):
        """Test successful retrieval with results."""
        mock_collection = Mock()
        mock_collection.query.return_value = {
            "ids": [["doc1", "doc2"]],
            "documents": [["Dragon lore content", "Elf history"]],
            "metadatas": [[
                {"source_file": "dragons.md", "chunk_index": 0},
                {"source_file": "elves.md", "chunk_index": 1},
            ]],
            "distances": [[0.5, 0.8]],
        }
        mock_chroma_client.return_value.get_collection.return_value = mock_collection

        retriever = LoreRetriever()
        result = retriever.retrieve("tell me about dragons")

        assert isinstance(result, RetrievalResult)
        assert len(result.snippets) == 2
        assert result.total_results == 2
        assert result.snippets[0].content == "Dragon lore content"
        assert result.snippets[0].source_file == "dragons.md"

    def test_retrieve_filters_by_min_score(self, mock_chroma_client, mock_embedding_generator):
        """Test that results below min_score are filtered out."""
        mock_collection = Mock()
        mock_collection.query.return_value = {
            "ids": [["doc1", "doc2"]],
            "documents": [["Good match", "Poor match"]],
            "metadatas": [[
                {"source_file": "good.md", "chunk_index": 0},
                {"source_file": "poor.md", "chunk_index": 0},
            ]],
            "distances": [[0.1, 10.0]],  # Second has very high distance (low score)
        }
        mock_chroma_client.return_value.get_collection.return_value = mock_collection

        retriever = LoreRetriever()
        result = retriever.retrieve("query", min_score=0.5)

        # Only the first result should pass the min_score filter
        assert len(result.snippets) == 1
        assert result.snippets[0].content == "Good match"

    def test_collection_not_found(self, mock_chroma_client, mock_embedding_generator):
        """Test error handling when collection doesn't exist."""
        mock_chroma_client.return_value.get_collection.side_effect = Exception("Collection not found")

        retriever = LoreRetriever()

        with pytest.raises(ValueError, match="does not exist"):
            retriever.retrieve("any query")

    def test_get_collection_stats(self, mock_chroma_client, mock_embedding_generator):
        """Test getting collection statistics."""
        mock_collection = Mock()
        mock_collection.count.return_value = 42
        mock_chroma_client.return_value.get_collection.return_value = mock_collection

        retriever = LoreRetriever(collection_name="test_collection")
        stats = retriever.get_collection_stats()

        assert stats["collection_name"] == "test_collection"
        assert stats["document_count"] == 42

    def test_get_collection_stats_collection_not_found(self, mock_chroma_client, mock_embedding_generator):
        """Test stats when collection doesn't exist."""
        mock_chroma_client.return_value.get_collection.side_effect = Exception("Not found")

        retriever = LoreRetriever()
        stats = retriever.get_collection_stats()

        assert "error" in stats

    def test_retrieve_handles_empty_document(self, mock_chroma_client, mock_embedding_generator):
        """Test that empty documents are skipped."""
        mock_collection = Mock()
        mock_collection.query.return_value = {
            "ids": [["doc1", "doc2"]],
            "documents": [["Valid content", ""]],
            "metadatas": [[
                {"source_file": "valid.md", "chunk_index": 0},
                {"source_file": "empty.md", "chunk_index": 0},
            ]],
            "distances": [[0.5, 0.5]],
        }
        mock_chroma_client.return_value.get_collection.return_value = mock_collection

        retriever = LoreRetriever()
        result = retriever.retrieve("query")

        assert len(result.snippets) == 1
        assert result.snippets[0].content == "Valid content"
