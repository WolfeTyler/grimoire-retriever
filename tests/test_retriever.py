"""Tests for the retriever module."""

import pytest
from unittest.mock import Mock, patch, MagicMock

from grimoire_retriever.retriever import LoreRetriever
from grimoire_retriever.schemas import RetrievalResult, SourceSnippet


class TestLoreRetriever:
    """Tests for LoreRetriever class."""

    def test_empty_query_returns_empty_result(self):
        """Test that empty queries return empty results without errors."""
        retriever = LoreRetriever()

        result = retriever.retrieve("")

        assert isinstance(result, RetrievalResult)
        assert result.query == ""
        assert result.snippets == []
        assert result.total_found == 0

    def test_whitespace_query_returns_empty_result(self):
        """Test that whitespace-only queries return empty results."""
        retriever = LoreRetriever()

        result = retriever.retrieve("   \n\t  ")

        assert result.snippets == []
        assert result.total_found == 0

    @patch.object(LoreRetriever, 'collection', new_callable=lambda: property(lambda self: Mock()))
    @patch.object(LoreRetriever, 'embedding_model', new_callable=lambda: property(lambda self: Mock()))
    def test_process_results_handles_empty_results(self):
        """Test that empty ChromaDB results are handled correctly."""
        retriever = LoreRetriever()

        # Test with None results
        snippets = retriever._process_results(None, 0.0)
        assert snippets == []

        # Test with empty documents
        snippets = retriever._process_results({"documents": []}, 0.0)
        assert snippets == []

        # Test with empty nested documents
        snippets = retriever._process_results({"documents": [[]]}, 0.0)
        assert snippets == []

    def test_process_results_handles_mismatched_arrays(self):
        """Test that mismatched result arrays are handled gracefully."""
        retriever = LoreRetriever()

        results = {
            "documents": [["doc1", "doc2", "doc3"]],
            "metadatas": [[{"source_file": "test.md"}]],  # Only one metadata
            "distances": [[0.1, 0.2]],  # Only two distances
        }

        snippets = retriever._process_results(results, 0.0)

        # Should only process the minimum number of complete results
        assert len(snippets) == 1

    def test_process_results_filters_by_relevance(self):
        """Test that results below minimum relevance are filtered out."""
        retriever = LoreRetriever()

        results = {
            "documents": [["high relevance", "low relevance"]],
            "metadatas": [
                [{"source_file": "high.md"}, {"source_file": "low.md"}]
            ],
            "distances": [[0.1, 1.8]],  # 0.1 -> high relevance, 1.8 -> low relevance
        }

        snippets = retriever._process_results(results, 0.5)

        # Only the high relevance result should be included
        assert len(snippets) == 1
        assert snippets[0].content == "high relevance"

    def test_process_results_handles_none_documents(self):
        """Test that None documents in results are skipped."""
        retriever = LoreRetriever()

        results = {
            "documents": [["valid doc", None, "another valid"]],
            "metadatas": [
                [{"source_file": "a.md"}, {"source_file": "b.md"}, {"source_file": "c.md"}]
            ],
            "distances": [[0.1, 0.2, 0.3]],
        }

        snippets = retriever._process_results(results, 0.0)

        assert len(snippets) == 2
        assert all(s.content is not None for s in snippets)

    def test_process_results_handles_none_metadata(self):
        """Test that None metadata is handled with defaults."""
        retriever = LoreRetriever()

        results = {
            "documents": [["doc with no metadata"]],
            "metadatas": [[None]],
            "distances": [[0.1]],
        }

        snippets = retriever._process_results(results, 0.0)

        assert len(snippets) == 1
        assert snippets[0].source_file == "unknown"
        assert snippets[0].chunk_index == 0

    def test_relevance_score_calculation(self):
        """Test that relevance scores are calculated correctly from distances."""
        retriever = LoreRetriever()

        results = {
            "documents": [["identical", "orthogonal", "opposite"]],
            "metadatas": [[{}, {}, {}]],
            "distances": [[0.0, 1.0, 2.0]],
        }

        snippets = retriever._process_results(results, 0.0)

        assert len(snippets) == 3
        assert snippets[0].relevance_score == 1.0  # Distance 0 -> score 1
        assert snippets[1].relevance_score == 0.5  # Distance 1 -> score 0.5
        assert snippets[2].relevance_score == 0.0  # Distance 2 -> score 0

    def test_get_collection_stats_handles_missing_collection(self):
        """Test that collection stats handles missing collection gracefully."""
        with patch.object(LoreRetriever, 'collection', new_callable=property) as mock_prop:
            mock_prop.fget = Mock(side_effect=ValueError("Collection not found"))

            retriever = LoreRetriever()
            # Since the property raises, we need to handle this differently
            # The get_collection_stats method should catch the error

        # Test with a retriever where we can control the behavior
        retriever = LoreRetriever()
        retriever._collection = None

        # This will try to access the collection and may fail
        # The method should handle the error gracefully
        with patch.object(type(retriever), 'collection', new_callable=property) as mock:
            mock.fget = Mock(side_effect=ValueError("Collection not found"))
            stats = retriever.get_collection_stats()

            assert "error" in stats
            assert stats["document_count"] == 0
