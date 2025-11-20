"""Tests for the answer synthesizer and citation formatter."""

import pytest

from grimoire_retriever.schemas import SourceSnippet
from grimoire_retriever.synthesizer import (
    Citation,
    CitationFormatter,
    AnswerSynthesizer,
    create_synthesizer
)


@pytest.fixture
def sample_snippets():
    """Create sample source snippets for testing."""
    return [
        SourceSnippet(
            text="The Dragon Lords ruled the eastern mountains for centuries.",
            source_file="dragon_lore.md",
            section="History",
            relevance_score=0.95
        ),
        SourceSnippet(
            text="Their fire magic was unmatched by any mortal mage.",
            source_file="magic_systems.md",
            section="Elemental Magic",
            relevance_score=0.82
        ),
        SourceSnippet(
            text="The last Dragon Lord fell in the Battle of Ashwind.",
            source_file="dragon_lore.md",
            section="The Fall",
            relevance_score=0.78
        )
    ]


class TestCitation:
    """Tests for Citation dataclass."""
    
    def test_format_inline(self):
        citation = Citation(
            index=1,
            source_file="test.md",
            section="Intro",
            snippet="Test content",
            relevance_score=0.9
        )
        assert citation.format_inline() == "[1]"
    
    def test_format_reference_with_section(self):
        citation = Citation(
            index=2,
            source_file="lore.md",
            section="Chapter 1",
            snippet="Some lore text",
            relevance_score=0.85
        )
        ref = citation.format_reference()
        assert "[2]" in ref
        assert "lore.md > Chapter 1" in ref
        assert "0.85" in ref
    
    def test_format_reference_without_section(self):
        citation = Citation(
            index=1,
            source_file="notes.md",
            section=None,
            snippet="Text",
            relevance_score=0.7
        )
        ref = citation.format_reference()
        assert "notes.md" in ref
        assert ">" not in ref


class TestCitationFormatter:
    """Tests for CitationFormatter."""
    
    def test_create_citations(self, sample_snippets):
        formatter = CitationFormatter()
        citations = formatter.create_citations(sample_snippets)
        
        assert len(citations) == 3
        assert citations[0].index == 1
        assert citations[1].index == 2
        assert citations[2].index == 3
    
    def test_truncate_long_snippet(self):
        formatter = CitationFormatter(max_snippet_length=50)
        long_text = "This is a very long piece of text that should be truncated to fit within the maximum length limit."
        
        snippets = [
            SourceSnippet(
                text=long_text,
                source_file="test.md",
                section=None,
                relevance_score=0.9
            )
        ]
        
        citations = formatter.create_citations(snippets)
        assert len(citations[0].snippet) <= 50
        assert citations[0].snippet.endswith("...")
    
    def test_short_snippet_not_truncated(self):
        formatter = CitationFormatter(max_snippet_length=200)
        short_text = "Short text."
        
        snippets = [
            SourceSnippet(
                text=short_text,
                source_file="test.md",
                section=None,
                relevance_score=0.9
            )
        ]
        
        citations = formatter.create_citations(snippets)
        assert citations[0].snippet == short_text
    
    def test_format_references_section(self, sample_snippets):
        formatter = CitationFormatter()
        citations = formatter.create_citations(sample_snippets)
        references = formatter.format_references_section(citations)
        
        assert "**Sources:**" in references
        assert "[1]" in references
        assert "[2]" in references
        assert "[3]" in references
        assert "dragon_lore.md" in references
    
    def test_empty_references(self):
        formatter = CitationFormatter()
        references = formatter.format_references_section([])
        assert references == ""


class TestAnswerSynthesizer:
    """Tests for AnswerSynthesizer."""
    
    def test_synthesize_with_model_response(self, sample_snippets):
        synthesizer = AnswerSynthesizer()
        result = synthesizer.synthesize(
            query="Tell me about Dragon Lords",
            snippets=sample_snippets,
            model_response="The Dragon Lords were powerful rulers."
        )
        
        assert "Dragon Lords were powerful rulers" in result.answer
        assert "[1]" in result.answer
        assert "**Sources:**" in result.answer
        assert result.confidence_score is not None
    
    def test_synthesize_without_model_response(self, sample_snippets):
        synthesizer = AnswerSynthesizer()
        result = synthesizer.synthesize(
            query="Dragon Lords",
            snippets=sample_snippets
        )
        
        assert "Found 3 relevant lore entries" in result.answer
        assert "dragon_lore.md" in result.answer
    
    def test_synthesize_no_snippets(self):
        synthesizer = AnswerSynthesizer()
        result = synthesizer.synthesize(
            query="Unknown topic",
            snippets=[]
        )
        
        assert "No relevant lore found" in result.answer
        assert result.confidence_score == 0.0
    
    def test_confidence_calculation(self, sample_snippets):
        synthesizer = AnswerSynthesizer()
        result = synthesizer.synthesize(
            query="test",
            snippets=sample_snippets
        )
        
        # Confidence should be between 0 and 1
        assert 0 <= result.confidence_score <= 1
        # Should be closer to top result due to weighting
        assert result.confidence_score > 0.8
    
    def test_disable_confidence(self, sample_snippets):
        synthesizer = AnswerSynthesizer(include_confidence=False)
        result = synthesizer.synthesize(
            query="test",
            snippets=sample_snippets
        )
        
        assert result.confidence_score is None


class TestCreateSynthesizer:
    """Tests for factory function."""
    
    def test_create_with_defaults(self):
        synthesizer = create_synthesizer()
        assert isinstance(synthesizer, AnswerSynthesizer)
        assert synthesizer.include_confidence is True
    
    def test_create_with_custom_settings(self):
        synthesizer = create_synthesizer(
            max_snippet_length=100,
            include_confidence=False
        )
        assert synthesizer.include_confidence is False
        assert synthesizer.citation_formatter.max_snippet_length == 100
