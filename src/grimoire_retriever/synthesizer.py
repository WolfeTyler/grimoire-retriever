"""Answer synthesis with citation formatting for RAG responses."""

from dataclasses import dataclass
from typing import Optional

from .schemas import QueryResult, SourceSnippet


@dataclass
class Citation:
    """A formatted citation reference."""
    
    index: int
    source_file: str
    section: Optional[str]
    snippet: str
    relevance_score: float
    
    def format_inline(self) -> str:
        """Format as inline citation [n]."""
        return f"[{self.index}]"
    
    def format_reference(self) -> str:
        """Format as full reference entry."""
        location = self.source_file
        if self.section:
            location = f"{self.source_file} > {self.section}"
        return f"[{self.index}] {location} (relevance: {self.relevance_score:.2f})"


class CitationFormatter:
    """Formats source snippets into citations."""
    
    def __init__(self, max_snippet_length: int = 200):
        self.max_snippet_length = max_snippet_length
    
    def create_citations(self, snippets: list[SourceSnippet]) -> list[Citation]:
        """Convert source snippets to citations."""
        citations = []
        for i, snippet in enumerate(snippets, start=1):
            truncated_text = self._truncate_snippet(snippet.text)
            citation = Citation(
                index=i,
                source_file=snippet.source_file,
                section=snippet.section,
                snippet=truncated_text,
                relevance_score=snippet.relevance_score
            )
            citations.append(citation)
        return citations
    
    def _truncate_snippet(self, text: str) -> str:
        """Truncate snippet to max length with ellipsis."""
        if len(text) <= self.max_snippet_length:
            return text
        return text[:self.max_snippet_length - 3].rsplit(' ', 1)[0] + "..."
    
    def format_references_section(self, citations: list[Citation]) -> str:
        """Format all citations as a references section."""
        if not citations:
            return ""
        
        lines = ["\n---\n**Sources:**"]
        for citation in citations:
            lines.append(f"\n{citation.format_reference()}")
            lines.append(f"  > {citation.snippet}")
        
        return "\n".join(lines)


class AnswerSynthesizer:
    """Synthesizes answers from retrieved context with citations."""
    
    def __init__(
        self,
        citation_formatter: Optional[CitationFormatter] = None,
        include_confidence: bool = True
    ):
        self.citation_formatter = citation_formatter or CitationFormatter()
        self.include_confidence = include_confidence
    
    def synthesize(
        self,
        query: str,
        snippets: list[SourceSnippet],
        model_response: Optional[str] = None
    ) -> QueryResult:
        """Synthesize a complete answer with citations.
        
        If model_response is provided, uses it as the answer.
        Otherwise, creates a summary from the snippets.
        """
        citations = self.citation_formatter.create_citations(snippets)
        
        if model_response:
            answer = self._add_inline_citations(model_response, citations)
        else:
            answer = self._create_snippet_summary(query, citations)
        
        confidence = self._calculate_confidence(snippets)
        
        # Add references section
        references = self.citation_formatter.format_references_section(citations)
        full_answer = answer + references
        
        return QueryResult(
            query=query,
            answer=full_answer,
            sources=snippets,
            confidence_score=confidence if self.include_confidence else None
        )
    
    def _add_inline_citations(self, text: str, citations: list[Citation]) -> str:
        """Add inline citations to model response.
        
        Simple heuristic: add all citations at the end of statements.
        A more sophisticated approach would match content to sources.
        """
        if not citations:
            return text
        
        citation_refs = " ".join(c.format_inline() for c in citations)
        
        # Add citations after the last sentence
        if text.rstrip().endswith(('.', '!', '?')):
            return text.rstrip() + " " + citation_refs
        return text + " " + citation_refs
    
    def _create_snippet_summary(self, query: str, citations: list[Citation]) -> str:
        """Create an answer summary from snippets when no model is used."""
        if not citations:
            return f"No relevant lore found for: {query}"
        
        lines = [f"**Found {len(citations)} relevant lore entries:**\n"]
        
        for citation in citations:
            lines.append(
                f"- From *{citation.source_file}*{citation.format_inline()}: "
                f"\"{citation.snippet}\""
            )
        
        return "\n".join(lines)
    
    def _calculate_confidence(self, snippets: list[SourceSnippet]) -> float:
        """Calculate overall confidence score based on retrieval quality."""
        if not snippets:
            return 0.0
        
        # Weighted average favoring top results
        weights = [1.0 / (i + 1) for i in range(len(snippets))]
        total_weight = sum(weights)
        
        weighted_score = sum(
            s.relevance_score * w 
            for s, w in zip(snippets, weights)
        )
        
        return round(weighted_score / total_weight, 3)


def create_synthesizer(
    max_snippet_length: int = 200,
    include_confidence: bool = True
) -> AnswerSynthesizer:
    """Factory function to create a configured synthesizer."""
    formatter = CitationFormatter(max_snippet_length=max_snippet_length)
    return AnswerSynthesizer(
        citation_formatter=formatter,
        include_confidence=include_confidence
    )
