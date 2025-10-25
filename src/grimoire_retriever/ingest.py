"""Ingestion module for processing and storing lore documents."""

import hashlib
from pathlib import Path
from typing import List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from .config import settings
from .models import LoreChunk, LoreDocument
from .embeddings import get_embedding_service


class LoreIngestor:
    """Handles ingestion of markdown lore files into ChromaDB."""
    
    def __init__(self, collection_name: Optional[str] = None):
        """Initialize the ingestor.
        
        Args:
            collection_name: Name of the ChromaDB collection. Defaults to settings value.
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
        """Get or create the ChromaDB collection."""
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        return self._collection
    
    def chunk_text(
        self,
        text: str,
        chunk_size: int = 512,
        chunk_overlap: int = 50
    ) -> List[str]:
        """Split text into overlapping chunks.
        
        Args:
            text: The text to chunk.
            chunk_size: Target size of each chunk in characters.
            chunk_overlap: Number of overlapping characters between chunks.
            
        Returns:
            List of text chunks.
        """
        if len(text) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            if end < len(text):
                break_point = text.rfind('\n\n', start, end)
                if break_point == -1 or break_point <= start:
                    break_point = text.rfind('. ', start, end)
                if break_point == -1 or break_point <= start:
                    break_point = text.rfind(' ', start, end)
                if break_point > start:
                    end = break_point + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - chunk_overlap
            if start >= len(text):
                break
        
        return chunks
    
    def process_document(self, file_path: Path) -> LoreDocument:
        """Process a markdown file into a LoreDocument.
        
        Args:
            file_path: Path to the markdown file.
            
        Returns:
            LoreDocument with parsed content and chunks.
        """
        content = file_path.read_text(encoding="utf-8")
        
        title = file_path.stem.replace("_", " ").replace("-", " ").title()
        lines = content.split("\n")
        if lines and lines[0].startswith("# "):
            title = lines[0][2:].strip()
        
        chunk_texts = self.chunk_text(
            content,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )
        
        chunks = []
        for idx, chunk_text in enumerate(chunk_texts):
            chunk_id = hashlib.md5(
                f"{file_path}:{idx}:{chunk_text[:50]}".encode()
            ).hexdigest()
            
            chunk = LoreChunk(
                id=chunk_id,
                content=chunk_text,
                source_file=str(file_path),
                chunk_index=idx,
                metadata={
                    "title": title,
                    "file_name": file_path.name
                }
            )
            chunks.append(chunk)
        
        return LoreDocument(
            title=title,
            source_path=file_path,
            content=content,
            chunks=chunks
        )
    
    def ingest_document(self, document: LoreDocument) -> int:
        """Ingest a processed document into ChromaDB.
        
        Args:
            document: The LoreDocument to ingest.
            
        Returns:
            Number of chunks ingested.
        """
        if not document.chunks:
            return 0
        
        texts = [chunk.content for chunk in document.chunks]
        embeddings = self._embedding_service.embed_texts(texts)
        
        ids = [chunk.id for chunk in document.chunks]
        metadatas = [
            {
                "source_file": chunk.source_file,
                "chunk_index": chunk.chunk_index,
                **chunk.metadata
            }
            for chunk in document.chunks
        ]
        
        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )
        
        return len(document.chunks)
    
    def ingest_directory(self, directory: Path, pattern: str = "**/*.md") -> dict:
        """Ingest all matching files from a directory.
        
        Args:
            directory: Root directory to search.
            pattern: Glob pattern for matching files.
            
        Returns:
            Dictionary with ingestion statistics.
        """
        directory = Path(directory)
        files = list(directory.glob(pattern))
        
        total_chunks = 0
        processed_files = 0
        errors = []
        
        for file_path in files:
            try:
                document = self.process_document(file_path)
                chunks_added = self.ingest_document(document)
                total_chunks += chunks_added
                processed_files += 1
            except Exception as e:
                errors.append({"file": str(file_path), "error": str(e)})
        
        return {
            "processed_files": processed_files,
            "total_chunks": total_chunks,
            "errors": errors,
            "collection_name": self.collection_name
        }
