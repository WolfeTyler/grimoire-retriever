"""Ingest markdown lore notes into ChromaDB with automatic chunking."""

import argparse
import os
from pathlib import Path
from typing import List, Tuple

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

# Configuration from environment
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
COLLECTION_NAME = "grimoire_lore"


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks for better retrieval."""
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        # Try to break at paragraph or sentence boundary
        if end < len(text):
            # Look for paragraph break
            para_break = chunk.rfind("\n\n")
            if para_break > chunk_size // 2:
                chunk = chunk[:para_break]
                end = start + para_break
            else:
                # Look for sentence break
                for sep in [". ", "! ", "? "]:
                    sent_break = chunk.rfind(sep)
                    if sent_break > chunk_size // 2:
                        chunk = chunk[:sent_break + 1]
                        end = start + sent_break + 1
                        break
        
        chunks.append(chunk.strip())
        start = end - overlap
    
    return [c for c in chunks if c]  # Filter empty chunks


def parse_markdown(filepath: Path) -> Tuple[str, dict]:
    """Parse a markdown file and extract content with metadata."""
    content = filepath.read_text(encoding="utf-8")
    
    # Extract title from first heading or filename
    title = filepath.stem
    lines = content.split("\n")
    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()
            break
    
    metadata = {
        "source_file": str(filepath),
        "title": title,
    }
    
    return content, metadata


def ingest_directory(lore_dir: str) -> int:
    """Ingest all markdown files from a directory into ChromaDB."""
    lore_path = Path(lore_dir)
    if not lore_path.exists():
        raise ValueError(f"Directory not found: {lore_dir}")
    
    # Initialize embedding model
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    
    # Initialize ChromaDB
    print(f"Initializing ChromaDB at: {CHROMA_PERSIST_DIR}")
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    
    # Get or create collection
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "Fantasy lore notes collection"}
    )
    
    # Find all markdown files
    md_files = list(lore_path.glob("**/*.md"))
    print(f"Found {len(md_files)} markdown files")
    
    total_chunks = 0
    for filepath in md_files:
        print(f"Processing: {filepath}")
        content, base_metadata = parse_markdown(filepath)
        chunks = chunk_text(content)
        
        # Generate embeddings and add to collection
        for i, chunk in enumerate(chunks):
            chunk_id = f"{filepath.stem}_{i}"
            embedding = model.encode(chunk).tolist()
            
            metadata = {
                **base_metadata,
                "chunk_index": i,
                "chunk_count": len(chunks),
            }
            
            collection.upsert(
                ids=[chunk_id],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[metadata]
            )
            total_chunks += 1
    
    print(f"Ingested {total_chunks} chunks from {len(md_files)} files")
    return total_chunks


def main():
    """CLI entrypoint for ingesting lore documents."""
    parser = argparse.ArgumentParser(
        description="Ingest markdown lore notes into ChromaDB"
    )
    parser.add_argument(
        "--lore-dir",
        type=str,
        required=True,
        help="Directory containing markdown lore files"
    )
    args = parser.parse_args()
    
    try:
        count = ingest_directory(args.lore_dir)
        print(f"Successfully ingested {count} chunks")
    except Exception as e:
        print(f"Error during ingestion: {e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
