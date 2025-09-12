# Grimoire Retriever

A RAG-powered lore notes search utility that helps dungeon masters and writers quickly search their curated world-building documents and receive answers with exact citations and source passages.

## Features

- Ingest markdown lore notes into ChromaDB with automatic chunking and embedding generation
- Query lore with natural language questions via FastAPI endpoint
- Returns cited answers with source snippets
- Jupyter notebook for exploring embeddings and testing retrieval quality

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/grimoire-retriever.git
cd grimoire-retriever

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .
```

## Usage

### Ingest Lore Documents

Place your markdown files in a directory and run:

```bash
python -m grimoire_retriever.ingest --lore-dir ./my_lore_notes
```

### Start the API Server

```bash
uvicorn grimoire_retriever.api:app --reload --port 8000
```

### Query the API

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the history of the Elvish kingdom?"}'
```

### Explore with Jupyter

```bash
jupyter notebook notebooks/exploration.ipynb
```

## Configuration

Set environment variables or create a `.env` file:

```
CHROMA_PERSIST_DIR=./chroma_db
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHUNK_SIZE=512
CHUNK_OVERLAP=50
```

## License

MIT
