# Grimoire Retriever Usage Guide

This guide covers common usage patterns for the Grimoire Retriever.

## Quick Start

### 1. Install the Package

```bash
pip install -e .
```

### 2. Prepare Your Lore

Organize your lore notes as markdown files:

```
lore/
├── characters/
│   ├── heroes.md
│   └── villains.md
├── locations/
│   ├── cities.md
│   └── dungeons.md
├── history/
│   └── timeline.md
└── magic/
    └── spells.md
```

### 3. Ingest Your Lore

```bash
grimoire ingest ./lore
```

### 4. Start Querying

```bash
grimoire query "Who is the main antagonist?"
```

Or start the API server:

```bash
grimoire serve
```

---

## Writing Effective Lore Documents

### Document Structure

For best retrieval results, structure your markdown with clear headings:

```markdown
# Character: Eldara the Wise

## Background

Eldara was born in the mystical forests of Silvanum...

## Abilities

- Master of elemental magic
- Can commune with ancient spirits
- Wields the Staff of Ages

## Relationships

Eldara serves as mentor to the protagonist...
```

### Best Practices

1. **Use descriptive headings**: They help with chunking and context
2. **Keep related information together**: Improves retrieval accuracy
3. **Include keywords**: Use character names, place names, and key terms
4. **Cross-reference**: Mention related topics to build connections

---

## CLI Usage

### Ingest Command

```bash
# Ingest a directory
grimoire ingest ./lore

# Ingest with custom chunk size
grimoire ingest ./lore --chunk-size 256 --chunk-overlap 25

# Ingest a single file
grimoire ingest ./lore/characters/hero.md
```

### Query Command

```bash
# Basic query
grimoire query "What is the history of the elven kingdom?"

# Query with more results
grimoire query "Tell me about dragons" --top-k 10

# Query without source snippets
grimoire query "Who created the magic sword?" --no-sources
```

### Server Command

```bash
# Start with defaults
grimoire serve

# Custom host and port
grimoire serve --host 0.0.0.0 --port 8080

# Enable auto-reload for development
grimoire serve --reload
```

---

## Python API Usage

### Direct Module Usage

```python
from grimoire_retriever.ingest import LoreIngester
from grimoire_retriever.retriever import LoreRetriever
from grimoire_retriever.synthesizer import AnswerSynthesizer

# Ingest documents
ingester = LoreIngester()
ingester.ingest_directory("./lore")

# Retrieve relevant chunks
retriever = LoreRetriever()
chunks = retriever.retrieve("Who is the Dragon Queen?", top_k=5)

# Synthesize an answer
synthesizer = AnswerSynthesizer()
answer = synthesizer.synthesize(
    question="Who is the Dragon Queen?",
    contexts=chunks
)
print(answer.text)
```

### Custom Embedding Model

```python
from grimoire_retriever.embeddings import EmbeddingGenerator

# Use a different model
generator = EmbeddingGenerator(
    model_name="sentence-transformers/all-mpnet-base-v2"
)
```

---

## Jupyter Notebook Exploration

The `notebooks/exploration.ipynb` provides an interactive environment for:

- Visualizing embeddings with dimensionality reduction
- Testing retrieval quality
- Fine-tuning chunk sizes
- Analyzing document coverage

Start Jupyter:

```bash
jupyter notebook notebooks/
```

---

## Configuration

### Environment Variables

Copy `.env.example` to `.env` and customize:

```bash
# ChromaDB settings
CHROMA_PERSIST_DIR=./data/chroma
CHROMA_COLLECTION_NAME=grimoire_lore

# Embedding model
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Chunking defaults
DEFAULT_CHUNK_SIZE=512
DEFAULT_CHUNK_OVERLAP=50

# API settings
API_HOST=localhost
API_PORT=8000
```

### Config File

You can also use a `grimoire.toml` configuration file:

```toml
[database]
persist_dir = "./data/chroma"
collection_name = "my_campaign"

[embedding]
model = "sentence-transformers/all-MiniLM-L6-v2"

[chunking]
size = 512
overlap = 50

[api]
host = "localhost"
port = 8000
```

---

## Tips for Better Results

### Improving Retrieval Quality

1. **Experiment with chunk sizes**: Smaller chunks (256-512) work better for specific facts; larger chunks (512-1024) preserve more context

2. **Add metadata**: Include tags, categories, or timestamps in your markdown frontmatter

3. **Use consistent naming**: Refer to characters and places consistently across documents

### Handling Large Collections

- For 100+ documents, consider using persistent ChromaDB storage
- Use the `--batch-size` flag during ingestion for memory efficiency
- Monitor embedding generation time; consider GPU acceleration for large collections

### Debugging Retrieval Issues

```python
# Enable verbose logging
import logging
logging.getLogger("grimoire_retriever").setLevel(logging.DEBUG)

# Check what chunks are being retrieved
retriever = LoreRetriever()
chunks = retriever.retrieve("your question", top_k=10)
for i, chunk in enumerate(chunks):
    print(f"Chunk {i}: {chunk.relevance_score:.3f}")
    print(chunk.content[:200])
    print("---")
```
