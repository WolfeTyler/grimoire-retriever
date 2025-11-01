# Grimoire Retriever Notebooks

Interactive Jupyter notebooks for exploring and testing the Grimoire Retriever system.

## Notebooks

### exploration.ipynb

Main exploration notebook providing:

- **Collection inspection**: View document counts, sources, and content
- **Embedding visualization**: t-SNE and PCA visualizations of your lore's semantic space
- **Query testing**: Interactive testing of retrieval quality with relevance scores
- **Semantic similarity analysis**: Find related chunks across your lore documents
- **Embedding statistics**: Analyze properties of your document embeddings

## Setup

1. Make sure you have ingested some lore documents first:
   ```bash
   python -m grimoire_retriever.ingest path/to/lore/
   ```

2. Install Jupyter notebook dependencies:
   ```bash
   pip install jupyter matplotlib scikit-learn pandas
   ```

3. Start Jupyter:
   ```bash
   jupyter notebook
   ```

4. Open `exploration.ipynb` and run the cells

## Tips

- The visualization works best with 10+ documents
- Adjust the perplexity parameter for t-SNE based on your dataset size
- Use the custom query cell to test specific questions about your lore
