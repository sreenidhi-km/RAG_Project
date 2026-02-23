# RAG Project

A Retrieval-Augmented Generation (RAG) system that retrieves relevant documents and uses a language model to generate accurate, context-based answers. It improves response quality and reduces hallucinations for domain-specific queries.

## Features

- **Document Loading**: Support for PDF, TXT, and DOCX files
- **Vector Storage**: ChromaDB for efficient similarity search
- **Flexible Embeddings**: OpenAI or HuggingFace embeddings
- **Question Answering**: Context-aware responses using LLM
- **Configurable**: Environment-based configuration

## Project Structure

```
RAG_Project/
├── config/
│   ├── __init__.py
│   └── config.py          # Configuration settings
├── data/                   # Place your documents here
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── document_loader.py # Document processing
│   ├── embeddings.py      # Embedding management
│   └── rag.py             # Main RAG implementation
├── .env.example           # Environment variables template
├── .gitignore
├── main.py                # CLI entry point
├── README.md
└── requirements.txt
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/sreenidhi-km/RAG_Project.git
cd RAG_Project
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

## Usage

### Index Documents

Place your documents (PDF, TXT, DOCX) in the `data/` directory, then run:

```bash
python main.py --index
```

### Query Documents

```bash
python main.py --query "What is the main topic of these documents?"
```

### Similarity Search

Search without LLM generation:

```bash
python main.py --search "keyword or phrase"
```

### Using HuggingFace Embeddings (Free)

```bash
python main.py --index --use-hf
python main.py --query "your question" --use-hf
```

## Configuration

Edit `.env` or set environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | - | Your OpenAI API key |
| `LLM_MODEL` | gpt-3.5-turbo | LLM model for generation |
| `EMBEDDING_MODEL` | text-embedding-ada-002 | OpenAI embedding model |
| `CHUNK_SIZE` | 1000 | Document chunk size |
| `CHUNK_OVERLAP` | 200 | Overlap between chunks |
| `TOP_K_RESULTS` | 5 | Number of documents to retrieve |

## Requirements

- Python 3.9+
- OpenAI API key (optional if using HuggingFace embeddings)

## License

MIT License
