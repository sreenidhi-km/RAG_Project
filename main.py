"""
RAG Project - Main Entry Point

A Retrieval-Augmented Generation system for document Q&A.
"""

import os
import sys
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.rag import RAGSystem
from config.config import config


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="RAG System - Query your documents using AI"
    )
    
    parser.add_argument(
        "--index",
        action="store_true",
        help="Index documents from the data directory"
    )
    
    parser.add_argument(
        "--query",
        type=str,
        help="Query to ask the system"
    )
    
    parser.add_argument(
        "--search",
        type=str,
        help="Perform similarity search without LLM generation"
    )
    
    parser.add_argument(
        "--data-dir",
        type=str,
        default=config.DATA_DIR,
        help=f"Directory containing documents (default: {config.DATA_DIR})"
    )
    
    parser.add_argument(
        "--use-hf",
        action="store_true",
        help="Use HuggingFace embeddings instead of OpenAI"
    )
    
    return parser.parse_args()


def index_documents(rag: RAGSystem, data_dir: str):
    """Index documents from the specified directory."""
    print(f"\nIndexing documents from: {data_dir}")
    
    if not os.path.exists(data_dir):
        print(f"Error: Directory '{data_dir}' does not exist")
        return False
    
    documents = rag.load_documents(data_dir)
    
    if not documents:
        print("No documents found to index")
        return False
    
    print(f"Loaded {len(documents)} document chunks")
    rag.create_vector_store(documents, persist=True)
    print(f"Vector store saved to: {config.VECTOR_STORE_PATH}")
    
    return True


def query_system(rag: RAGSystem, question: str):
    """Query the RAG system."""
    try:
        rag.load_vector_store()
    except Exception as e:
        print(f"Error loading vector store: {e}")
        print("Please run with --index first to index your documents")
        return
    
    try:
        rag.setup_qa_chain()
    except ValueError as e:
        print(f"Error: {e}")
        print("Make sure OPENAI_API_KEY is set in your environment")
        return
    
    print(f"\nQuestion: {question}")
    print("-" * 50)
    
    result = rag.query(question)
    
    print(f"\nAnswer: {result['answer']}")
    
    if result['source_documents']:
        print("\n--- Source Documents ---")
        for i, doc in enumerate(result['source_documents'], 1):
            source = doc.metadata.get('source', 'Unknown')
            print(f"\n[{i}] Source: {source}")
            print(f"Content: {doc.page_content[:200]}...")


def search_documents(rag: RAGSystem, query: str):
    """Search for similar documents."""
    try:
        rag.load_vector_store()
    except Exception as e:
        print(f"Error loading vector store: {e}")
        print("Please run with --index first to index your documents")
        return
    
    print(f"\nSearching for: {query}")
    print("-" * 50)
    
    results = rag.similarity_search(query)
    
    if not results:
        print("No matching documents found")
        return
    
    print(f"\nFound {len(results)} matching documents:\n")
    
    for i, doc in enumerate(results, 1):
        source = doc.metadata.get('source', 'Unknown')
        print(f"[{i}] Source: {source}")
        print(f"Content: {doc.page_content[:300]}...")
        print()


def interactive_mode(rag: RAGSystem):
    """Run in interactive mode."""
    print("\n=== RAG Interactive Mode ===")
    print("Type 'quit' to exit, 'search: <query>' for similarity search")
    print()
    
    try:
        rag.load_vector_store()
        rag.setup_qa_chain()
    except Exception as e:
        print(f"Error initializing: {e}")
        return
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        
        if not user_input:
            continue
        
        if user_input.lower() == 'quit':
            print("Goodbye!")
            break
        
        if user_input.lower().startswith('search:'):
            query = user_input[7:].strip()
            if query:
                search_documents(rag, query)
            continue
        
        result = rag.query(user_input)
        print(f"\nAssistant: {result['answer']}")


def main():
    """Main entry point."""
    args = parse_args()
    
    # Initialize RAG system
    use_openai = not args.use_hf
    rag = RAGSystem(use_openai_embeddings=use_openai)
    
    if args.index:
        index_documents(rag, args.data_dir)
    elif args.query:
        query_system(rag, args.query)
    elif args.search:
        search_documents(rag, args.search)
    else:
        # Interactive mode if no specific action
        print("Usage:")
        print("  python main.py --index           # Index documents")
        print("  python main.py --query 'question'  # Ask a question")
        print("  python main.py --search 'text'   # Search documents")
        print("\nFor more options: python main.py --help")


if __name__ == "__main__":
    main()
