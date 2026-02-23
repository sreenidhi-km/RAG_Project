"""
Main RAG (Retrieval-Augmented Generation) implementation.
"""

import os
from typing import List, Optional
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import config
from src.document_loader import DocumentLoader
from src.embeddings import get_embeddings


class RAGSystem:
    """Retrieval-Augmented Generation system."""
    
    def __init__(self, use_openai_embeddings: bool = True):
        """
        Initialize the RAG system.
        
        Args:
            use_openai_embeddings: If True, use OpenAI embeddings; otherwise HuggingFace
        """
        self.embeddings = get_embeddings(use_openai=use_openai_embeddings)
        self.document_loader = DocumentLoader()
        self.vector_store = None
        self.qa_chain = None
        
        # Custom prompt template
        self.prompt_template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer based on the context, just say that you don't know, don't try to make up an answer.

Context:
{context}

Question: {question}

Answer: """
    
    def load_documents(self, source: str) -> List[Document]:
        """
        Load documents from a file or directory.
        
        Args:
            source: Path to file or directory
            
        Returns:
            List of loaded documents
        """
        if os.path.isfile(source):
            return self.document_loader.load_document(source)
        elif os.path.isdir(source):
            return self.document_loader.load_directory(source)
        else:
            raise ValueError(f"Invalid source path: {source}")
    
    def create_vector_store(self, documents: List[Document], persist: bool = True) -> Chroma:
        """
        Create a vector store from documents.
        
        Args:
            documents: List of documents to store
            persist: Whether to persist the vector store to disk
            
        Returns:
            Chroma vector store
        """
        if persist:
            self.vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=config.VECTOR_STORE_PATH,
                collection_name=config.COLLECTION_NAME
            )
            self.vector_store.persist()
        else:
            self.vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                collection_name=config.COLLECTION_NAME
            )
        
        print(f"Created vector store with {len(documents)} documents")
        return self.vector_store
    
    def load_vector_store(self) -> Chroma:
        """
        Load an existing vector store from disk.
        
        Returns:
            Chroma vector store
        """
        self.vector_store = Chroma(
            persist_directory=config.VECTOR_STORE_PATH,
            embedding_function=self.embeddings,
            collection_name=config.COLLECTION_NAME
        )
        return self.vector_store
    
    def setup_qa_chain(self, llm_model: str = None) -> RetrievalQA:
        """
        Set up the QA chain for retrieval and generation.
        
        Args:
            llm_model: Optional LLM model name
            
        Returns:
            RetrievalQA chain
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Call create_vector_store or load_vector_store first.")
        
        model = llm_model or config.LLM_MODEL
        
        llm = ChatOpenAI(
            model_name=model,
            openai_api_key=config.OPENAI_API_KEY,
            temperature=0
        )
        
        prompt = PromptTemplate(
            template=self.prompt_template,
            input_variables=["context", "question"]
        )
        
        retriever = self.vector_store.as_retriever(
            search_kwargs={"k": config.TOP_K_RESULTS}
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt}
        )
        
        return self.qa_chain
    
    def query(self, question: str) -> dict:
        """
        Query the RAG system.
        
        Args:
            question: Question to ask
            
        Returns:
            Dictionary with answer and source documents
        """
        if self.qa_chain is None:
            raise ValueError("QA chain not initialized. Call setup_qa_chain first.")
        
        result = self.qa_chain({"query": question})
        
        return {
            "answer": result["result"],
            "source_documents": result.get("source_documents", [])
        }
    
    def similarity_search(self, query: str, k: int = None) -> List[Document]:
        """
        Perform similarity search without generation.
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of similar documents
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized.")
        
        k = k or config.TOP_K_RESULTS
        return self.vector_store.similarity_search(query, k=k)


def main():
    """Example usage of the RAG system."""
    # Initialize RAG system (using HuggingFace embeddings for demo)
    rag = RAGSystem(use_openai_embeddings=False)
    
    # Check if data directory has documents
    data_dir = config.DATA_DIR
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"Created data directory: {data_dir}")
        print("Please add documents (PDF, TXT, DOCX) to the data directory and run again.")
        return
    
    # List files in data directory
    files = [f for f in os.listdir(data_dir) if not f.startswith('.')]
    if not files:
        print(f"No documents found in {data_dir}")
        print("Please add documents (PDF, TXT, DOCX) to the data directory and run again.")
        return
    
    print(f"Found {len(files)} files in {data_dir}")
    
    # Load documents
    documents = rag.load_documents(data_dir)
    print(f"Loaded {len(documents)} document chunks")
    
    # Create vector store
    rag.create_vector_store(documents, persist=True)
    
    print("\nRAG system ready! Set OPENAI_API_KEY to enable question answering.")


if __name__ == "__main__":
    main()
