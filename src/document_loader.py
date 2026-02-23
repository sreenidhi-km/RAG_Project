"""
Document loader module for processing various document types.
"""

import os
from typing import List
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    DirectoryLoader,
)

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import config


class DocumentLoader:
    """Load and process documents from various sources."""
    
    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        """
        Initialize the document loader.
        
        Args:
            chunk_size: Size of text chunks for splitting
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_pdf(self, file_path: str) -> List[Document]:
        """Load a PDF file and return documents."""
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        return self.text_splitter.split_documents(documents)
    
    def load_text(self, file_path: str) -> List[Document]:
        """Load a text file and return documents."""
        loader = TextLoader(file_path)
        documents = loader.load()
        return self.text_splitter.split_documents(documents)
    
    def load_docx(self, file_path: str) -> List[Document]:
        """Load a Word document and return documents."""
        loader = Docx2txtLoader(file_path)
        documents = loader.load()
        return self.text_splitter.split_documents(documents)
    
    def load_document(self, file_path: str) -> List[Document]:
        """
        Load a document based on its file extension.
        
        Args:
            file_path: Path to the document
            
        Returns:
            List of Document objects
        """
        ext = os.path.splitext(file_path)[1].lower()
        
        loaders = {
            ".pdf": self.load_pdf,
            ".txt": self.load_text,
            ".docx": self.load_docx,
            ".doc": self.load_docx,
        }
        
        loader = loaders.get(ext)
        if loader is None:
            raise ValueError(f"Unsupported file type: {ext}")
        
        return loader(file_path)
    
    def load_directory(self, directory_path: str = None) -> List[Document]:
        """
        Load all supported documents from a directory.
        
        Args:
            directory_path: Path to the directory (defaults to config.DATA_DIR)
            
        Returns:
            List of Document objects
        """
        directory_path = directory_path or config.DATA_DIR
        all_documents = []
        
        supported_extensions = [".pdf", ".txt", ".docx", ".doc"]
        
        for filename in os.listdir(directory_path):
            ext = os.path.splitext(filename)[1].lower()
            if ext in supported_extensions:
                file_path = os.path.join(directory_path, filename)
                try:
                    documents = self.load_document(file_path)
                    all_documents.extend(documents)
                    print(f"Loaded: {filename} ({len(documents)} chunks)")
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
        
        return all_documents


if __name__ == "__main__":
    # Test the document loader
    loader = DocumentLoader()
    print(f"Document loader initialized with chunk_size={loader.chunk_size}")
